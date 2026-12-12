#!/usr/bin/env python3
"""Fuse saved See&Say depth/semantic predictions into an observed-surface ENU map.
No inference, pose changes, free-space carving, or landing safety claims.
"""
import argparse
import csv
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
DATA = Path('/scratch/user/nitaishah/SemanticDrone')
NAMES = ['person','animal','vehicle','structure','hard_surface','soft_ground',
         'rough_ground','tree_shrub','water','sky','obstacle_object']
COLORS = np.array([[235,70,70],[246,158,66],[65,155,237],[146,88,184],
                   [230,203,67],[176,137,87],[130,110,96],[54,170,91],
                   [46,185,208],[118,191,242],[245,96,170]], np.uint8)
STATIC = np.array([3,4,5,6,7,8,10])
# Use a conventional outward-wound cube lattice.
CORNERS = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                    [0,0,1],[1,0,1],[1,1,1],[0,1,1]],dtype=np.int64)
SIDES = [((-1,0,0),(0,4,7,3)),((1,0,0),(1,2,6,5)),
         ((0,-1,0),(0,1,5,4)),((0,1,0),(3,7,6,2)),
         ((0,0,-1),(0,3,2,1)),((0,0,1),(4,5,6,7))]
VERTEX_DTYPE = [('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]


def sample_frame(npz, bgr, T, s, stride):
    with np.load(npz,allow_pickle=False) as f:
        depth,sem,K = f['depth_m'],f['semantic_id'],f['intrinsics']
        norm = bool(f['is_normalized'])
        assert list(map(str,f['class_names'])) == NAMES, npz
    h,w = depth.shape
    if sem.shape != (h,w) or bgr.shape[:2] != (h,w):
        raise ValueError(f'RGB/depth/sem shape mismatch: {npz}')
    if K.shape != (3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:
        raise ValueError(f'Bad intrinsics: {npz}')
    v,u = np.mgrid[0:h:stride,0:w:stride]
    z = depth[::stride,::stride]; labels = sem[::stride,::stride]
    good = np.isfinite(z) & (z>0)
    static = good & np.isin(labels, STATIC)
    n_dynamic = int(np.count_nonzero(good & np.isin(labels,[0,1,2])))
    n_other = int(np.count_nonzero(good & ~np.isin(labels,STATIC) & ~np.isin(labels,[0,1,2])))
    u = u[static].astype(np.float64); v = v[static].astype(np.float64)
    z = z[static].astype(np.float64)*s
    if norm: u,v = (u+.5)/w,(v+.5)/h
    p = np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))
    world = p @ T[:3,:3].T + T[:3,3]
    if not np.isfinite(world).all(): raise ValueError(f'Nonfinite world points: {npz}')
    rgb = bgr[::stride,::stride][static][:,::-1]
    return world,labels[static].astype(np.int64),rgb,n_dynamic,n_other,int(good.size-good.sum())


class Map:
    # Entry: [distinct-frame count, raw point count, sum of per-frame XYZ means,
    # sum of per-frame RGB means, sum of per-frame class fractions, first, last].
    def __init__(self,size,max_voxels):
        self.size=size; self.max_voxels=max_voxels; self.cells={}

    def update(self,xyz,labels,rgb,frame):
        if len(xyz)==0: return 0
        lattice = np.floor(xyz/self.size)
        if np.abs(lattice).max()>1e7: raise ValueError('Pathological voxel coordinates')
        keys,inv,cnt = np.unique(lattice.astype(np.int64),axis=0,return_inverse=True,return_counts=True)
        inv=inv.reshape(-1)
        xyzsum=np.zeros((len(keys),3)); rgbsum=np.zeros_like(xyzsum)
        votes=np.zeros((len(keys),len(NAMES)))
        np.add.at(xyzsum,inv,xyz); np.add.at(rgbsum,inv,rgb)
        np.add.at(votes,(inv,labels),1)
        xyzsum/=cnt[:,None]; rgbsum/=cnt[:,None]; votes/=cnt[:,None]
        for i,key in enumerate(map(tuple,keys.tolist())):
            a=self.cells.get(key)
            if a is None:
                self.cells[key]=[1,int(cnt[i]),xyzsum[i].copy(),rgbsum[i].copy(),votes[i].copy(),frame,frame]
            else:
                a[0]+=1; a[1]+=int(cnt[i]); a[2]+=xyzsum[i]; a[3]+=rgbsum[i]; a[4]+=votes[i]; a[6]=frame
        if len(self.cells)>self.max_voxels:
            raise RuntimeError('Voxel limit exceeded; inspect depth or use larger voxel size')
        return len(keys)

    def arrays(self):
        if not self.cells: raise ValueError('No static surface observations')
        k=np.array(list(self.cells),dtype=np.int64)
        values=list(self.cells.values())
        n=np.array([a[0] for a in values],dtype=np.int32)
        raw=np.array([a[1] for a in values],dtype=np.int64)
        xyz=np.stack([a[2] for a in values])/n[:,None]
        rgb=np.clip(np.rint(np.stack([a[3] for a in values])/n[:,None]),0,255).astype(np.uint8)
        evidence=np.stack([a[4] for a in values]).astype(np.float32)
        cls=evidence.argmax(axis=1).astype(np.uint8)
        confidence=evidence.max(axis=1)/n
        return dict(voxel_keys=k,frame_count=n,point_count=raw,centroid_enu=xyz,
                    rgb=rgb,class_evidence=evidence,semantic_id=cls,
                    class_vote_fraction=confidence,first_frame=np.array([a[5] for a in values]),
                    last_frame=np.array([a[6] for a in values]))


def vertices(xyz,rgb):
    a=np.empty(len(xyz),dtype=VERTEX_DTYPE)
    for i,k in enumerate(('x','y','z')): a[k]=xyz[:,i]
    for i,k in enumerate(('red','green','blue')): a[k]=rgb[:,i]
    return a


def write_cloud(path,xyz,rgb):
    a=vertices(xyz,rgb)
    header=('ply\nformat binary_little_endian 1.0\ncomment ENU surface observations; telemetry-scale geometry unverified\n'
            f'element vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with path.open('wb') as f: f.write(header.encode('ascii')); a.tofile(f)


def faces(keys):
    if not len(keys): return np.empty((0,4,3),np.int64),np.empty(0,np.int64),np.empty((0,3),np.int64)
    occ=set(map(tuple,keys.tolist())); q=[]; owner=[]; normals=[]
    for d,c in SIDES:
        keep=np.fromiter((tuple(k) not in occ for k in (keys+np.array(d)).tolist()),bool,count=len(keys))
        ix=np.flatnonzero(keep)
        if len(ix):
            q.append(keys[ix,None,:]+CORNERS[np.array(c)][None,:,:]); owner.append(ix)
            normals.append(np.broadcast_to(d,(len(ix),3)))
    return np.concatenate(q),np.concatenate(owner),np.concatenate(normals)


def write_mesh(path,quads,rgb):
    # Actual outward triangles, vertex colors. No inferred interior volume.
    if not len(quads): raise ValueError('No faces to export')
    a=vertices(quads.reshape(-1,3),np.repeat(rgb,4,axis=0))
    a,inv=np.unique(a,return_inverse=True); ix=inv.reshape(-1,4)
    tris=np.stack((ix[:,[0,1,2]],ix[:,[0,2,3]]),axis=1).reshape(-1,3)
    rec=np.empty(len(tris),dtype=[('count','u1'),('indices','<i4',(3,))])
    rec['count']=3; rec['indices']=tris
    header=('ply\nformat binary_little_endian 1.0\ncomment ENU observed surface voxels only; not a verified safety map\n'
            f'element vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\n'
            f'element face {len(rec)}\nproperty list uchar int vertex_indices\nend_header\n')
    with path.open('wb') as f: f.write(header.encode('ascii')); a.tofile(f); rec.tofile(f)
    return len(a),len(rec)


class View:
    def __init__(self,keys,size,trajectory,w=960,h=720):
        self.w=w; self.h=h; self.size=size
        az,el=np.deg2rad([-60,35])
        self.eye=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        self.right=np.array([-np.sin(az),np.cos(az),0]); self.up=np.cross(self.eye,self.right)
        lo=keys.min(axis=0)*size; hi=(keys.max(axis=0)+1)*size
        pts=np.vstack([lo+(hi-lo)*CORNERS,trajectory])
        xy=self.project(pts); low,high=xy.min(axis=0),xy.max(axis=0)
        self.center=(low+high)/2
        self.scale=min((w-80)/max(high[0]-low[0],.01),(h-130)/max(high[1]-low[1],.01))
        self.offset=np.array([w/2,h/2+12])

    def project(self,p): return np.stack((p@self.right,-(p@self.up)),axis=-1)
    def pixels(self,p): return np.rint((self.project(p)-self.center)*self.scale+self.offset).astype(np.int32)

    def draw(self,keys,colors,position=None,trail=None,title='FUSED SEMANTIC SURFACES'):
        canvas=np.full((self.h,self.w,3),(24,23,22),np.uint8)
        q,owner,norm=faces(keys)
        keep=norm@self.eye>1e-9
        q=q[keep]*self.size; c=colors[owner[keep]]; norm=norm[keep]
        if len(q):
            pix=self.pixels(q); order=np.argsort(q.mean(axis=1)@self.eye,kind='stable')
            light=np.array([-.4,-.5,1.]); light/=np.linalg.norm(light)
            shade=.66+.34*np.clip(norm@light,0,1)
            bgr=np.clip(c*shade[:,None],0,255).astype(np.uint8)[:,::-1]
            for i in order: cv2.fillConvexPoly(canvas,pix[i],tuple(map(int,bgr[i])),lineType=cv2.LINE_8)
        if trail is not None and len(trail)>1:
            cv2.polylines(canvas,[self.pixels(trail)],False,(245,245,245),1,cv2.LINE_AA)
        if position is not None:
            x,y=map(int,self.pixels(position)); cv2.circle(canvas,(x,y),6,(245,245,245),-1,cv2.LINE_AA)
            cv2.putText(canvas,'drone',(x+10,y-8),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(canvas,title,(20,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(canvas,'Observed surfaces only | approximate ENU metres',(20,self.h-18),cv2.FONT_HERSHEY_SIMPLEX,.48,(180,180,180),1,cv2.LINE_AA)
        return canvas


def write_png(path,img):
    if not cv2.imwrite(str(path),img): raise IOError(f'Failed writing {path}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=BASE); p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--video',default='vid_11'); p.add_argument('--expected-frames',type=int,default=750)
    p.add_argument('--voxel-size',type=float,default=.20); p.add_argument('--stride',type=int,default=8)
    p.add_argument('--min-frames',type=int,default=3); p.add_argument('--max-voxels',type=int,default=250000)
    p.add_argument('--render-every',type=int,default=5,help='Render every N processed frames; 0 disables video')
    p.add_argument('--fps',type=float,default=5); p.add_argument('--out-dir',type=Path)
    a=p.parse_args()
    if a.voxel_size<=0 or min(a.stride,a.min_frames,a.max_voxels,a.expected_frames)<1 or a.render_every<0 or a.fps<=0:
        p.error('Invalid settings')
    run=a.base/'outputs/seeandsay_full_test'; root=a.base/'outputs/temporal_mapping'/a.video
    out=a.out_dir or root/'voxel_fusion_v1_020m'
    with np.load(root/'camera_poses_scaled.npz',allow_pickle=False) as f:
        ids,times,T,scales=[f[k].copy() for k in ('frame_ids','timestamps','T_wc','depth_scale')]
    n=len(ids)
    assert n==a.expected_frames and ids.shape==times.shape==scales.shape==(n,) and T.shape==(n,4,4)
    assert np.all(np.diff(ids)>0) and np.all(np.diff(times)>0) and np.all(scales>0)
    assert np.isfinite(T).all() and np.isfinite(scales).all() and np.isfinite(times).all()
    assert np.allclose(T[:,3,:],[0,0,0,1])
    R=T[:,:3,:3]; assert np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-6) and np.allclose(np.linalg.det(R),1)
    with (run/'manifest.csv').open() as f:
        rows={int(r['source_frame']):r for r in csv.DictReader(f) if r['video']==a.video}
    assert set(rows)==set(map(int,ids)), 'Manifest/pose frame mismatch'
    archives={rows[int(i)]['archive'] for i in ids}; assert len(archives)==1
    archive=a.data/next(iter(archives))
    npzs=[run/'fused'/f'{a.video}_f{int(i):06d}.npz' for i in ids]
    missing=[str(f) for f in npzs if not f.is_file()]
    if missing: raise FileNotFoundError(f'{len(missing)} missing predictions; first: {missing[0]}')
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); m=Map(a.voxel_size,a.max_voxels); snapshots=[]; metrics=[]
    with tarfile.open(archive,'r:*') as tf:
        # Same member-name matching as the successful SIFT optimizer.
        wanted={rows[int(i)]['image'].lstrip('./') for i in ids}
        members={}
        for member in tf:
            key='/'.join(member.name.lstrip('./').split('/')[-2:])
            if member.isfile() and key in wanted:
                if key in members: raise ValueError(f'Duplicate RGB archive entry {key}')
                members[key]=member
        if set(members)!=wanted: raise ValueError(f'Missing RGB archive entries: {wanted-set(members)}')
        for j,frame in enumerate(ids):
            key=rows[int(frame)]['image'].lstrip('./')
            with tf.extractfile(members[key]) as f: raw=f.read()
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError(f'Bad image {frame}')
            world,lab,rgb,dynamic,other,invalid=sample_frame(npzs[j],bgr,T[j],scales[j],a.stride)
            seen=m.update(world,lab,rgb,int(frame))
            metrics.append([int(frame),float(times[j]),float(scales[j]),len(world),dynamic,other,invalid,seen,len(m.cells)])
            if a.render_every and (j%a.render_every==0 or j==n-1) and m.cells:
                state=m.arrays(); ok=state['frame_count']>=a.min_frames
                # Store only preview data, not repeated PLY/NPZ exports.
                thumb=cv2.resize(bgr,(720,405),interpolation=cv2.INTER_AREA)
                snapshots.append((j,state['voxel_keys'][ok],state['semantic_id'][ok],thumb))
            if (j+1)%25==0 or j+1==n:
                print(f'Fusion {j+1}/{n} | voxels={len(m.cells):,} | elapsed={time.monotonic()-start:.1f}s',flush=True)
    state=m.arrays(); ok=state['frame_count']>=a.min_frames
    np.savez_compressed(out/'fused_voxel_map.npz',**state,voxel_size_m=a.voxel_size,
                        class_names=np.array(NAMES),frame_ids=ids,timestamps=times,T_wc=T,depth_scale=scales,
                        static_class_ids=STATIC)
    with (out/'fusion_metrics.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['source_frame','time_s','depth_scale','static_points','dynamic_excluded',
            'other_excluded','invalid_depth','observed_voxels','cumulative_voxels']); w.writerows(metrics)
    if not ok.any(): raise ValueError('No voxels reach min-frames; raw map and metrics saved')
    keys=state['voxel_keys'][ok]; xyz=state['centroid_enu'][ok]; rgb=state['rgb'][ok]; sem=COLORS[state['semantic_id'][ok]]
    write_cloud(out/'fused_rgb_cloud.ply',xyz,rgb); write_cloud(out/'fused_semantic_cloud.ply',xyz,sem)
    q,owner,_=faces(keys); q=q*a.voxel_size
    nv,nf=write_mesh(out/'fused_semantic_mesh.ply',q,sem[owner]); write_mesh(out/'fused_rgb_mesh.ply',q,rgb[owner])
    view=View(keys,a.voxel_size,T[:,:3,3])
    write_png(out/'semantic_map_preview.png',view.draw(keys,sem,T[-1,:3,3],T[:,:3,3]))
    write_png(out/'rgb_map_preview.png',view.draw(keys,rgb,T[-1,:3,3],T[:,:3,3],title='FUSED RGB SURFACES'))
    config=dict(video=a.video,frames=n,voxel_size_m=a.voxel_size,stride=a.stride,min_display_frames=a.min_frames,
                observed_voxels=len(state['voxel_keys']),displayed_voxels=int(ok.sum()),semantic_mesh_vertices=nv,
                semantic_mesh_triangles=nf,static_sample_count=int(state['point_count'].sum()),
                excluded_dynamic_samples=sum(r[4] for r in metrics),excluded_other_samples=sum(r[5] for r in metrics),
                class_names=NAMES,static_class_ids=STATIC.tolist(),render_every=a.render_every,preview_fps=a.fps,
                preview_frames=len(snapshots),coordinate_system='local ENU; telemetry-referenced, unverified metric scale',
                limitations='Observed surfaces only; no free-space carving, dynamic hazard tracking, or delivery scoring. Class votes are not calibrated probabilities.')
    (out/'summary.json').write_text(json.dumps(config,indent=2)+'\n')
    print(f'Map saved: {len(state["voxel_keys"]):,} total voxels, {ok.sum():,} displayed, {nf:,} semantic mesh triangles',flush=True)
    if snapshots:
        # Fixed map view determined from final supported map, trajectory and all snapshots.
        nonempty=[k for _,k,_,_ in snapshots if len(k)]
        view=View(np.vstack([keys]+nonempty),a.voxel_size,T[:,:3,3])
        video=out/'temporal_semantic_preview.mp4'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(1680,720))
        if not writer.isOpened(): raise RuntimeError('Video codec unavailable; map exports are already saved')
        try:
            for k,(j,keys_j,labels_j,thumb) in enumerate(snapshots):
                canvas=np.full((720,1680,3),(24,23,22),np.uint8)
                canvas[100:505,:720]=thumb
                canvas[:,720:]=view.draw(keys_j,COLORS[labels_j],T[j,:3,3],T[:j+1,:3,3])
                cv2.putText(canvas,f'{a.video} | frame {int(ids[j])} ({j+1}/{n})',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
                cv2.putText(canvas,f'Source t={times[j]:.1f}s | scale={scales[j]:.3f} | up={T[j,2,3]:.2f}m',(20,65),cv2.FONT_HERSHEY_SIMPLEX,.52,(200,200,200),1,cv2.LINE_AA)
                cv2.putText(canvas,f'Persistent voxels with >= {a.min_frames} frame observations: {len(keys_j):,}',(20,540),cv2.FONT_HERSHEY_SIMPLEX,.52,(200,200,200),1,cv2.LINE_AA)
                cv2.putText(canvas,'Semantic surface map, not delivery-zone certification',(20,570),cv2.FONT_HERSHEY_SIMPLEX,.48,(200,200,200),1,cv2.LINE_AA)
                for b,cls in enumerate(STATIC):
                    x=20+(b%4)*172; y=605+(b//4)*28
                    cv2.rectangle(canvas,(x,y-12),(x+13,y+1),tuple(map(int,COLORS[cls,::-1])),-1)
                    cv2.putText(canvas,NAMES[cls],(x+19,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1,cv2.LINE_AA)
                writer.write(canvas)
                if (k+1)%25==0 or k+1==len(snapshots): print(f'Render {k+1}/{len(snapshots)}',flush=True)
        finally: writer.release()
        if not video.is_file() or video.stat().st_size<1024: raise IOError('Video output missing or empty')
    print(f'Completed in {time.monotonic()-start:.1f}s | outputs: {out}',flush=True)

if __name__=='__main__': main()
