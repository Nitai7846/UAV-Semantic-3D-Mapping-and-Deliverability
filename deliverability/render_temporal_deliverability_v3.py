#!/usr/bin/env python3
"""Offline causal surface-map replay with dynamic-observation vetoes, not a safety system.
Requires fuse_temporal_voxels.py and score_fused_deliverability.py alongside this file.
"""
import argparse
import csv
import json
import tarfile
import time
from pathlib import Path
import cv2
import numpy as np
import fuse_temporal_voxels as fusion
import score_fused_deliverability_v3 as scoring


def project(u, v, z, K, norm, shape, T, scale):
    h,w=shape
    u=u.astype(float); v=v.astype(float); z=z.astype(float)*scale
    if norm: u,v=(u+.5)/w,(v+.5)/h
    p=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))
    return p@T[:3,:3].T+T[:3,3]


def observations(path,bgr,T,scale,stride,dyn_stride):
    with np.load(path,allow_pickle=False) as f:
        depth,sem,K=f['depth_m'],f['semantic_id'],f['intrinsics']
        norm=bool(f['is_normalized'])
        assert list(map(str,f['class_names']))==fusion.NAMES
    h,w=depth.shape
    assert bgr.shape[:2]==sem.shape==depth.shape
    assert K.shape==(3,3) and np.isfinite(K).all() and min(K[0,0],K[1,1])>0
    v,u=np.mgrid[0:h:stride,0:w:stride]; z=depth[::stride,::stride]; lab=sem[::stride,::stride]
    good=np.isfinite(z)&(z>0)&np.isin(lab,fusion.STATIC)
    xyz=project(u[good],v[good],z[good],K,norm,(h,w),T,scale)
    rgb=bgr[::stride,::stride][good][:,::-1]; labels=lab[good].astype(np.int64)
    dynamic=np.isin(sem,[0,1,2]); valid=dynamic&np.isfinite(depth)&(depth>0)
    # Use a finer dynamic grid, plus fallback samples for small components.
    vv,uu=np.nonzero(valid[::dyn_stride,::dyn_stride]); vv*=dyn_stride; uu*=dyn_stride
    unresolved=0
    boxes=[]
    for cls in (0,1,2):
        if not np.any(sem==cls): continue
        n,components,stats,_=cv2.connectedComponentsWithStats((sem==cls).astype(np.uint8),8)
        for c in range(1,n):
            x,y,bw,bh,area=map(int,stats[c])
            if area<16: continue  # ignore tiny segmentation speckles for component checks only
            boxes.append((x,y,bw,bh,cls))
            region=(components[y:y+bh,x:x+bw]==c)&valid[y:y+bh,x:x+bw]
            ry,rx=np.nonzero(region)
            if len(rx)<3:
                unresolved+=1; continue
            # Components with fewer than 3 grid samples get up to 16 extra valid points.
            sy,sx=np.nonzero(region & ((np.arange(y,y+bh)[:,None]%dyn_stride)==0) & ((np.arange(x,x+bw)[None,:]%dyn_stride)==0))
            if len(sx)<3:
                jj=np.linspace(0,len(rx)-1,min(16,len(rx)),dtype=int)
                vv=np.r_[vv,ry[jj]+y]; uu=np.r_[uu,rx[jj]+x]
    if dynamic.any() and not len(uu): unresolved=max(1,unresolved)
    dyn=project(uu,vv,depth[vv,uu],K,norm,(h,w),T,scale)
    return xyz,labels,rgb,dyn,boxes,unresolved,int(np.count_nonzero(sem==0)),int(dynamic.sum()),K,norm


def columns(xyz,size):
    if not len(xyz): return np.empty((0,2),np.int64),np.empty(0)
    keys,inv=np.unique(np.floor(xyz[:,:2]/size).astype(np.int64),axis=0,return_inverse=True)
    inv=inv.reshape(-1); cnt=np.bincount(inv); z=np.bincount(inv,weights=xyz[:,2])/cnt
    return keys,z


class Dynamic:
    def __init__(self,size,clear_frames=3,margin=.5):
        self.size=size; self.clear_frames=clear_frames; self.margin=margin
        self.hazards={}; self.ground={}; self.last_unresolved=-np.inf
        self.offsets=[]
        n=int(np.ceil(margin/size))+1
        for x in range(-n,n+1):
            for y in range(-n,n+1):
                # Include cell extent in horizontal exclusion.
                if np.hypot(x,y)*size<=margin+size*np.sqrt(2): self.offsets.append((x,y))
    def update(self,xyz,labels,dyn,j,t,unresolved):
        cur,_=columns(dyn,self.size); cur=set(map(tuple,cur.tolist()))
        near={(x+dx,y+dy) for x,y in cur for dx,dy in self.offsets}
        ground,z=columns(xyz[np.isin(labels,[4,5])],self.size)
        seen={tuple(k):float(h) for k,h in zip(ground,z) if tuple(k) not in near}
        if unresolved: self.last_unresolved=t
        for k in list(self.hazards):
            if k in near or unresolved or k not in seen:
                self.hazards[k]=0
            else:
                self.hazards[k]+=1
                if self.hazards[k]>=self.clear_frames: del self.hazards[k]
        for k in near: self.hazards[k]=0; self.ground.pop(k,None)
        # Only ground actually observed in this frame updates freshness.
        if not unresolved:
            for k,h in seen.items(): self.ground[k]=(t,h)
        return cur
    def status(self,r,g,a,t,fresh_seconds,required_fraction):
        size=self.size; x,y,k=scoring.disk(a.radius+a.buffer,size)
        offsets=np.column_stack([np.rint(x[k]/size),np.rint(y[k]/size)]).astype(int)
        center=np.array([r['grid_x'],r['grid_y']])+g['lo']
        footprint=offsets+center
        keys=list(map(tuple,footprint.tolist()))
        blocked=any(k in self.hazards for k in keys)
        # Include observation time and consistency with the fitted ground plane.
        fresh=0
        for key,off in zip(keys,offsets):
            ob=self.ground.get(key)
            expected=r['up']+size*(r['plane_a']*off[0]+r['plane_b']*off[1])
            if ob is not None and ob[0]>self.last_unresolved and t-ob[0]<=fresh_seconds and abs(ob[1]-expected)<=a.max_step:
                fresh+=1
        frac=fresh/len(keys)
        if blocked: return 'BLOCKED',frac
        if frac<required_fraction or t-self.last_unresolved<=fresh_seconds: return 'UNCONFIRMED',frac
        return 'NO DETECTION',frac


def text(img,s,xy,scale=.5,color=(225,225,225)):
    cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def rings(img,view,records,a):
    theta=np.linspace(0,2*np.pi,181)
    for r,status,fresh in records:
        bgr={'BLOCKED':(210,35,255),'UNCONFIRMED':(160,160,160),'NO DETECTION':(30,230,230)}[status]
        for rad in (a.radius,a.radius+a.buffer):
            x=rad*np.cos(theta); y=rad*np.sin(theta)
            p=np.column_stack((r['east']+x,r['north']+y,r['up']+r['plane_a']*x+r['plane_b']*y+.04))
            cv2.polylines(img,[view.pixels(p)],True,bgr,2,cv2.LINE_AA)
        px,py=map(int,view.pixels(np.array([r['east'],r['north'],r['up']+.1])))
        suffix=' | GEO?' if r['conflict_pct']>0 else ''
        text(img,f"#{r['rank']} {status}{suffix}",(max(5,min(view.w-285,px)),max(48,min(view.h-35,py))),.48,bgr)



def conflict_pct(r,g,a,size):
    x,y,k=scoring.disk(a.radius+a.buffer,size)

    rr=r['grid_y']+np.rint(y[k]/size).astype(int)
    cc=r['grid_x']+np.rint(x[k]/size).astype(int)

    valid=(rr>=0)&(rr<g['conflict'].shape[0])&(
        cc>=0)&(cc<g['conflict'].shape[1])

    return 100*float(
        g['conflict'][rr[valid],cc[valid]].sum()
    )/len(rr)


def rgb_rings(img,records,a,K,norm,shape,T):
    h,w=shape
    H,W=img.shape[:2]

    theta=np.linspace(0,2*np.pi,181)

    def pixels(p):
        cam=(p-T[:3,3])@T[:3,:3]

        with np.errstate(divide='ignore',invalid='ignore'):
            u=K[0,0]*cam[:,0]/cam[:,2]+K[0,2]
            v=K[1,1]*cam[:,1]/cam[:,2]+K[1,2]

        if norm:
            u,v=u*w-.5,v*h-.5

        uv=np.column_stack((
            (u+.5)*W/w-.5,
            (v+.5)*H/h-.5
        ))

        valid=(cam[:,2]>1e-6)&np.isfinite(uv).all(
            axis=1)&(np.abs(uv)<1e6).all(axis=1)

        return uv,valid

    for r,status,fresh in records:

        color={
            'BLOCKED':(210,35,255),
            'UNCONFIRMED':(160,160,160),
            'NO DETECTION':(30,230,230)
        }[status]

        for rad,thickness in [
            (a.radius,2),
            (a.radius+a.buffer,1)
        ]:

            x=rad*np.cos(theta)
            y=rad*np.sin(theta)

            p=np.column_stack((
                r['east']+x,
                r['north']+y,
                r['up']+r['plane_a']*x+r['plane_b']*y
            ))

            uv,ok=pixels(p)

            for i in range(len(uv)-1):
                if not (ok[i] and ok[i+1]):
                    continue

                p1=tuple(np.rint(uv[i]).astype(int))
                p2=tuple(np.rint(uv[i+1]).astype(int))

                visible,p1,p2=cv2.clipLine(
                    (0,0,W,H),p1,p2
                )

                if visible:
                    cv2.line(
                        img,p1,p2,color,thickness,cv2.LINE_AA
                    )

        uv,ok=pixels(np.array([[
            r['east'],r['north'],r['up']
        ]]))

        if ok[0] and 0<=uv[0,0]<W and 0<=uv[0,1]<H:
            x,y=np.rint(uv[0]).astype(int)

            suffix=' GEO?' if r['conflict_pct']>0 else ''

            text(
                img,
                f"#{r['rank']} {status}{suffix}",
                (max(2,min(W-220,x)),max(18,min(H-5,y))),
                .5,color
            )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=fusion.BASE); p.add_argument('--data',type=Path,default=fusion.DATA)
    p.add_argument('--video',default='vid_11'); p.add_argument('--out-dir',type=Path)
    p.add_argument('--render-every',type=int,default=5); p.add_argument('--fps',type=float,default=5)
    p.add_argument('--stride',type=int,default=8); p.add_argument('--dynamic-stride',type=int,default=4)
    p.add_argument('--radius',type=float,default=1.5); p.add_argument('--buffer',type=float,default=.5)
    p.add_argument('--dynamic-margin',type=float,default=.5); p.add_argument('--clear-frames',type=int,default=3)
    p.add_argument('--fresh-seconds',type=float,default=2.); p.add_argument('--fresh-fraction',type=float,default=.9)
    p.add_argument('--limit',type=int,default=0,help='Debug only: process first N frames; default all')
    a=p.parse_args()
    if min(a.render_every,a.stride,a.dynamic_stride,a.clear_frames)<1 or min(a.fps,a.radius,a.fresh_seconds)<=0 or min(a.buffer,a.dynamic_margin,a.limit)<0 or not 0<a.fresh_fraction<=1: p.error('invalid settings')
    cv2.setNumThreads(2)
    root=a.base/'outputs/temporal_mapping'/a.video; run=a.base/'outputs/seeandsay_full_test'
    reference=root/'voxel_fusion_v1_020m/fused_voxel_map.npz'
    with np.load(reference,allow_pickle=False) as f:
        size=float(f['voxel_size_m']); refkeys=f['voxel_keys'][f['frame_count']>=3]; refids=f['frame_ids']
    with np.load(root/'camera_poses_scaled.npz',allow_pickle=False) as f:
        ids,times,T,scales=[f[k] for k in ('frame_ids','timestamps','T_wc','depth_scale')]
    assert np.array_equal(ids,refids) and np.all(np.diff(ids)>0) and np.all(np.diff(times)>0)
    assert np.isfinite(T).all() and np.isfinite(scales).all() and np.all(scales>0)
    with (run/'manifest.csv').open() as f:
        rows={int(r['source_frame']):r for r in csv.DictReader(f) if r['video']==a.video}
    assert set(rows)==set(map(int,ids))
    archives={rows[int(i)]['archive'] for i in ids}; assert len(archives)==1
    archive=a.data/next(iter(archives))
    n=min(a.limit,len(ids)) if a.limit else len(ids)
    out=a.out_dir or root/'voxel_fusion_v1_020m/temporal_deliverability_v3'
    out.mkdir(parents=True,exist_ok=False)
    cfg=scoring.parser().parse_args([]); cfg.radius=a.radius; cfg.buffer=a.buffer; cfg.pitch=size
    m=fusion.Map(size,250000); dyn=Dynamic(size,a.clear_frames,a.dynamic_margin)
    # Final map used ONLY for framing the fixed visualization, never for scores or candidates.
    view=fusion.View(refkeys,size,T[:,:3,3]); start=time.monotonic()
    writer=cv2.VideoWriter(str(out/'temporal_deliverability.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(1680,720))
    if not writer.isOpened(): raise RuntimeError('Video writer failed')
    render_count=0; blocked_renders=0; person_frames=0; unresolved_frames=0; last=None
    try:
        with (out/'dynamic_frames.csv').open('w') as df,(out/'temporal_metrics.csv').open('w') as mf,(out/'temporal_candidates.csv').open('w') as cf,tarfile.open(archive,'r:*') as tf:
            dw=csv.writer(df); mw=csv.writer(mf); cw=csv.writer(cf)
            dw.writerow(['frame','time_s','person_pixels','dynamic_pixels','dynamic_points','unlocalized_components','current_dynamic_columns','latched_hazard_columns'])
            mw.writerow(['frame','time_s','supported_voxels','accepted_static','ranked_static','blocked','unconfirmed','no_detection','max_clearance_m'])
            cw.writerow(['frame','time_s','rank','east','north','up','static_score','clearance_m','status','fresh_ground_fraction','csf_conflict_pct','geometry_status','plane_a','plane_b'])
            wanted={rows[int(i)]['image'].lstrip('./') for i in ids[:n]}; members={}
            for member in tf:
                key='/'.join(member.name.lstrip('./').split('/')[-2:])
                if member.isfile() and key in wanted: members[key]=member
            assert set(members)==wanted,'Missing RGB frames'
            for j in range(n):
                frame=int(ids[j]); t=float(times[j]); key=rows[frame]['image'].lstrip('./')
                with tf.extractfile(members[key]) as f: raw=f.read()
                bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if bgr is None: raise ValueError(f'Bad image {frame}')
                xyz,lab,rgb,points,boxes,unresolved,person_pixels,dynamic_pixels,K,norm=observations(run/'fused'/f'{a.video}_f{frame:06d}.npz',bgr,T[j],scales[j],a.stride,a.dynamic_stride)
                m.update(xyz,lab,rgb,frame); cur=dyn.update(xyz,lab,points,j,t,unresolved)
                person_frames+=int(person_pixels>0); unresolved_frames+=int(unresolved>0)
                dw.writerow([frame,t,person_pixels,dynamic_pixels,len(points),unresolved,len(cur),len(dyn.hazards)])
                if j%a.render_every==0 or j==n-1:
                    if m.cells:
                        state=m.arrays(); ok=state['frame_count']>=cfg.min_frames
                        keys=state['voxel_keys'][ok]; cent=state['centroid_enu'][ok]; labels=state['semantic_id'][ok]; votes=state['class_vote_fraction'][ok]
                    else:
                        keys=np.empty((0,3),np.int64); cent=np.empty((0,3)); labels=np.empty(0,np.uint8); votes=np.empty(0)
                    records=[]; chosen=[]; statuses=[]; clearance=0.
                    colors=np.empty((0,3),np.uint8)
                    if len(keys)>=3:
                        ground=scoring.ground_csf(cent,cfg); g=scoring.score_map(keys,cent,labels,votes,ground,size,cfg)
                        records,chosen,_,_=scoring.candidate_search(g,size,cfg); clearance=float(g['clearance'].max())
                        for r in chosen: r['conflict_pct']=conflict_pct(r,g,cfg,size)
                        colors=scoring.colors(g['voxel_score']); statuses=[(r,*dyn.status(r,g,cfg,t,a.fresh_seconds,a.fresh_fraction)) for r in chosen]
                        # Amber highlights recovered ground.
                        uncertain=g['conflict'] & g['base']
                        colors[uncertain[g['iy'],g['ix']]]=[165,115,55]
                        # Magenta is a latched dynamic hazard, not a static suitability score.
                        hazard=np.fromiter((tuple(k) in dyn.hazards for k in keys[:,:2]),bool,count=len(keys)); colors[hazard]=[220,40,220]
                    # Render observed dynamic surface voxels for this frame only; no persistence in static map.
                    dkeys=np.unique(np.floor(points/size).astype(np.int64),axis=0) if len(points) else np.empty((0,3),np.int64)
                    occupied=set(map(tuple,keys.tolist())); keep=np.fromiter((tuple(k) not in occupied for k in dkeys),bool,count=len(dkeys)); dkeys=dkeys[keep]
                    display_keys=np.concatenate((keys,dkeys)); display_colors=np.concatenate((colors,np.tile([255,50,255],(len(dkeys),1)).astype(np.uint8)))
                    canvas=np.full((720,1680,3),(24,23,22),np.uint8)
                    overlay=bgr.copy()
                    for x,y,w,h,cls in boxes:
                        cv2.rectangle(overlay,(x,y),(x+w,y+h),(255,50,255),2)
                        text(overlay,fusion.NAMES[cls],(x,max(20,y-6)),.65,(255,50,255))
                    rgb_panel=cv2.resize(overlay,(720,405),interpolation=cv2.INTER_AREA)
                    rgb_rings(rgb_panel,statuses,cfg,K,norm,bgr.shape[:2],T[j])
                    canvas[100:505,:720]=rgb_panel
                    panel=view.draw(display_keys,display_colors,T[j,:3,3],T[:j+1,:3,3],title='PERSISTENT MAP | SURFACE SUITABILITY')
                    rings(panel,view,statuses,cfg); canvas[:,720:]=panel
                    counts={s:sum(status==s for _,status,_ in statuses) for s in ('BLOCKED','UNCONFIRMED','NO DETECTION')}
                    blocked_renders+=int(counts['BLOCKED']>0)
                    text(canvas,f'{a.video} | frame {frame} ({j+1}/{n})',(20,35),.65)
                    text(canvas,f'Source t={t:.1f}s | scale={scales[j]:.3f} | relative up={T[j,2,3]:.2f}m',(20,65))
                    text(canvas,f"Voxels: {len(keys):,} | Candidates: {len(chosen)} | GEO?: {sum(r['conflict_pct']>0 for r in chosen)}",(20,535))
                    text(canvas,f'Blocked: {counts["BLOCKED"]} | Unconfirmed: {counts["UNCONFIRMED"]} | No detection: {counts["NO DETECTION"]}',(20,565))
                    text(canvas,f'Dynamic observations: {len(cur)} columns | Latched hazard: {len(dyn.hazards)}',(20,595),.48,(255,90,255))
                    text(canvas,f'Unlocalized components: {unresolved} | Footprint {a.radius:g}m + buffer {a.buffer:g}m',(20,625),.48)
                    text(canvas,'Gray-green: suitability | amber: ground conflict | magenta: hazard',(20,655),.48)
                    text(canvas,'GEO? = geometry uncertain | yellow: no detection, NOT verified clear',(20,685),.46)
                    writer.write(canvas); render_count+=1; last=canvas
                    mw.writerow([frame,t,len(keys),len(records),len(chosen),counts['BLOCKED'],counts['UNCONFIRMED'],counts['NO DETECTION'],clearance])
                    for r,status,fresh in statuses: cw.writerow([frame,t,r['rank'],r['east'],r['north'],r['up'],r['score'],r['clearance_m'],status,fresh,r['conflict_pct'],'CSF_CONFLICT' if r['conflict_pct']>0 else 'NO_CSF_CONFLICT',r['plane_a'],r['plane_b']])
                    mf.flush(); cf.flush()
                if (j+1)%25==0 or j==n-1:
                    df.flush(); print(f'Replay {j+1}/{n} | voxels={len(m.cells):,} | dynamic={len(cur)} | hazards={len(dyn.hazards)} | renders={render_count} | elapsed={time.monotonic()-start:.1f}s',flush=True)
    finally: writer.release()
    if last is not None: fusion.write_png(out/'final_video_frame.png',last)
    if not (out/'temporal_deliverability.mp4').stat().st_size>1024: raise IOError('Empty video')
    summary=dict(frames=n,rendered_frames=render_count,person_mask_frames=person_frames,unlocalized_component_frames=unresolved_frames,rendered_frames_with_blocked_candidate=blocked_renders,voxel_size_m=size,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},limitations='Offline globally fitted scales and poses; surface accumulation and candidate scoring use past/current observations only. Dynamic mask/depth and projected-column heuristic, not tracking or confirmed free space; unknown overhead, unverified metric scale. Candidate ranks are static; status overlays veto or flag uncertainty, never certify safety. V3 retains CSF-only conflicts as geometry uncertainty. RGB rings are not occlusion-tested.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)
    print('Saved to:',out,flush=True)

if __name__=='__main__': main()
