#!/usr/bin/env python3
"""Static, observed-surface deliverability heuristic for a saved ENU voxel map.
No model inference, map modification, free-space inference or safety certification.
Run beside fuse_temporal_voxels.py in temporal_mapping/.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from fuse_temporal_voxels import NAMES, faces, write_cloud, write_mesh, View, write_png

BASE = Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
DEFAULT = BASE/'outputs/temporal_mapping/vid_11/voxel_fusion_v1_020m/fused_voxel_map.npz'

def ground_csf(xyz, a):
    import CSF
    if len(xyz)<3: return np.zeros(len(xyz), bool)
    # Points already have East, North, Up axes. Do NOT apply camera-axis flips.
    p=np.ascontiguousarray(xyz-np.median(xyz,axis=0),dtype=np.float64)
    if np.prod(np.ceil(np.ptp(p[:,:2],axis=0)/a.cloth)+8)>2_000_000:
        raise ValueError('CSF extent too large')
    csf=CSF.CSF(); csf.params.cloth_resolution=a.cloth
    csf.params.class_threshold=a.csf_threshold; csf.params.rigidness=2
    csf.params.interations=500; csf.params.bSloopSmooth=False
    csf.setPointCloud(p)
    g,ng=CSF.VecInt(),CSF.VecInt(); csf.do_filtering(g,ng)
    gi,ni=np.asarray(list(g),int),np.asarray(list(ng),int)
    both=np.r_[gi,ni]
    if len(both)!=len(p) or len(np.unique(both))!=len(p) or np.any(both<0) or np.any(both>=len(p)):
        raise RuntimeError('Invalid CSF indices')
    mask=np.zeros(len(p),bool); mask[gi]=True; return mask

def disk(r, size):
    n=int(np.ceil(r/size)); y,x=np.mgrid[-n:n+1,-n:n+1]*size
    return x,y,(x*x+y*y<=r*r+1e-9)

def local_planes(z,good,size,radius):
    # Weighted local least squares z = ax+by+c, relative to each grid cell.
    x,y,k=disk(radius,size); k=k.astype(float)
    w=good.astype(float); q=np.where(good,z,0.)
    def cor(v,kernel): return ndi.correlate(v,kernel,mode='constant',cval=0.)
    n=cor(w,k); sx=cor(w,k*x); sy=cor(w,k*y)
    xx=cor(w,k*x*x); yy=cor(w,k*y*y); xy=cor(w,k*x*y)
    sz=cor(q,k); xz=cor(q,k*x); yz=cor(q,k*y); zz=cor(q*q,k)
    det=xx*(yy*n-sy*sy)-xy*(xy*n-sy*sx)+sx*(xy*sy-yy*sx)
    ok=good&(n>=6)&(n>=.7*k.sum())&(det>1e-10)
    slope=np.full(z.shape,np.nan); rms=slope.copy()
    if ok.any():
        A=np.stack([xx,xy,sx,xy,yy,sy,sx,sy,n],axis=-1)[ok].reshape(-1,3,3)
        b=np.stack([xz,yz,sz],axis=-1)[ok]
        coef=np.linalg.solve(A,b[...,None])[...,0]
        slope[ok]=np.degrees(np.arctan(np.hypot(coef[:,0],coef[:,1])))
        rms[ok]=np.sqrt(np.maximum((zz[ok]-np.sum(coef*b,axis=1))/n[ok],0))
    return slope,rms

def score_map(keys,xyz,labels,confidence,ground,size,a):
    lo=keys[:,:2].min(axis=0); hi=keys[:,:2].max(axis=0)
    nx,ny=(hi-lo+1).tolist()
    if nx*ny>1_000_000: raise ValueError('Grid too large; inspect map')
    ix,iy=(keys[:,:2]-lo).T; col=iy*nx+ix; n=nx*ny
    eligible=ground & np.isin(labels,[4,5]) & (confidence>=a.min_vote)
    zmin=np.full(n,np.inf); zmax=np.full(n,-np.inf); zsum=np.zeros(n); cnt=np.zeros(n,int)
    np.minimum.at(zmin,col[eligible],xyz[eligible,2]); np.maximum.at(zmax,col[eligible],xyz[eligible,2])
    np.add.at(zsum,col[eligible],xyz[eligible,2]); np.add.at(cnt,col[eligible],1)
    semsum=np.zeros(n); np.add.at(semsum,col[eligible],np.where(labels[eligible]==5,1.,.9))
    z=np.full(n,np.nan); observed=cnt>0; z[observed]=zsum[observed]/cnt[observed]
    # A supported non-ground/obstacle/mixed semantic cell in the column blocks it.
    semantic_ok=np.isin(labels,[4,5]) & (confidence>=a.min_vote)
    blocked=np.zeros(n,bool); blocked[col[~semantic_ok]]=True
    conflict=np.zeros(n,bool); conflict[col[semantic_ok & ~ground]]=True
    span=np.zeros(n); span[observed]=zmax[observed]-zmin[observed]
    base=observed & ~blocked & (span<=a.max_step)
    shape=(ny,nx); z=z.reshape(shape); base=base.reshape(shape)
    conflict=(conflict & observed).reshape(shape)
    observed_columns=(np.bincount(col,minlength=n)>0).reshape(shape)
    slope,rms=local_planes(z,base,size,a.local_radius)
    good=base & np.isfinite(slope)&(slope<=a.max_slope)&(rms<=a.max_rms)
    # Distance to nearest unsupported/ineligible CELL, conservatively subtract half diagonal.
    clearance=np.maximum(ndi.distance_transform_edt(np.pad(good,1))[1:-1,1:-1]*size-size/np.sqrt(2),0.)
    weight=(semsum/np.maximum(cnt,1)).reshape(shape)
    dense=np.zeros(shape,float)
    dense[good]=100*weight[good]*np.exp(-(rms[good]/a.max_rms)**2)*np.clip((clearance[good]-1.)/3.,0,1)
    voxel_score=np.where(eligible,dense[iy,ix],0.)
    return dict(lo=lo,ix=ix,iy=iy,z=z,observed_columns=observed_columns,base=base,good=good,slope=slope,rms=rms,clearance=clearance,dense=dense,voxel_score=voxel_score,eligible=eligible,conflict=conflict)

def candidate_search(g,size,a):
    # Disk support including buffer; plane fit on footprint only.
    z=g['z']; good=g['good']; clear=g['clearance']; lo=g['lo']
    pitch=max(1,int(round(a.pitch/size)))
    x,y,k=disk(a.radius,size); x=x[k]; y=y[k]; offx=np.rint(x/size).astype(int); offy=np.rint(y/size).astype(int)
    A=np.column_stack([x,y,np.ones(len(x))]); rng=np.random.default_rng(42)
    records=[]; tested=0; rejected={'coverage':0,'plane':0}
    # Only centers on fixed ENU grid; clearance already accounts for unknown and boundaries.
    for iy in range((-int(lo[1]))%pitch,z.shape[0],pitch):
        for ix in range((-int(lo[0]))%pitch,z.shape[1],pitch):
            if not good[iy,ix]: continue
            tested+=1
            if clear[iy,ix]<a.radius+a.buffer:
                rejected['coverage']+=1; continue
            rr=iy+offy; cc=ix+offx
            if np.any(rr<0)|np.any(cc<0)|np.any(rr>=z.shape[0])|np.any(cc>=z.shape[1]) or not good[rr,cc].all():
                rejected['coverage']+=1; continue
            zz=z[rr,cc]; best=None; bestn=0; bestmed=np.inf
            for _ in range(64):
                jj=rng.choice(len(zz),3,replace=False)
                if abs(np.linalg.det(A[jj]))<1e-10: continue
                c=np.linalg.solve(A[jj],zz[jj]); e=np.abs(A@c-zz); inside=e<=a.inlier_tol
                nn=int(inside.sum()); med=float(np.median(e[inside])) if nn else np.inf
                if nn>bestn or (nn==bestn and med<bestmed): best,bestn,bestmed=inside,nn,med
            if best is None or bestn<12: rejected['plane']+=1; continue
            c=np.linalg.lstsq(A[best],zz[best],rcond=None)[0]; e=np.abs(A@c-zz)
            ratio=float(np.mean(e<=a.inlier_tol)); rms=float(np.sqrt(np.mean(e**2))); p95=float(np.percentile(e,95))
            slope=float(np.degrees(np.arctan(np.hypot(c[0],c[1]))))
            if ratio<.9 or rms>a.max_rms or p95>a.inlier_tol or e.max()>a.max_step or slope>a.max_slope:
                rejected['plane']+=1; continue
            score=100*(.5*min(clear[iy,ix]/6.,1)+.3*np.exp(-(rms/a.max_rms)**2)+.2*ratio)
            records.append(dict(east=(ix+lo[0]+.5)*size,north=(iy+lo[1]+.5)*size,up=float(c[2]),slope_deg=slope,rms_m=rms,p95_m=p95,inlier_ratio=ratio,clearance_m=float(clear[iy,ix]),score=float(score),plane_a=float(c[0]),plane_b=float(c[1]),grid_x=ix,grid_y=iy))
    records.sort(key=lambda r:r['score'],reverse=True); chosen=[]
    for r in records:
        r['rank']=0
        if len(chosen)<5 and all(np.hypot(r['east']-s['east'],r['north']-s['north'])>=2*a.radius for s in chosen):
            r['rank']=len(chosen)+1; chosen.append(r)
    return records,chosen,tested,rejected

def colors(score):
    t=np.clip(score/100,0,1)
    low=np.array([85,85,85]); high=np.array([55,205,100])
    return np.rint(low+(high-low)*t[:,None]).astype(np.uint8)

def draw_rings(img,view,chosen,a):
    theta=np.linspace(0,2*np.pi,181)
    for r in chosen:
        for rad,bgr in [(a.radius+a.buffer,(255,220,0)),(a.radius,(50,255,50))]:
            x=rad*np.cos(theta); y=rad*np.sin(theta)
            p=np.column_stack([r['east']+x,r['north']+y,r['up']+r['plane_a']*x+r['plane_b']*y+.03])
            cv2.polylines(img,[view.pixels(p)],True,bgr,2,cv2.LINE_AA)
        px,py=map(int,view.pixels(np.array([r['east'],r['north'],r['up']+.1])))
        cv2.putText(img,f"#{r['rank']} {r['score']:.0f}",(px,py),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return img

def topdown(g,chosen,a,size):
    good=g['good']; image=np.full((*good.shape,3),42,np.uint8)
    observed=g['observed_columns']; image[observed]=[30,30,155]
    image[good]=colors(g['dense'][good])[:,::-1]
    # Unknown/unobserved = dark gray, red = observed unsuitable.
    fac=max(1,min(10,int(1000/max(good.shape))))
    image=cv2.resize(image[::-1].copy(),None,fx=fac,fy=fac,interpolation=cv2.INTER_NEAREST)
    for r in chosen:
        p=(int((r['grid_x']+.5)*fac),int((good.shape[0]-r['grid_y']-.5)*fac))
        for rad,bgr in [(a.radius+a.buffer,(255,220,0)),(a.radius,(50,255,50))]: cv2.circle(image,p,round(rad/size*fac),bgr,2,cv2.LINE_AA)
        cv2.putText(image,str(r['rank']),p,cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
    w=max(660,image.shape[1]); canvas=np.full((image.shape[0]+68,w,3),24,np.uint8); canvas[36:36+image.shape[0],:image.shape[1]]=image
    cv2.putText(canvas,'Top-down ENU | North up | observed ground proxy',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(canvas,'Gray: unsupported | red: low suitability | green: high',(10,canvas.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
    return canvas

def parser():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--map',type=Path,default=DEFAULT); p.add_argument('--out-dir',type=Path)
    p.add_argument('--min-frames',type=int,default=3); p.add_argument('--min-vote',type=float,default=.6)
    p.add_argument('--cloth',type=float,default=.5); p.add_argument('--csf-threshold',type=float,default=.5)
    p.add_argument('--local-radius',type=float,default=1.); p.add_argument('--max-slope',type=float,default=10.)
    p.add_argument('--max-rms',type=float,default=.1); p.add_argument('--max-step',type=float,default=.35)
    p.add_argument('--radius',type=float,default=2.); p.add_argument('--buffer',type=float,default=1.)
    p.add_argument('--pitch',type=float,default=1.); p.add_argument('--inlier-tol',type=float,default=.15)
    return p

def main():
    a=parser().parse_args()
    if min(a.min_frames,a.cloth,a.csf_threshold,a.local_radius,a.max_slope,a.max_rms,a.max_step,a.radius,a.pitch,a.inlier_tol)<=0 or not 0<a.min_vote<=1 or a.buffer<0: raise ValueError('Invalid settings')
    with np.load(a.map,allow_pickle=False) as f:
        assert list(map(str,f['class_names']))==NAMES
        size=float(f['voxel_size_m']); ok=f['frame_count']>=a.min_frames
        keys=f['voxel_keys'][ok]; xyz=f['centroid_enu'][ok]; labels=f['semantic_id'][ok]; confidence=f['class_vote_fraction'][ok]
        traj=f['T_wc'][:,:3,3]; ids=f['frame_ids']
    if not len(keys) or not np.isfinite(xyz).all(): raise ValueError('Empty or invalid supported map')
    print(f'Loaded {len(keys):,} supported voxels | {len(ids)} source frames | voxel={size:.3f} m',flush=True)
    ground=ground_csf(xyz,a); print(f'CSF ground: {ground.sum():,}/{len(keys):,}',flush=True)
    g=score_map(keys,xyz,labels,confidence,ground,size,a)
    records,chosen,tested,rejected=candidate_search(g,size,a)
    out=a.out_dir or a.map.parent/'deliverability_v1'; out.mkdir(parents=True,exist_ok=False)
    rgb=colors(g['voxel_score']); q,owner,_=faces(keys)
    write_mesh(out/'deliverability_voxel_mesh.ply',q*size,rgb[owner]); write_cloud(out/'deliverability_cloud.ply',xyz,rgb)
    view=View(keys,size,traj); preview=view.draw(keys,rgb,title='FUSED MAP | SURFACE SUITABILITY')
    write_png(out/'deliverability_3d.png',draw_rings(preview,view,chosen,a)); write_png(out/'deliverability_topdown.png',topdown(g,chosen,a,size))
    # Export rings as dense point samples for easy CloudCompare overlay.
    rings=[]; ring_colors=[]
    for r in chosen:
        theta=np.linspace(0,2*np.pi,360,endpoint=False)
        for rad,c in [(a.radius,[30,255,30]),(a.radius+a.buffer,[0,220,255])]:
            x=rad*np.cos(theta); y=rad*np.sin(theta)
            rings.append(np.column_stack([r['east']+x,r['north']+y,r['up']+r['plane_a']*x+r['plane_b']*y+.03])); ring_colors.append(np.tile(c,(len(x),1)))
    if rings: write_cloud(out/'candidate_rings.ply',np.concatenate(rings),np.concatenate(ring_colors))
    fields=['rank','east','north','up','slope_deg','rms_m','p95_m','inlier_ratio','clearance_m','score','plane_a','plane_b','grid_x','grid_y']
    for name,rows in [('candidates.csv',records),('ranked_candidates.csv',chosen)]:
        with (out/name).open('w') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'deliverability_grid.npz',voxel_size_m=size,grid_origin_xy=g['lo']*size,ground_z=g['z'],observed_columns=g['observed_columns'],eligible=g['base'],suitable=g['good'],slope_deg=g['slope'],roughness_m=g['rms'],clearance_m=g['clearance'],score=g['dense'],voxel_keys=keys,voxel_score=g['voxel_score'],csf_ground=ground)
    stats=dict(frames=len(ids),supported_voxels=len(keys),csf_ground_voxels=int(ground.sum()),semantic_ground_voxels=int(g['eligible'].sum()),eligible_ground_columns=int(g['base'].sum()),suitable_columns=int(g['good'].sum()),max_clearance_m=float(g['clearance'].max()),max_dense_score=float(g['dense'].max()),proposals=tested,rejections=rejected,accepted=len(records),ranked=len(chosen),settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},limitations='Static observed-surface proxy only; no free-space carving, overhead corridor verification, dynamic obstacle checks or verified metric accuracy. Gray indicates unsupported columns; red mesh = low score, not necessarily occupied obstacles.')
    (out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n'); print(json.dumps(stats,indent=2),flush=True)
    for r in chosen: print(f"Rank {r['rank']}: score={r['score']:.1f} clearance={r['clearance_m']:.2f} slope={r['slope_deg']:.2f} RMS={r['rms_m']:.3f}",flush=True)
    print('Saved to:',out,flush=True)

if __name__=='__main__': main()
