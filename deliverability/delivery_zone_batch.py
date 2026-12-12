#!/usr/bin/env python3
"""CPU-only semantic + CSF + RANSAC delivery-zone ranking for arbitrary fused NPZ batches."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, math, json, time, zlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

cv2.setNumThreads(1)
SAMPLES = [f'{dataset}_{i:02d}' for dataset in ('messi','seeandsay') for i in range(1,4)]
BASE = Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
DATA = Path('/scratch/user/nitaishah/SemanticDrone')
NAMES = ['person','animal','vehicle','structure','hard_surface','soft_ground','rough_ground','tree_shrub','water','sky','obstacle_object']
PALETTE = np.array([[255,0,0],[255,128,0],[0,100,255],[140,80,180],[255,220,0],[166,139,86],[120,90,60],[0,150,0],[0,200,255],[150,200,255],[255,0,180]],np.uint8)
FIELDS = ['sample','id','grid_row','grid_col','image_u','image_v','component','status','reason','x','y','z','nx','ny','nz','camera_axis_angle_deg','fit_support_cells','footprint_cells','inlier_ratio','rms_m','p95_m','max_abs_buffer_residual_m','max_toward_camera_buffer_m','tested_clear_radius_m','clear_disk_area_m2','score','rank','gt_excluded_fraction','gt_known_fraction']
SUMMARY = ['sample','height','width','analysis_h','analysis_w','valid_depth_pct','semantic_eligible_pct','csf_ground_pct','csf_ground_valid_pct','eligible_pct','csf_seconds','components','largest_component_mesh_area_m2','median_model_depth_m','proposal_step_x_cells','proposal_step_y_cells','tested','accepted','rejected','ranked','best_score','best_tested_clear_radius_m','elapsed_seconds','rgb_source','rejections']


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--data-root',type=Path,default=DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--input-dir',type=Path,help='Directory of fused NPZs; default is existing fusion_test12_v1')
    p.add_argument('--samples',nargs='+',help='Any NPZ filename stems, e.g. frame_0001 frame_0002')
    p.add_argument('--all',action='store_true',help='Process every NPZ in input directory')
    p.add_argument('--rgb-dir',type=Path,help='Optional directory of RGB images with matching filename stems')
    p.add_argument('--manifest',type=Path,help='Optional fusion manifest CSV (existing positional schema)')
    p.add_argument('--no-ply',action='store_true',help='Skip annotated PLY outputs for long batches')
    p.add_argument('--no-overview',action='store_true',help='Skip JPG outputs for long batches')
    p.add_argument('--csf-resolution',type=float,default=.5)
    p.add_argument('--csf-threshold',type=float,default=.5)
    p.add_argument('--csf-rigidness',type=int,choices=[1,2,3],default=2)
    p.add_argument('--csf-iterations',type=int,default=500)
    p.add_argument('--csf-slope-smooth',action='store_true')
    p.add_argument('--csf-max-grid-cells',type=int,default=2000000,help='Reject pathological cloud extent rather than allocating huge cloth')
    p.add_argument('--stride',type=int,default=8)
    p.add_argument('--radius',type=float,default=2.0,help='nominal footprint radius in model-estimated metres')
    p.add_argument('--margin',type=float,default=1.0)
    p.add_argument('--max-clear',type=float,default=6.0)
    p.add_argument('--clear-step',type=float,default=1.0)
    p.add_argument('--pitch',type=float,default=1.0,help='nominal proposal spacing before cap')
    p.add_argument('--max-proposals',type=int,default=1800)
    p.add_argument('--ransac-iters',type=int,default=64)
    p.add_argument('--inlier-tol',type=float,default=0.15)
    p.add_argument('--min-inlier',type=float,default=0.90)
    p.add_argument('--max-rms',type=float,default=0.10)
    p.add_argument('--max-p95',type=float,default=0.15)
    p.add_argument('--max-jump',type=float,default=0.35)
    p.add_argument('--min-support',type=int,default=12)
    p.add_argument('--min-model-pixels',type=float,default=8.0)
    p.add_argument('--depth-scale',type=float,default=1.0)
    p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--gt-dir',type=Path,help='OPTIONAL: verified unified uint8 semantic masks named <sample>.png; never raw dataset labels')
    p.add_argument('--self-test',action='store_true')
    return p


def blocks_all(a,s,h,w):
    # Partial edge blocks are excluded, not silently treated as observed free space.
    return a[:h*s,:w*s].reshape(h,s,w,s).all(axis=(1,3))


def make_scene(depth,labels,K,normalized,a,apply_csf=True):
    H,W=depth.shape
    if labels.shape!=(H,W): raise ValueError('depth/label shape mismatch')
    s=a.stride; h,w=H//s,W//s
    if min(h,w)<3: raise ValueError('analysis grid too small')
    K=np.array(K,dtype=float,copy=True)
    if normalized: K=np.diag([W,H,1.0])@K
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    if not np.all(np.isfinite(K)) or min(fx,fy)<=0 or not np.allclose(K,[[fx,0,cx],[0,fy,cy],[0,0,1]]):
        raise ValueError('unsupported or invalid camera matrix')
    off=s//2
    u=np.arange(w)*s+off; v=np.arange(h)*s+off
    U,V=np.meshgrid(u,v)
    # Matches existing fusion exporter: pixel-center convention for normalized K.
    delta=0.5 if normalized else 0.0
    ray=np.stack(((U+delta-cx)/fx,(V+delta-cy)/fy,np.ones_like(U)),axis=-1)
    z=depth[off:h*s:s,off:w*s:s].astype(np.float64)*a.depth_scale
    P=ray*z[...,None]
    valid=np.isfinite(depth)&(depth>0)
    eligible=blocks_all(valid&np.isin(labels,[4,5]),s,h,w)
    valid_blocks=blocks_all(valid,s,h,w)
    small=labels[off:h*s:s,off:w*s:s]
    semantic_eligible=eligible.copy()
    start=time.monotonic()
    csf_input=valid_blocks & np.isfinite(P).all(axis=-1) & (small!=9)
    ground=csf_ground_mask(P,csf_input,a) if apply_csf else csf_input.copy()
    csf_seconds=time.monotonic()-start
    eligible &= ground
    n,components,stats,_=cv2.connectedComponentsWithStats(eligible.astype(np.uint8),connectivity=4)
    return dict(semantic_eligible=semantic_eligible,csf_input=csf_input,ground=ground,csf_seconds=csf_seconds,H=H,W=W,h=h,w=w,s=s,off=off,fx=fx,fy=fy,cx=cx,cy=cy,delta=delta,P=P,ray=ray,z=z,small=small,eligible=eligible,valid_blocks=valid_blocks,components=components,stats=stats,n=n,valid_pct=100*valid.mean())


def csf_ground_mask(P,valid,a):
    # CSF requires positive-up elevation. Camera X right/Y down/Z forward.
    # Nadir assumption only; no measured attitude or physical scale calibration.
    import CSF
    mask=np.zeros(valid.shape,dtype=bool)
    idx=np.flatnonzero(valid)
    if len(idx)<3:return mask
    xyz=np.ascontiguousarray(P[valid]*np.array([1.,-1.,-1.]),dtype=np.float64)
    # Recenter for numerical conditioning; translation does not affect labels.
    xyz-=np.median(xyz,axis=0)
    span=np.ptp(xyz[:,:2],axis=0)
    cells=np.ceil(span/a.csf_resolution)+8
    if not np.isfinite(cells).all() or float(cells[0])*float(cells[1])>a.csf_max_grid_cells:
        raise ValueError('CSF cloth extent too large; inspect depth/scale or choose larger cloth resolution')
    csf=CSF.CSF()
    csf.params.bSloopSmooth=a.csf_slope_smooth
    csf.params.cloth_resolution=a.csf_resolution
    csf.params.class_threshold=a.csf_threshold
    csf.params.rigidness=a.csf_rigidness
    csf.params.interations=a.csf_iterations
    csf.setPointCloud(xyz)
    ground,non_ground=CSF.VecInt(),CSF.VecInt()
    csf.do_filtering(ground,non_ground)
    gi=np.asarray(list(ground),dtype=np.int64)
    ni=np.asarray(list(non_ground),dtype=np.int64)
    both=np.concatenate([gi,ni])
    if len(both)!=len(idx) or np.any(both<0) or np.any(both>=len(idx)) or len(np.unique(both))!=len(idx):
        raise RuntimeError('CSF did not return a complete disjoint classification')
    mask.flat[idx[gi]]=True
    return mask


def mesh_areas(g):
    """Estimated observed surface area of each semantic component, not filled gaps."""
    P=g['P']; m=g['eligible']; c=g['components']
    p,q,r,t=P[:-1,:-1],P[:-1,1:],P[1:,:-1],P[1:,1:]
    keep=m[:-1,:-1]&m[:-1,1:]&m[1:,:-1]&m[1:,1:]
    # Avoid joining major depth jumps in the mesh. Factor 3 is exploratory.
    with np.errstate(invalid='ignore',over='ignore'):
        zmax=np.maximum.reduce([p[...,2],q[...,2],r[...,2],t[...,2]])
        limit=3*g['s']*zmax/min(g['fx'],g['fy'])
        for edge in (q-p,r-p,t-q,t-r,t-p):
            keep &= np.linalg.norm(edge,axis=-1)<=limit
        area=.5*(np.linalg.norm(np.cross(q-p,t-p),axis=-1)+np.linalg.norm(np.cross(t-p,r-p),axis=-1))
    return np.bincount(c[:-1,:-1][keep],weights=area[keep],minlength=g['n'])


def fit_plane(points,a,rng):
    if len(points)<a.min_support:return None
    work=points if len(points)<=512 else points[rng.choice(len(points),512,replace=False)]
    ids=np.array([rng.choice(len(work),3,replace=False) for _ in range(a.ransac_iters)])
    x,y,z=work[ids[:,0]],work[ids[:,1]],work[ids[:,2]]
    n=np.cross(y-x,z-x); lengths=np.linalg.norm(n,axis=1)
    good=lengths>1e-9
    if not good.any():return None
    n=n[good]/lengths[good,None]; d=-np.einsum('ij,ij->i',n,x[good])
    res=np.abs(work@n.T+d); counts=(res<=a.inlier_tol).sum(axis=0)
    j=int(np.argmax(counts)); normal=n[j]; offset=d[j]
    for _ in range(2):
        inliers=points[np.abs(points@normal+offset)<=a.inlier_tol]
        if len(inliers)<a.min_support:return None
        center=inliers.mean(axis=0)
        _,sv,vh=np.linalg.svd(inliers-center,full_matrices=False)
        if len(sv)<3 or sv[1]<1e-8:return None
        normal=vh[-1]; offset=-float(normal@center)
    if normal@center>0:normal=-normal;offset=-offset
    return normal,offset


def basis(n):
    ref=np.array([1.,0.,0.]) if abs(n[0])<.9 else np.array([0.,1.,0.])
    x=np.cross(n,ref); x/=np.linalg.norm(x)
    return x,np.cross(n,x)


def circle_xyz(center,n,r):
    e1,e2=basis(n); t=np.linspace(0,2*np.pi,72,endpoint=False)
    return center+r*(np.cos(t)[:,None]*e1+np.sin(t)[:,None]*e2)


def project(P,g):
    if not np.all(np.isfinite(P)) or np.any(P[:,2]<=0):return None
    u=g['fx']*P[:,0]/P[:,2]+g['cx']-g['delta'];v=g['fy']*P[:,1]/P[:,2]+g['cy']-g['delta']
    return np.column_stack(((u-g['off'])/g['s'],(v-g['off'])/g['s']))


def disk_cells(center,n,r,g):
    poly=project(circle_xyz(center,n,r),g)
    if poly is None:return None
    # Projected circle must remain inside the observed analysis grid, including
    # a conservative extra cell. Dilation covers rasterization/edge cells.
    lo=np.floor(poly.min(axis=0)).astype(int)-2;hi=np.ceil(poly.max(axis=0)).astype(int)+2
    if lo[0]<0 or lo[1]<0 or hi[0]>=g['w'] or hi[1]>=g['h']:return None
    x0,y0=lo;x1,y1=hi
    mask=np.zeros((y1-y0+1,x1-x0+1),np.uint8)
    coords=np.round((poly-lo)*256).astype(np.int32)
    cv2.fillConvexPoly(mask,coords,1,shift=8)
    mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
    rr,cc=np.nonzero(mask)
    return rr+y0,cc+x0,poly


def proposal_grid(g,a):
    z=g['z'][np.isfinite(g['z'])&(g['z']>0)]
    if not len(z):return [],1,1,float('nan')
    med=float(np.median(z)); s=g['s']
    sx=max(1,int(round(g['fx']*a.pitch/(med*s))))
    sy=max(1,int(round(g['fy']*a.pitch/(med*s))))
    def centers():
        return [(r,c) for r in range(sy//2,g['h'],sy) for c in range(sx//2,g['w'],sx)]
    while math.ceil(g['h']/sy)*math.ceil(g['w']/sx)>a.max_proposals:
        sx+=1;sy+=1
    return centers(),sx,sy,med


def check_disk(cen,n,d,r,g,a,rough=False):
    disk=disk_cells(cen,n,r,g)
    if disk is None:return 'outside_observed_image',None,None
    rr,cc,poly=disk
    if len(rr)<a.min_support:return 'insufficient_disk_cells',disk,None
    if not np.all(g['valid_blocks'][rr,cc]):return 'invalid_depth_in_disk',disk,None
    if not np.all(g['semantic_eligible'][rr,cc]):return 'excluded_semantics_in_disk',disk,None
    if not np.all(g['ground'][rr,cc]):return 'csf_nonground_in_disk',disk,None
    P=g['P'][rr,cc]; residual=P@n+d
    if not np.all(np.isfinite(residual)):return 'invalid_geometry',disk,None
    absres=np.abs(residual)
    m=dict(inlier_ratio=float(np.mean(absres<=a.inlier_tol)),rms_m=float(np.sqrt(np.mean(residual**2))),p95_m=float(np.percentile(absres,95)),max_abs=float(absres.max()),max_toward=float(max(0,residual.max())))
    if m['max_abs']>a.max_jump:return 'geometric_discontinuity',disk,m
    if rough and (m['inlier_ratio']<a.min_inlier or m['rms_m']>a.max_rms or m['p95_m']>a.max_p95):return 'rough_or_nonplanar',disk,m
    return None,disk,m


def evaluate(r,c,i,sample,g,a,rng,gt=None):
    rec=dict(sample=sample,id=i,grid_row=r,grid_col=c,image_u=c*g['s']+g['off'],image_v=r*g['s']+g['off'],component=int(g['components'][r,c]),status='rejected',reason='',rank='')
    def reject(reason):rec['reason']=reason;return rec,None
    p=g['P'][r,c]
    if np.all(np.isfinite(p)) and p[2]>0:rec.update(zip(('x','y','z'),map(float,p)))
    if not g['valid_blocks'][r,c]:return reject('invalid_center_depth')
    if not g['semantic_eligible'][r,c]:return reject('excluded_center_semantics')
    if not g['ground'][r,c]:return reject('csf_nonground_center')
    z=p[2];s=g['s'];fit_r=a.radius+a.margin
    # Initial local support in camera XY; fit refined on inliers in 3D.
    dx=max(2,int(math.ceil(1.5*fit_r*g['fx']/(z*s))));dy=max(2,int(math.ceil(1.5*fit_r*g['fy']/(z*s))))
    sl=(slice(max(0,r-dy),min(g['h'],r+dy+1)),slice(max(0,c-dx),min(g['w'],c+dx+1)))
    patch=g['P'][sl];ok=g['eligible'][sl]&(np.linalg.norm(patch[...,:2]-p[:2],axis=-1)<=fit_r)
    points=patch[ok];rec['fit_support_cells']=len(points)
    fit=fit_plane(points,a,rng)
    if fit is None:return reject('insufficient_or_degenerate_plane_support')
    n,d=fit; denom=float(n@g['ray'][r,c])
    if abs(denom)<1e-9:return reject('plane_parallel_to_center_ray')
    t=-d/denom
    if not np.isfinite(t) or t<=0:return reject('plane_behind_camera')
    center=g['ray'][r,c]*t
    rec.update(zip(('nx','ny','nz'),map(float,n)))
    rec.update(zip(('x','y','z'),map(float,center)))
    rec['camera_axis_angle_deg']=math.degrees(math.acos(np.clip(abs(n[2]),0,1)))
    if abs(float(p@n+d))>a.max_jump:return reject('center_off_plane')
    # Resolution is only a proxy: upsampled model output is not independent geometry.
    projected=project(circle_xyz(center,n,a.radius),g)
    if projected is None:return reject('invalid_projected_footprint')
    diameter=float(np.min(np.ptp(projected,axis=0))*s*min(1.,768/max(g['H'],g['W'])))
    if diameter<a.min_model_pixels:return reject('footprint_below_model_resolution_proxy')
    reason,disk,m=check_disk(center,n,d,a.radius,g,a,rough=True)
    if disk is not None:rec['footprint_cells']=len(disk[0])
    if m is not None:rec.update({k:m[k] for k in ('inlier_ratio','rms_m','p95_m')})
    if gt is not None and disk is not None:
        rr,cc,_=disk; known=gt['known'][rr,cc]; bad=gt['bad'][rr,cc]
        rec['gt_known_fraction']=float(known.mean());rec['gt_excluded_fraction']=float(bad[known].mean()) if known.any() else ''
    if reason:return reject(reason)
    minimum=a.radius+a.margin
    reason,_,m=check_disk(center,n,d,minimum,g,a,rough=True)
    if m is not None:rec['max_abs_buffer_residual_m']=m['max_abs'];rec['max_toward_camera_buffer_m']=m['max_toward']
    if reason:return reject('buffer_'+reason)
    clear=minimum
    # Tested radii, not exact nearest obstacle distance; every expanded disk
    # must be observed, semantically eligible and geometrically consistent.
    for rad in list(np.arange(minimum+a.clear_step,a.max_clear,a.clear_step))+([a.max_clear] if a.max_clear>minimum else []):
        why,_,_=check_disk(center,n,d,float(rad),g,a,rough=True)
        if why:break
        clear=float(rad)
    rec['tested_clear_radius_m']=clear;rec['clear_disk_area_m2']=math.pi*clear**2
    clear_score=min(1.,max(0.,(clear-minimum)/max(1e-9,a.max_clear-minimum)))
    smooth=max(0.,1.-rec['rms_m']/a.max_rms)
    score=100*(.5*clear_score+.3*smooth+.2*rec['inlier_ratio'])
    rec.update(status='accepted',reason='passed_model_geometry_checks',score=float(score))
    return rec,(center,n)


def get_rgb(sample,g,manifest,inp,data_root,rgb_dir=None):
    if rgb_dir is not None:
        for ext in ('.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.webp'):
            path=rgb_dir/(sample+ext)
            if path.is_file():
                bgr=cv2.imread(str(path))
                if bgr is None or bgr.shape[:2]!=(g['H'],g['W']):raise ValueError(f'RGB shape/read mismatch: {path}')
                return cv2.cvtColor(cv2.resize(bgr[:g['h']*g['s'],:g['w']*g['s']],(g['w'],g['h']),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB),'source_rgb_dir'
    row=manifest.get(sample,[])
    if len(row)>2:
        path=data_root/row[2]
        if path.is_file():
            bgr=cv2.imread(str(path))
            if bgr is not None and bgr.shape[:2]==(g['H'],g['W']):
                return cv2.cvtColor(cv2.resize(bgr[:g['h']*g['s'],:g['w']*g['s']],(g['w'],g['h']),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB),'source_rgb'
    # See&Say RGB staging was deleted; recover sampled RGB from saved semantic PLY.
    p=inp/f'{sample}_semantic.ply'; props=[];n=0;in_vertex=False
    if not p.is_file():
        vis=np.full((g['h'],g['w'],3),100,np.uint8); known=g['small']<11;vis[known]=PALETTE[g['small'][known]]
        return vis,'semantic_palette_fallback_no_rgb'
    types={'float':'<f4','float32':'<f4','double':'<f8','uchar':'u1','uint8':'u1','char':'i1','int':'<i4','uint':'<u4','ushort':'<u2','short':'<i2'}
    with open(p,'rb') as f:
        if f.readline().strip()!=b'ply':raise ValueError('bad PLY')
        fmt=f.readline().decode().strip()
        if 'binary_little_endian' not in fmt:raise ValueError('expected binary little endian PLY')
        while True:
            line=f.readline()
            if not line:raise ValueError('unterminated PLY header')
            words=line.decode('ascii').strip().split()
            if not words:continue
            if words[0]=='end_header':break
            if words[0]=='element':
                in_vertex=words[1]=='vertex'
                if in_vertex:n=int(words[2])
            elif words[0]=='property' and in_vertex:props.append((words[2],types[words[1]]))
        v=np.fromfile(f,dtype=np.dtype(props),count=n)
    xyz=np.column_stack([v[k] for k in ('x','y','z')]); colors=np.column_stack([v[k] for k in ('orig_red','orig_green','orig_blue')])
    ok=np.isfinite(xyz).all(axis=1)&(xyz[:,2]>0);xyz=xyz[ok];colors=colors[ok]
    u=g['fx']*xyz[:,0]/xyz[:,2]+g['cx']-g['delta'];v=g['fy']*xyz[:,1]/xyz[:,2]+g['cy']-g['delta']
    cc=np.rint(u/8).astype(int);rr=np.rint(v/8).astype(int) # original exporter uses stride 8
    hh=math.ceil(g['H']/8);ww=math.ceil(g['W']/8);ok=(rr>=0)&(rr<hh)&(cc>=0)&(cc<ww)
    rgb=np.zeros((hh,ww,3),np.uint8);rgb[rr[ok],cc[ok]]=colors[ok]
    # Sampled RGB only; no original full-resolution image needed.
    rgb=cv2.resize(rgb,(g['w'],g['h']),interpolation=cv2.INTER_NEAREST)
    return rgb,'original_rgb_from_saved_stride8_ply'


def optional_gt(sample,g,a):
    if a.gt_dir is None:return None
    path=a.gt_dir/f'{sample}.png'; labels=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if labels is None or labels.shape!=(g['H'],g['W']) or not np.isin(labels,list(range(11))+[255]).all():
        raise ValueError(f'Expected verified unified single-channel mask: {path}')
    s,h,w=g['s'],g['h'],g['w'];known=blocks_all(labels!=255,s,h,w)
    good=blocks_all(np.isin(labels,[4,5]),s,h,w)
    return dict(known=known,bad=~good)


def rank_candidates(records,geometry,a):
    accepted=sorted((r for r in records if r['status']=='accepted'),key=lambda r:(-r['score'],r['id']))
    chosen=[]
    for r in accepted:
        center,n=geometry[r['id']]
        if any(np.linalg.norm(center-geometry[q['id']][0])<2*a.radius for q in chosen):continue
        r['rank']=len(chosen)+1;chosen.append(r)
        if len(chosen)>=a.top_k:break
    return accepted,chosen


def visualize(sample,g,rgb,rgb_source,records,geometry,chosen,a,out):
    fig,ax=plt.subplots(2,4,figsize=(23,9),constrained_layout=True)
    for q in ax.flat:q.axis('off')
    ax[0,0].imshow(rgb);ax[0,0].set_title({'source_rgb':'RGB — source image','source_rgb_dir':'RGB — source image','original_rgb_from_saved_stride8_ply':'RGB — sampled from saved PLY','semantic_palette_fallback_no_rgb':'Semantic backdrop — RGB unavailable'}.get(rgb_source,rgb_source))
    sem=np.zeros_like(rgb);k=g['small']<11;sem[k]=PALETTE[g['small'][k]]
    ax[0,1].imshow(sem);ax[0,1].set_title(f'Semantics | eligible cells {100*g["semantic_eligible"].mean():.1f}%')
    ax[0,1].legend(handles=[Patch(color=PALETTE[i]/255,label=NAMES[i]) for i in np.unique(g['small']) if i<11],fontsize=7,loc='lower right')
    overlay=rgb.astype(float)/255*.45;overlay[g['eligible']]+=[0,.25,0];overlay[~g['eligible']]+=[.35,0,0];overlay=np.clip(overlay,0,1)
    ax[0,2].imshow(overlay);ax[0,2].set_title('Combined eligibility — green / excluded — red')
    ground_vis=np.full((g['h'],g['w'],3),[80,80,80],np.uint8)
    ground_vis[g['csf_input']]=[210,55,45];ground_vis[g['ground']]=[35,175,75]
    ax[0,3].imshow(ground_vis);ax[0,3].set_title('CSF — ground / non-ground / unknown')
    ax[1,3].imshow(rgb,alpha=.6)
    for reason,color in [('csf_nonground_center','#f97316'),('csf_nonground_in_disk','#ef4444'),('buffer_csf_nonground_in_disk','#9333ea')]:
        rows=[r for r in records if r['reason']==reason]
        if rows:ax[1,3].scatter([r['grid_col'] for r in rows],[r['grid_row'] for r in rows],s=7,c=color,label=reason,linewidths=0)
    if ax[1,3].get_legend_handles_labels()[0]:ax[1,3].legend(fontsize=6,loc='lower right')
    ax[1,3].set_title('CSF first-failure rejections')
    ax[1,0].imshow(rgb,alpha=.75);ax[1,0].set_title('Tested centers — green passed, red rejected')
    for status,color in [('rejected','#ef4444'),('accepted','#22c55e')]:
        rr=[r for r in records if r['status']==status]
        if rr:ax[1,0].scatter([r['grid_col'] for r in rr],[r['grid_row'] for r in rr],s=4,c=color,alpha=.85,linewidths=0)
    ax[1,2].imshow(rgb);ax[1,2].set_title('Ranked footprints — solid; required buffer — dashed')
    for r in chosen:
        center,n=geometry[r['id']]
        for rad,style,color in [(a.radius,'-','#00ff9d'),(a.radius+a.margin,'--','#00ffff')]:
            poly=project(circle_xyz(center,n,rad),g);poly=np.vstack([poly,poly[0]])
            ax[1,2].plot(poly[:,0],poly[:,1],ls=style,color=color,lw=1.5)
        ax[1,2].text(r['grid_col'],r['grid_row'],f"#{r['rank']} {r['score']:.0f}",color='white',fontsize=9,weight='bold',bbox=dict(facecolor='black',alpha=.65,pad=2,edgecolor='none'))
    if not chosen:ax[1,2].text(.5,.5,'NO CANDIDATES PASSED',transform=ax[1,2].transAxes,ha='center',color='white',bbox=dict(facecolor='black',alpha=.7))
    # Sparse measured roughness; no interpolation across untested regions.
    rough=ax[1,1];rough.imshow(rgb,alpha=.65)
    rows=[r for r in records if 'rms_m' in r]
    if rows:
        sc=rough.scatter([r['grid_col'] for r in rows],[r['grid_row'] for r in rows],c=[r['rms_m'] for r in rows],s=9,cmap='magma',vmin=0,vmax=a.max_rms*2,linewidths=0)
        fig.colorbar(sc,ax=rough,label='RMS residual (model m)',extend='max',shrink=.7)
    else:rough.text(.5,.5,'No evaluated footprint residuals',transform=rough.transAxes,ha='center')
    rough.set_title('Local roughness — evaluated locations only')
    fig.suptitle(f'{sample} | Model-estimated geometry, not verified delivery safety',fontsize=15)
    fig.savefig(out/f'{sample}_overview.jpg',dpi=135);plt.close(fig)


def write_ply(path,g,records,geometry,chosen,a):
    P=g['P'];sem=g['small'];ok=np.isfinite(P).all(axis=-1)&(P[...,2]>0)&(sem!=9)
    xyz=[P[ok]];lab=sem[ok];col=np.full((len(lab),3),100,np.uint8);known=lab<11;col[known]=PALETTE[lab[known]];col=(col*.60).astype(np.uint8)
    colors=[col];kinds=[np.zeros(len(lab),np.uint8)];classes=[lab.astype(np.uint8)]
    for status,color,kind in [('rejected',[255,40,40],1),('accepted',[20,255,60],2)]:
        pts=np.asarray([[r[k] for k in ('x','y','z')] for r in records if r['status']==status and all(k in r for k in ('x','y','z'))],dtype=float).reshape(-1,3)
        xyz.append(pts);colors.append(np.tile(color,(len(pts),1)));kinds.append(np.full(len(pts),kind,np.uint8));classes.append(np.full(len(pts),255,np.uint8))
    for r in chosen:
        center,n=geometry[r['id']]
        for rad,color,kind in [(a.radius,[0,255,100],3),(a.radius+a.margin,[0,220,255],4)]:
            ring=circle_xyz(center,n,rad);xyz.append(ring);colors.append(np.tile(color,(len(ring),1)));kinds.append(np.full(len(ring),kind,np.uint8));classes.append(np.full(len(ring),255,np.uint8))
    xyz=np.concatenate(xyz);colors=np.concatenate(colors);kinds=np.concatenate(kinds)
    arr=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('point_kind','u1'),('class_id','u1'),('csf_ground','u1')])
    for i,k in enumerate(('x','y','z')):arr[k]=xyz[:,i]
    for i,k in enumerate(('red','green','blue')):arr[k]=colors[:,i]
    arr['point_kind']=kinds;arr['class_id']=np.concatenate(classes);arr['csf_ground']=255;arr['csf_ground'][:len(lab)]=np.where(g['csf_input'][ok],g['ground'][ok].astype(np.uint8),255)
    with open(path,'wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\ncomment 0 scene 1 rejected center 2 accepted center 3 footprint 4 buffer\n'+f'element vertex {len(arr)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar point_kind\nproperty uchar class_id\nproperty uchar csf_ground\nend_header\n').encode());arr.tofile(f)


def self_test(a):
    # Synthetic pinhole scene with known fronto-parallel plane at z=10.
    H,W=480,640;K=np.array([[.8,0,.5],[0,1.0666666667,.5],[0,0,1]])
    dep=np.full((H,W),10.,np.float32);lab=np.full((H,W),5,np.uint8)
    # Use default parameters regardless of user sensitivity flags.
    a=args_parser().parse_args([])
    def run(d,l,r=30,c=40):
        g=make_scene(d,l,K,True,a,apply_csf=False);return evaluate(r,c,1,'synthetic',g,a,np.random.default_rng(42))[0]
    flat=run(dep,lab);assert flat['status']=='accepted' and flat['rms_m']<1e-6,flat
    blocked=lab.copy();blocked[240:248,344:352]=7
    b=run(dep,blocked);assert b['status']=='rejected' and 'semantics' in b['reason'],b
    bad=dep.copy();bad[240:248,344:352]=np.nan
    b=run(bad,lab);assert b['status']=='rejected' and 'invalid_depth' in b['reason'],b
    bump=dep.copy();bump[224:256,344:368]=8.
    b=run(bump,lab);assert b['status']=='rejected' and 'geometric' in b['reason'],b
    b=run(dep,lab,1,1);assert b['status']=='rejected' and 'outside' in b['reason'],b
    # Exact tilted plane: n dot X + d = 0. Normal should be recovered;
    # camera-relative inclination is reported, not treated as gravity slope.
    uu,vv=np.meshgrid(np.arange(W),np.arange(H));rx=((uu+.5)/W-.5)/K[0,0]
    tilted=(10/(1+.25*rx)).astype(np.float32)
    b=run(tilted,lab);assert b['status']=='accepted' and abs(b['camera_axis_angle_deg']-math.degrees(math.atan(.25)))<.05,b
    print('GEOMETRY SELF-TEST PASS: flat, semantic obstacle, invalid depth, geometric bump, image boundary, tilted plane',flush=True)
    # Known stepped scene, with a rooftop deliberately labelled soft ground.
    yy,xx=np.mgrid[-10:10.1:.25,-10:10.1:.25];roof=(abs(xx)<2)&(abs(yy)<2)
    P=np.stack([xx,yy,np.where(roof,6.,10.)],axis=-1)
    ground=csf_ground_mask(P,np.ones(xx.shape,bool),a)
    assert ground[~roof].mean()>.8 and ground[roof].mean()<.2, (ground[~roof].mean(),ground[roof].mean())
    g=make_scene(dep,lab,K,True,a)
    assert g['eligible'].mean()>.8 and evaluate(30,40,1,'synthetic',g,a,np.random.default_rng(42))[0]['status']=='accepted'
    print('CSF SELF-TEST PASS: ground vs elevated patch, integrated flat-plane candidate',flush=True)


def write_csv(path,fields,rows):
    new=not path.exists()
    with open(path,'a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        if new:w.writeheader()
        w.writerows(rows)


def main():
    a=args_parser().parse_args()
    try:import CSF
    except ImportError:raise SystemExit('Missing CSF: install cloth-simulation-filter in the existing environment')
    if a.self_test:self_test(a);return
    if min(a.stride,a.radius,a.pitch,a.clear_step,a.max_proposals,a.ransac_iters,a.inlier_tol,a.max_rms,a.max_p95,a.max_jump,a.min_support,a.depth_scale,a.top_k)<=0 or a.margin<0 or a.max_clear<a.radius+a.margin or not 0<a.min_inlier<=1:raise ValueError('invalid configuration')
    if min(a.csf_resolution,a.csf_threshold,a.csf_iterations,a.csf_max_grid_cells)<=0:raise ValueError('invalid CSF configuration')
    if a.all and a.samples:raise ValueError('use either --all or --samples')
    inp=a.input_dir or a.base/'outputs/fusion_test12_v1'
    if not inp.is_dir():raise FileNotFoundError(inp)
    if a.all or (a.input_dir is not None and a.samples is None):a.samples=sorted(p.stem for p in inp.glob('*.npz'))
    elif a.samples is None:a.samples=SAMPLES.copy()
    if not a.samples or len(set(a.samples))!=len(a.samples) or any(Path(i).name!=i or i in ('.','..') for i in a.samples):raise ValueError('empty, duplicate or invalid sample IDs')
    out=a.out or a.base/'outputs'/'delivery_zone_csf'
    if out.resolve()==inp.resolve():raise ValueError('output and input directories must differ')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output directory not empty: {out}; choose --out for a new run')
    out.mkdir(parents=True,exist_ok=True)
    manifest={}; mp=a.manifest or inp/'manifest.csv'
    if mp.is_file():
        with open(mp,newline='') as f:manifest={r[0]:r for r in csv.reader(f) if r}
    a.input_dir=inp;a.out=out
    print(f'Processing {len(a.samples)} samples from {inp}',flush=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};(out/'config.json').write_text(json.dumps(config,indent=2))
    completed=0;errors=[]
    for si,sample in enumerate(a.samples):
        start=time.monotonic();print(f'\n===== {sample} =====',flush=True)
        all_rows=[];summaries=[];regions=[]
        try:
            with np.load(inp/f'{sample}.npz',allow_pickle=False) as f:
                if list(f['class_names'])!=NAMES:raise ValueError('unexpected taxonomy')
                g=make_scene(f['depth_m'],f['semantic_id'],f['intrinsics'],bool(f['is_normalized']),a)
            rgb,source=get_rgb(sample,g,manifest,inp,a.data_root,a.rgb_dir) if not a.no_overview else (None,'not_requested')
            gt=optional_gt(sample,g,a);areas=mesh_areas(g)
            centers,sx,sy,med=proposal_grid(g,a);rng=np.random.default_rng(42+(SAMPLES.index(sample) if sample in SAMPLES else zlib.crc32(sample.encode())))
            records=[];geom={}
            for i,(r,c) in enumerate(centers,1):
                rec,geometry=evaluate(r,c,i,sample,g,a,rng,gt);records.append(rec)
                if geometry is not None:geom[i]=geometry
            accepted,chosen=rank_candidates(records,geom,a)
            if not a.no_overview:visualize(sample,g,rgb,source,records,geom,chosen,a,out)
            if not a.no_ply:write_ply(out/f'{sample}_candidates.ply',g,records,geom,chosen,a)
            rejected=Counter(r['reason'] for r in records if r['status']=='rejected')
            summary=dict(sample=sample,height=g['H'],width=g['W'],analysis_h=g['h'],analysis_w=g['w'],valid_depth_pct=g['valid_pct'],semantic_eligible_pct=100*g['semantic_eligible'].mean(),csf_ground_pct=100*g['ground'].mean(),csf_ground_valid_pct=100*g['ground'].sum()/max(1,g['csf_input'].sum()),csf_seconds=round(g['csf_seconds'],3),eligible_pct=100*g['eligible'].mean(),components=g['n']-1,largest_component_mesh_area_m2=float(areas[1:].max()) if g['n']>1 else 0,median_model_depth_m=med,proposal_step_x_cells=sx,proposal_step_y_cells=sy,tested=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),ranked=len(chosen),best_score=accepted[0]['score'] if accepted else '',best_tested_clear_radius_m=max((r['tested_clear_radius_m'] for r in accepted),default=''),elapsed_seconds=round(time.monotonic()-start,2),rgb_source=source,rejections=json.dumps(rejected,sort_keys=True))
            for j in range(1,g['n']):regions.append(dict(sample=sample,component=j,grid_cells=int(g['stats'][j,cv2.CC_STAT_AREA]),estimated_mesh_area_m2=float(areas[j])))
            all_rows.extend(records);summaries.append(summary);completed+=1
            print(f"Semantic={summary['semantic_eligible_pct']:.2f}% | CSF ground={summary['csf_ground_pct']:.2f}% | Combined eligible={summary['eligible_pct']:.2f}% | components={summary['components']} | median model depth={med:.2f} | grid step={sx}x{sy}",flush=True)
            print(f"Tested={len(records)} | passed={len(accepted)} | ranked={len(chosen)} | {summary['elapsed_seconds']}s",flush=True)
            print('Rejections:',dict(rejected),flush=True)
            for r in chosen:print(f"  #{r['rank']} score={r['score']:.1f} | RMS={r['rms_m']:.3f} model m | tested radius={r['tested_clear_radius_m']:.2f} model m",flush=True)
        except Exception as e:
            import traceback;traceback.print_exc();errors.append({'sample':sample,'error':repr(e)})
        # Save incremental results; one broken sample does not erase others.
        write_csv(out/'candidates.csv',FIELDS,all_rows);write_csv(out/'summary.csv',SUMMARY,summaries)
        write_csv(out/'regions.csv',['sample','component','grid_cells','estimated_mesh_area_m2'],regions)
        (out/'errors.json').write_text(json.dumps(errors,indent=2))
    print(f'\nCompleted {completed}/{len(a.samples)} samples. Output: {out}',flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
