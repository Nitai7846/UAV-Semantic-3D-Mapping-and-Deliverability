#!/usr/bin/env python3
"""Estimate one depth multiplier per vid_11 frame, with fixed telemetry poses."""
import argparse
import csv
import os
import tarfile
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr
from scipy.optimize import lsq_linear

BASE = Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
DATA = Path('/scratch/user/nitaishah/SemanticDrone')
RUN = BASE / 'outputs/seeandsay_full_test'
OUT = BASE / 'outputs/temporal_mapping/vid_11'
STATIC = [3, 4, 5, 6]
FIT_OFFSETS = (1, 5, 25, 50)
DIAGNOSTIC_FRAMES = [(2937,3536),(5934,6533),(8032,8631),
                     (10430,11029),(11029,11916)]


def load_poses():
    with np.load(OUT / 'camera_poses_initial.npz', allow_pickle=False) as f:
        ids = f['frame_ids'].astype(int)
        times = f['timestamps'].copy()
        T = f['T_wc_world_yaw'].copy()
    assert len(ids) == 750 and len(set(ids)) == len(ids)
    assert np.all(np.diff(ids) > 0) and T.shape == (len(ids),4,4)
    return ids, times, T


def extract_features(ids):
    with (RUN / 'manifest.csv').open() as f:
        rows = {int(r['source_frame']): r for r in csv.DictReader(f)
                if r['video'] == 'vid_11'}
    wanted = {rows[int(f)]['image'].lstrip('./'): i for i,f in enumerate(ids)}
    assert len(wanted) == len(ids)
    archive = DATA / rows[int(ids[0])]['archive']
    sift = cv2.SIFT_create(nfeatures=1800)
    features = {}
    with tarfile.open(archive, 'r:*') as tf:
        for member in tf:
            key = '/'.join(member.name.lstrip('./').split('/')[-2:])
            if not member.isfile() or key not in wanted:
                continue
            i = wanted[key]
            frame = int(ids[i])
            raw = tf.extractfile(member).read()
            gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            with np.load(RUN / 'fused' / f'vid_11_f{frame:06d}.npz', allow_pickle=False) as f:
                z, sem, K = f['depth_m'], f['semantic_id'], f['intrinsics']
                normalized = bool(f['is_normalized'])
            assert gray is not None and gray.shape == z.shape == sem.shape, frame
            h,w = z.shape
            mask = (np.isfinite(z) & (z > 0) & np.isin(sem, STATIC)).astype(np.uint8)*255
            kp, desc = sift.detectAndCompute(gray, mask)
            if desc is None or len(kp) == 0:
                features[i] = (np.empty((0,2),np.float32),None,np.empty((0,3)),np.empty(0))
            else:
                uv = np.array([k.pt for k in kp], dtype=np.float32)
                u,v = uv.T
                col = np.clip(np.rint(u).astype(int),0,w-1)
                row = np.clip(np.rint(v).astype(int),0,h-1)
                d = z[row,col]
                labels = sem[row,col]
                if normalized:
                    u,v = (u+.5)/w,(v+.5)/h
                xyz = np.column_stack(((u-K[0,2])*d/K[0,0],
                                       (v-K[1,2])*d/K[1,1],d))
                valid = np.isfinite(xyz).all(axis=1) & (d>0) & np.isin(labels,STATIC)
                features[i] = (uv[valid],desc[valid],xyz[valid],labels[valid])
            if len(features)%50 == 0 or len(features)==len(ids):
                print(f'Features: {len(features)}/{len(ids)}',flush=True)
            if len(features)==len(ids): break
    if len(features)!=len(ids):
        raise RuntimeError(f'Missing {len(ids)-len(features)} RGB frames')
    return features


def make_pairs(ids):
    n=len(ids); idx={int(f):i for i,f in enumerate(ids)}
    diagnostic={(idx[a],idx[b]) for a,b in DIAGNOSTIC_FRAMES}
    reserved={(i,i+d) for d in (13,37) for i in range(0,n-d,15)} - diagnostic
    fit={(i,i+d) for d in FIT_OFFSETS for i in range(n-d)} - diagnostic - reserved
    return [(i,j,0) for i,j in sorted(fit)] + [(i,j,1) for i,j in sorted(reserved)] + [(i,j,2) for i,j in sorted(diagnostic)]


def collect_constraints(ids,T):
    features=extract_features(ids)
    pairs=make_pairs(ids)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    rng=np.random.default_rng(42)
    edges=[]; q1s=[]; q2s=[]; offsets=[0]
    for count,(i,j,group) in enumerate(pairs,1):
        u1,d1,p1,l1=features[i]; u2,d2,p2,l2=features[j]
        if d1 is not None and d2 is not None and min(len(d1),len(d2))>=8:
            # Mutual Lowe-ratio matches, then the same F-matrix RANSAC as the diagnostic.
            def ratio_matches(a,b):
                return {p[0].queryIdx:p[0].trainIdx for p in matcher.knnMatch(a,b,k=2)
                        if len(p)==2 and p[0].distance<0.75*p[1].distance}
            forward=ratio_matches(d1,d2); reverse=ratio_matches(d2,d1)
            matched=[(a,b) for a,b in forward.items() if reverse.get(b)==a and l1[a]==l2[b]]
            if len(matched)>=25:
                a,b=np.asarray(matched,dtype=int).T
                _, mask=cv2.findFundamentalMat(u1[a],u2[b],cv2.FM_RANSAC,2.0,0.99)
                if mask is not None and mask.size==len(a):
                    keep=mask.ravel().astype(bool); a,b=a[keep],b[keep]
                    if len(a)>=25:
                        cap=160 if group==0 else 300
                        if len(a)>cap:
                            k=rng.choice(len(a),cap,replace=False); a,b=a[k],b[k]
                        q1=p1[a] @ T[i,:3,:3].T
                        q2=p2[b] @ T[j,:3,:3].T
                        edges.append((i,j,group)); q1s.append(q1); q2s.append(q2)
                        offsets.append(offsets[-1]+len(q1))
        if count%100==0 or count==len(pairs):
            print(f'Matching: {count}/{len(pairs)} | accepted edges: {len(edges)}',flush=True)
    if not edges: raise RuntimeError('No usable matching edges')
    np.savez_compressed(OUT/'scale_constraints.npz',frame_ids=ids,poses=T,
        edges=np.array(edges,dtype=int),offsets=np.array(offsets),
        q1=np.concatenate(q1s),q2=np.concatenate(q2s))


def solve(ids,T,edges,offsets,q1,q2):
    n=len(ids); fit=np.flatnonzero(edges[:,2]==0)
    ii,jj=edges[fit,:2].T
    graph=sparse.coo_matrix((np.ones(len(fit)*2),(np.r_[ii,jj],np.r_[jj,ii])),shape=(n,n)).tocsr()
    components,labels=connected_components(graph,directed=False)
    degree=np.bincount(np.r_[ii,jj],minlength=n)
    baselines=np.linalg.norm(T[jj,:3,3]-T[ii,:3,3],axis=1)
    metric=baselines>=0.5
    metric_degree=np.bincount(np.r_[ii[metric],jj[metric]],minlength=n)
    print(f'Fit edges: {len(fit)} | components: {components} | metric-baseline edges: {metric.sum()}',flush=True)
    if components!=1 or not metric.any():
        raise RuntimeError('Fit graph disconnected or lacks metric baseline. Do not fuse; inspect matching coverage.')
    # Compact each weighted pair to two rows via QR; equivalent least-squares objective.
    # Huber IRLS, weak smoothness/prior in model-to-telemetry metre residual units.
    scales=np.ones(n)
    for iteration in range(12):
        rr=[]; cc=[]; vv=[]; rhs=[]; row=0
        for e in fit:
            i,j,_=edges[e]; a,b=offsets[e:e+2]
            x,y=q1[a:b],q2[a:b]
            d=T[j,:3,3]-T[i,:3,3]
            residual=np.linalg.norm(scales[i]*x-scales[j]*y-d,axis=1)
            weight=np.minimum(1.0,0.15/np.maximum(residual,1e-12))
            confidence=min(1.0,len(x)/80.0)
            if np.linalg.norm(d)<0.15: confidence*=0.5
            sw=np.sqrt(weight*confidence/len(x))[:,None]
            A=(np.stack((x,-y),axis=-1)*sw[:,:,None]).reshape(-1,2)
            B=(np.broadcast_to(d,x.shape)*sw).reshape(-1)
            Q,R=np.linalg.qr(A,mode='reduced'); target=Q.T@B
            rr.extend([row,row,row+1,row+1]); cc.extend([i,j,i,j]); vv.extend(R.ravel()); rhs.extend(target); row+=2
        # Weak regularization, not an assertion of physical scale.
        for i in range(n-1):
            rr.extend([row,row]); cc.extend([i,i+1]); vv.extend([0.10,-0.10]); rhs.append(0.0); row+=1
        for i in range(n):
            rr.append(row); cc.append(i); vv.append(0.05); rhs.append(0.05); row+=1
        A=sparse.coo_matrix((vv,(rr,cc)),shape=(row,n)).tocsr(); b=np.asarray(rhs)
        result=lsmr(A,b,atol=1e-9,btol=1e-9,maxiter=5000)
        new=result[0]
        if result[1] not in (0,1,2,4,5):
            raise RuntimeError(f'LSMR did not converge (status {result[1]})')
        if np.any(new<0.2) or np.any(new>3.0):
            bounded=lsq_linear(A,b,bounds=(0.2,3.0),tol=1e-8,lsmr_tol=1e-9,max_iter=100)
            if not bounded.success: raise RuntimeError(f'Bounded solver: {bounded.message}')
            new=bounded.x
        change=np.max(np.abs(new-scales)); scales=new
        print(f'IRLS {iteration+1:02d}: min={scales.min():.4f} max={scales.max():.4f} max_change={change:.5f}',flush=True)
        if change<1e-4: break
    if change>=1e-4: print('WARNING: IRLS reached iteration limit; check stability before fusion.',flush=True)
    hits=(scales<=0.201)|(scales>=2.999)
    print(f'Frames near scale bounds: {hits.sum()} | no direct >=0.5m edge: {(metric_degree==0).sum()}',flush=True)
    return scales,degree,metric_degree


def evaluate(ids,T,scales,edges,offsets,q1,q2):
    records=[]
    names=['fit','reserved','previous_diagnostic']
    for e,(i,j,group) in enumerate(edges):
        a,b=offsets[e:e+2]; x,y=q1[a:b],q2[a:b]
        d=T[j,:3,3]-T[i,:3,3]
        raw=np.linalg.norm(x-y-d,axis=1)
        corrected=np.linalg.norm(scales[i]*x-scales[j]*y-d,axis=1)
        records.append(dict(group=names[group],frame_a=int(ids[i]),frame_b=int(ids[j]),matches=len(x),
            baseline_m=float(np.linalg.norm(d)),before_median_m=float(np.median(raw)),
            after_median_m=float(np.median(corrected)),before_p90_m=float(np.percentile(raw,90)),
            after_p90_m=float(np.percentile(corrected,90))))
    with (OUT/'scale_alignment_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    for name in names:
        rs=[r for r in records if r['group']==name]
        if not rs:
            print(f'{name}: NO VALID EDGES',flush=True); continue
        before=np.array([r['before_median_m'] for r in rs]); after=np.array([r['after_median_m'] for r in rs])
        print(f'{name}: pairs={len(rs)} | median pair error {np.median(before):.3f} -> {np.median(after):.3f} m | '
              f'P90 of pair medians {np.percentile(before,90):.3f} -> {np.percentile(after,90):.3f} m | '
              f'improved={np.mean(after<before)*100:.1f}%',flush=True)
    for r in records:
        if r['group']=='previous_diagnostic':
            print(f"  {r['frame_a']} -> {r['frame_b']}: {r['before_median_m']:.3f} -> {r['after_median_m']:.3f} m",flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--reuse-constraints',action='store_true'); args=parser.parse_args()
    cv2.setNumThreads(int(os.environ.get('SLURM_CPUS_PER_TASK','4'))); cv2.setRNGSeed(42)
    ids,times,T=load_poses()
    if not args.reuse_constraints: collect_constraints(ids,T)
    with np.load(OUT/'scale_constraints.npz',allow_pickle=False) as f:
        assert np.array_equal(f['frame_ids'],ids) and np.allclose(f['poses'],T), 'Cached constraints do not match current poses'
        edges,offsets,q1,q2=(f[k] for k in ('edges','offsets','q1','q2'))
    scales,degree,metric_degree=solve(ids,T,edges,offsets,q1,q2)
    evaluate(ids,T,scales,edges,offsets,q1,q2)
    np.savez_compressed(OUT/'camera_poses_scaled.npz',frame_ids=ids,timestamps=times,T_wc=T,depth_scale=scales)
    with (OUT/'depth_scales.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['source_frame','time_s','depth_scale','fit_degree','metric_baseline_degree'])
        writer.writerows(zip(ids,times,scales,degree,metric_degree))
    print(f'Saved {len(scales)} scales to {OUT}. Original predictions and poses unchanged.',flush=True)

if __name__=='__main__': main()
