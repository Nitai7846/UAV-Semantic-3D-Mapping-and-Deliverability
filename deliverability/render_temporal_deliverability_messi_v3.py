#!/usr/bin/env python3
"""MESSI V3 chronological replay using the existing frozen scorer and dynamic logic."""
import argparse,csv,json,time
from pathlib import Path
import cv2
import numpy as np
import fuse_temporal_voxels as fusion
import score_fused_deliverability_v3 as scoring
from render_temporal_deliverability_v3 import observations, Dynamic, conflict_pct, text
from render_combined_semantic_lz import simple_status, status_bgr, ring_points
from messi_v3_io import load_inputs,read_bgr,letterbox_rings


def candidate_row(r,status):
    return dict(r,status=status,csf_conflict_pct=r['conflict_pct'])


def rings(img,view,records,a):
    for r,raw,fresh in records:
        row=candidate_row(r,raw)
        status=simple_status(row)
        color=status_bgr(status)
        for rad in (a.radius,a.radius+a.buffer):
            p=ring_points(row,rad,n=181); p[:,2]+=.04
            cv2.polylines(img,[view.pixels(p)],True,color,2,cv2.LINE_AA)
        px,py=map(int,view.pixels(np.array([r['east'],r['north'],r['up']+.1])))
        text(img,f"#{r['rank']} {status}",(max(5,min(view.w-210,px)),max(48,min(view.h-35,py))),.48,color)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=fusion.BASE); p.add_argument('--data',type=Path,default=fusion.DATA)
    p.add_argument('--video',required=True); p.add_argument('--out-dir',type=Path)
    p.add_argument('--render-every',type=int,default=1); p.add_argument('--fps',type=float,default=5)
    p.add_argument('--stride',type=int,default=16); p.add_argument('--dynamic-stride',type=int,default=8)
    p.add_argument('--radius',type=float,default=1.5); p.add_argument('--buffer',type=float,default=.5)
    p.add_argument('--dynamic-margin',type=float,default=.5); p.add_argument('--clear-frames',type=int,default=3)
    p.add_argument('--fresh-seconds',type=float,default=2.); p.add_argument('--fresh-fraction',type=float,default=.9)
    p.add_argument('--limit',type=int,default=0,help='Debug only: process first N frames; default all')
    a=p.parse_args()
    if min(a.render_every,a.stride,a.dynamic_stride,a.clear_frames)<1 or min(a.fps,a.radius,a.fresh_seconds)<=0 or min(a.buffer,a.dynamic_margin,a.limit)<0 or not 0<a.fresh_fraction<=1: p.error('invalid settings')
    cv2.setNumThreads(2)
    root,run,folder,size,refkeys,ids,times,T,scales,rows=load_inputs(a.base,a.video)
    n=min(a.limit,len(ids)) if a.limit else len(ids)
    out=a.out_dir or root/'voxel_fusion_v1_050m/temporal_deliverability_v3'
    out.mkdir(parents=True,exist_ok=False)
    cfg=scoring.parser().parse_args([]); cfg.radius=a.radius; cfg.buffer=a.buffer; cfg.pitch=size
    m=fusion.Map(size,1000000); dyn=Dynamic(size,a.clear_frames,a.dynamic_margin)
    # Final map used ONLY for framing the fixed visualization, never for scores or candidates.
    view=fusion.View(refkeys,size,T[:,:3,3]); start=time.monotonic()
    writer=cv2.VideoWriter(str(out/'temporal_deliverability.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(1680,720))
    if not writer.isOpened(): raise RuntimeError('Video writer failed')
    render_count=0; blocked_renders=0; person_frames=0; unresolved_frames=0; last=None
    try:
        with (out/'dynamic_frames.csv').open('w') as df,(out/'temporal_metrics.csv').open('w') as mf,(out/'temporal_candidates.csv').open('w') as cf:
            dw=csv.writer(df); mw=csv.writer(mf); cw=csv.writer(cf)
            dw.writerow(['frame','time_s','person_pixels','dynamic_pixels','dynamic_points','unlocalized_components','current_dynamic_columns','latched_hazard_columns'])
            mw.writerow(['frame','time_s','supported_voxels','accepted_static','ranked_static','blocked','unconfirmed','no_detection','max_clearance_m'])
            cw.writerow(['frame','time_s','rank','east','north','up','static_score','clearance_m','status','fresh_ground_fraction','csf_conflict_pct','geometry_status','plane_a','plane_b'])
            for j in range(n):
                frame=int(ids[j]); t=float(times[j])
                bgr=read_bgr(rows[frame])
                xyz,lab,rgb,points,boxes,unresolved,person_pixels,dynamic_pixels,K,norm=observations(run/'fused'/f"{rows[frame]['sample_id']}.npz" ,bgr,T[j],scales[j],a.stride,a.dynamic_stride)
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
                    canvas[100:505,:720]=letterbox_rings(overlay,[candidate_row(r,raw) for r,raw,_ in statuses],T[j],K,norm,bgr.shape[:2],cfg.radius,cfg.buffer)
                    panel=view.draw(display_keys,display_colors,T[j,:3,3],T[:j+1,:3,3],title='PERSISTENT MAP | SURFACE SUITABILITY')
                    rings(panel,view,statuses,cfg); canvas[:,720:]=panel
                    counts={s:sum(status==s for _,status,_ in statuses) for s in ('BLOCKED','UNCONFIRMED','NO DETECTION')}
                    blocked_renders+=int(counts['BLOCKED']>0)
                    text(canvas,f'{a.video} | frame {frame} ({j+1}/{n})',(20,35),.65)
                    text(canvas,f'Source t={t:.1f}s | scale={scales[j]:.3f} | relative up={T[j,2,3]:.2f}m',(20,65))
                    text(canvas,f'Supported voxels: {len(keys):,} | Static candidates: {len(chosen)}',(20,535))
                    displayed=[simple_status(candidate_row(r,raw)) for r,raw,_ in statuses]
                    text(canvas,f"Suitable: {displayed.count('SUITABLE')} | Uncertain: {displayed.count('UNCERTAIN')} | Blocked: {displayed.count('BLOCKED')}",(20,565))
                    text(canvas,f'Dynamic observations: {len(cur)} columns | Latched hazard: {len(dyn.hazards)}',(20,595),.48,(255,90,255))
                    text(canvas,f'Unlocalized components: {unresolved} | Footprint {a.radius:g}m + buffer {a.buffer:g}m',(20,625),.48)
                    text(canvas,'Muted suitability | amber: ground conflict | magenta: hazard',(20,655),.48)
                    text(canvas,'Green: suitable | yellow: uncertain | red: blocked',(20,685),.46)
                    writer.write(canvas); render_count+=1; last=canvas
                    mw.writerow([frame,t,len(keys),len(records),len(chosen),counts['BLOCKED'],counts['UNCONFIRMED'],counts['NO DETECTION'],clearance])
                    for r,status,fresh in statuses:
                        cw.writerow([frame,t,r['rank'],r['east'],r['north'],r['up'],r['score'],r['clearance_m'],status,fresh,r['conflict_pct'],'CSF_CONFLICT' if r['conflict_pct']>0 else 'NO_CSF_CONFLICT',r['plane_a'],r['plane_b']])
                    mf.flush(); cf.flush()
                if (j+1)%25==0 or j==n-1:
                    df.flush(); print(f'Replay {j+1}/{n} | voxels={len(m.cells):,} | dynamic={len(cur)} | hazards={len(dyn.hazards)} | renders={render_count} | elapsed={time.monotonic()-start:.1f}s',flush=True)
    finally: writer.release()
    if last is not None: fusion.write_png(out/'final_video_frame.png',last)
    if not (out/'temporal_deliverability.mp4').stat().st_size>1024: raise IOError('Empty video')
    summary=dict(frames=n,rendered_frames=render_count,person_mask_frames=person_frames,unlocalized_component_frames=unresolved_frames,rendered_frames_with_blocked_candidate=blocked_renders,voxel_size_m=size,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},limitations='Offline globally fitted scales and poses; surface accumulation and candidate scoring use past/current observations only. Dynamic mask/depth and projected-column heuristic, not tracking or confirmed free space; unknown overhead, unverified metric scale. Candidate ranks are static; status overlays veto or flag uncertainty, never certify safety.')
    summary['scorer']='score_fused_deliverability_v3.py'
    summary['limitations']+=' V3 retains CSF-only conflicts as geometry uncertainty; RGB rings are not occlusion-tested.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)
    print('Saved to:',out,flush=True)

if __name__=='__main__': main()
