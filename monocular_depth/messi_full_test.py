#!/usr/bin/env python3
"""Fresh frozen MESSI test run; reuses existing inference and geometry code.
Run stages: plan, eomt, moge, cpu. No prior experiment predictions are used.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import fusion_batch as batch
import fusion_test12 as old

BASE = batch.BASE
RUN = BASE / 'outputs/messi_full_test'


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=['plan', 'eomt', 'moge', 'cpu'])
    p.add_argument('--run-dir', type=Path, default=RUN)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    a.run_dir = a.run_dir.resolve()
    return a


def workdir(run):
    return run / 'chunks/0000'


def plan(a):
    # Disable the only cross-experiment lookup in existing batch selection.
    batch.old_fusion_lookup = lambda base: {}
    a.base, a.data_root = BASE, batch.DATA
    a.datasets, a.split, a.videos, a.image_dir = ['messi'], 'test', None, None
    a.chunk_size, a.max_off_nadir, a.assume_nadir = 350, 5., False
    a.chunk = 0
    batch.plan(a)
    c = read_plan(a.run_dir)
    batch.prepare(a, c, c['records'], workdir(a.run_dir))
    batch.atomic_json(a.run_dir/'config.json', {
        'dataset':'messi', 'split':'test', 'images':350, 'previous_experiment_reuse':False,
        'eomt_checkpoint':str(old.SEMANTIC_ROOT/'outputs/eomt_dinov3_v1/best.pt'), 'eomt_epoch':15,
        'moge_checkpoint':str(old.MOGE_CKPT), 'lora_rank':96, 'resize':768,
        'resolution_level':6, 'fp16':True, 'force_projection':True, 'apply_mask':True,
        'orientation':'nadir_assumption_unverified', 'geometry':'existing delivery_zone_batch defaults',
        'visualization':'four panels; native aspect ratio', 'ply':False})


def read_plan(run):
    c = json.loads((run/'plan.json').read_text())
    rows = c['records']
    if c['split'] != 'test' or len(rows) != 350 or any(r['dataset'] != 'messi' or r['reuse'] for r in rows):
        raise ValueError('Expected exactly 350 MESSI frozen-test records, with no reuse')
    if len({r['image'] for r in rows}) != 350:
        raise ValueError('Duplicate image paths')
    return c


def save_array(path, array):
    tmp = path.with_name(path.stem+'.tmp.npy')
    np.save(tmp, array, allow_pickle=False)
    tmp.replace(path)


def stage_status(folder, ident, **info):
    batch.atomic_json(folder/(ident+'.status.json'), info)


def pending(run, rows, folder, stage):
    result = []
    for r in rows:
        ident = r['id']
        if (run/'fused'/f'{ident}.npz').is_file():
            continue  # resume only this new experiment
        suffix = '.npy' if stage == 'eomt' else '_depth.npy'
        status = folder/(ident+'.status.json')
        if status.is_file() and (folder/(ident+suffix)).is_file():
            if json.loads(status.read_text()).get('status') == 'ok' and (stage == 'eomt' or (folder/(ident+'_meta.json')).is_file()):
                continue
        result.append(r)
    return result


def eomt(a, rows):
    # Same preprocessing, autocast, decoder and striped bilinear upsampling
    # as fusion_test12.eomt; only per-image error handling and atomic saves added.
    import torch
    import torch.nn.functional as F
    from PIL import Image
    wdir = workdir(a.run_dir)
    folder = wdir/'eomt'; folder.mkdir(exist_ok=True)
    todo = pending(a.run_dir, rows, folder, 'eomt')
    if not todo: return
    sys.path.insert(0, str(old.SEMANTIC_ROOT))
    from inference.predict_uavstereo_eomt import preprocess, load_model
    from training.mask2former_ops import mask2former_semantic_scores
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device = torch.device('cuda')
    t = time.perf_counter()
    model, epoch = load_model(device)
    if int(epoch) != 15: raise RuntimeError(f'Expected epoch 15, got {epoch}')
    print(f'EoMT model load: {time.perf_counter()-t:.3f}s', flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for r in todo:
        ident = r['id']; t = time.perf_counter()
        try:
            with torch.inference_mode():
                with Image.open(wdir/'rgb'/r['staged']) as im:
                    rgb = im.convert('RGB')
                w,h = rgb.size
                x,(x0,y0,nw,nh) = preprocess(rgb)
                x = x.to(device)
                with torch.autocast(device_type='cuda', dtype=dtype):
                    output = model(pixel_values=x)
                scores = mask2former_semantic_scores(output,size=(640,640))
                scores = scores[:,:,y0:y0+nh,x0:x0+nw].float()
                if scores.shape[1] != 11: raise RuntimeError('Unexpected class count')
                labels = np.empty((h,w),np.uint8)
                xx = (torch.arange(w,device=device,dtype=torch.float32)+.5)/w*2-1
                for row0 in range(0,h,128):
                    row1 = min(row0+128,h)
                    yy = (torch.arange(row0,row1,device=device,dtype=torch.float32)+.5)/h*2-1
                    grid = torch.empty((1,row1-row0,w,2),device=device,dtype=torch.float32)
                    grid[0,:,:,0] = xx.unsqueeze(0); grid[0,:,:,1] = yy.unsqueeze(1)
                    chunk = F.grid_sample(scores,grid,mode='bilinear',padding_mode='border',align_corners=False)
                    labels[row0:row1,:] = chunk.argmax(1)[0].byte().cpu().numpy()
                save_array(folder/(ident+'.npy'),labels)
                del x, scores, output, labels, rgb, grid, chunk
            stage_status(folder,ident,status='ok',elapsed_seconds=time.perf_counter()-t)
            print('[EOMT]',ident,flush=True)
        except Exception as exc:
            stage_status(folder,ident,status='error',error=repr(exc),elapsed_seconds=time.perf_counter()-t)
            traceback.print_exc()
            if isinstance(exc, torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()


def moge(a, rows):
    import cv2
    import torch
    cv2.setNumThreads(1)
    wdir = workdir(a.run_dir)
    folder = wdir/'moge'; folder.mkdir(exist_ok=True)
    todo = pending(a.run_dir,rows,folder,'moge')
    if not todo: return
    sys.path.insert(0,str(old.MOGE_REPO))
    from demo_infer import load_lora_model, infer_single, intrinsics_to_fov
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    t = time.perf_counter()
    model = load_lora_model(None,str(old.MOGE_CKPT),lora_rank=96,device='cuda',fp16=True)
    print(f'MoGe model load: {time.perf_counter()-t:.3f}s',flush=True)
    for r in todo:
        ident = r['id']; t = time.perf_counter()
        try:
            img = cv2.imread(str(wdir/'rgb'/r['staged']))
            if img is None: raise ValueError('Cannot read RGB')
            h,w = img.shape[:2]
            depth,intr,elapsed = infer_single(model,img,device='cuda',fp16=True,resize=768,
                resolution_level=6,force_projection=True,apply_mask=True,intrinsics_mode='none')
            meta = intrinsics_to_fov(intr,w,h)  # same rounding as original demo
            if depth.shape != (h,w) or any(meta.get(k) is None or not np.isfinite(meta[k]) for k in ('fx','fy','cx','cy')) or min(meta['fx'],meta['fy'])<=0:
                raise ValueError('Invalid depth shape or intrinsics')
            save_array(folder/(ident+'_depth.npy'),depth.astype(np.float32,copy=False))
            batch.atomic_json(folder/(ident+'_meta.json'),{'intrinsics':meta,'inference_time_s':elapsed})
            stage_status(folder,ident,status='ok',elapsed_seconds=time.perf_counter()-t,inference_seconds=elapsed)
            del img,depth,intr
            print('[MOGE]',ident,flush=True)
        except Exception as exc:
            stage_status(folder,ident,status='error',error=repr(exc),elapsed_seconds=time.perf_counter()-t)
            traceback.print_exc()
            if isinstance(exc, torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()


def draw_four(bgr,depth,labels,r,summary,g,chosen,geom,geo,opts):
    import cv2
    from manual_pipeline import landing_image, depth_visual
    h,w = bgr.shape[:2]; W=960; H=max(1,round(h*W/w))
    rgb = cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA)
    # Visualization only: nearest-neighbor keeps invalid values from blending into valid depths.
    z = cv2.resize(depth,(W,H),interpolation=cv2.INTER_NEAREST)
    dvis,lo,hi = depth_visual(z)
    sem = cv2.resize(labels,(W,H),interpolation=cv2.INTER_NEAREST)
    sem = cv2.cvtColor(old.COLORS[sem],cv2.COLOR_RGB2BGR)
    landing = landing_image(bgr,g,chosen,geom,opts,geo,summary['status'])[:-60]
    landing = cv2.resize(landing,(W,H),interpolation=cv2.INTER_AREA)
    def panel(img,label):
        out = cv2.copyMakeBorder(img,34,0,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
        cv2.putText(out,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.68,(245,245,245),1,cv2.LINE_AA)
        return out
    depth_title = 'MoGe2 depth | no valid samples' if lo is None else f'MoGe2 depth | p02-p98: {lo:.1f}-{hi:.1f} model m'
    canvas = np.vstack([np.hstack([panel(rgb,'Original RGB'),panel(dvis,depth_title)]),
                        np.hstack([panel(sem,'EoMT semantic segmentation'),panel(landing,'Ranked delivery zones')])])
    canvas = cv2.copyMakeBorder(canvas,0,66,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    base = canvas.shape[0]-66
    cv2.putText(canvas,f"{r['group']} / {Path(r['image']).name} | {summary['status']} | ranked: {len(chosen)}",(10,base+22),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(canvas,'Green: footprint | Cyan: buffer | Nadir assumed; model scale; not verified safety',(10,base+49),cv2.FONT_HERSHEY_SIMPLEX,.62,(240,240,240),1,cv2.LINE_AA)
    # Compact semantic palette along footer right, six items first line / five second.
    for i,name in enumerate(old.CLASSES):
        x=1030+(i%6)*145; y=base+10+(i//6)*27
        color=tuple(int(v) for v in old.COLORS[i][::-1])
        cv2.rectangle(canvas,(x,y),(x+13,y+13),color,-1)
        cv2.putText(canvas,name,(x+18,y+12),cv2.FONT_HERSHEY_SIMPLEX,.41,(240,240,240),1,cv2.LINE_AA)
    return canvas


def cpu_one(task):
    import cv2
    cv2.setNumThreads(1)
    run,c,r = task; ident=r['id']; start=time.perf_counter()
    a=argparse.Namespace(run_dir=run,chunk=0)
    work=workdir(run); frame=run/'frames'/f'{ident}.json'; jpg=frame.with_suffix('.jpg')
    fused=run/'fused'/f'{ident}.npz'
    # A separate scratch directory prevents the existing delivery cleanup from deleting other frames.
    local=run/'_cpu_work'/ident
    times={}
    try:
        if frame.is_file() and jpg.is_file() and fused.is_file():
            prior=json.loads(frame.read_text())['summary']
            if prior.get('status')!='error' and 'cpu_total_seconds' in prior:
                return ident,'already_complete'
            frame.unlink()
        for stage in ('eomt','moge'):
            p=work/stage/(ident+'.status.json')
            status=json.loads(p.read_text()) if p.is_file() else {}
            times[stage+'_seconds']=status.get('elapsed_seconds')
            if not fused.is_file() and status.get('status')!='ok':
                raise RuntimeError(f"{stage}: {status.get('error','missing successful inference')}")
        t=time.perf_counter()
        batch.fuse(a,c,[r],work)
        times['npz_seconds']=time.perf_counter()-t
        (local/'rgb').mkdir(parents=True,exist_ok=True)
        link=local/'rgb'/r['staged']
        if not link.exists(): link.symlink_to(Path(c['data_root'])/r['image'])
        batch.draw_frame=draw_four
        # Remove only our incomplete/error JSON so delivery can retry; never touch old experiments.
        if frame.exists(): frame.unlink()
        t=time.perf_counter()
        batch.delivery(a,c,[r],local)
        data=json.loads(frame.read_text())
        data['summary'].update(times,cpu_delivery_and_render_seconds=time.perf_counter()-t,cpu_total_seconds=time.perf_counter()-start)
        batch.atomic_json(frame,data)
        # Raw inputs are unnecessary once both permanent results and timings exist.
        for p in (work/'eomt'/f'{ident}.npy',work/'moge'/f'{ident}_depth.npy',work/'moge'/f'{ident}_meta.json'):
            p.unlink(missing_ok=True)
        shutil.rmtree(local,ignore_errors=True)
        return ident,data['summary']['status']
    except Exception as exc:
        traceback.print_exc()
        summary=dict(sample=ident,dataset=r['dataset'],group=r['group'],source_image=r['image'],
                     status='error',error=repr(exc),tested=0,accepted=0,ranked=0,rejections={},
                     cpu_total_seconds=time.perf_counter()-start)
        summary.update(times)
        batch.atomic_json(frame,{'summary':summary,'candidates':[]})
        return ident,'error'


def cpu(a,c):
    if a.workers<1: raise ValueError('workers must be positive')
    run=a.run_dir; (run/'frames').mkdir(exist_ok=True)
    # Store exact geometry settings used by the existing algorithm.
    sys.path.insert(0,str(BASE/'delivery_zone'))
    import delivery_zone_batch as geo
    cfg=json.loads((run/'config.json').read_text())
    cfg['geometry_options']=json.loads(json.dumps(vars(geo.args_parser().parse_args([])),default=str))
    cfg['geometry_options'].update(no_ply=True,no_overview=True)
    batch.atomic_json(run/'config.json',cfg)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ident,status in pool.map(cpu_one,[(run,c,r) for r in c['records']]):
            print('[CPU]',ident,status,flush=True)
    batch.finish(a,c)
    errors=[]
    for r in c['records']:
        s=json.loads((run/'frames'/f"{r['id']}.json").read_text())['summary']
        if s['status'] in ('error','orientation_unsupported','geometry_unusable'): errors.append(s)
    batch.atomic_json(run/'errors.json',errors)
    if any(s['status']=='error' for s in errors):
        raise SystemExit('Some images failed; see summary.csv and errors.json. Raw failed inputs retained.')
    shutil.rmtree(workdir(run)/'rgb',ignore_errors=True)
    print('MESSI FULL TEST COMPLETE',flush=True)


def main():
    a=args()
    if a.stage=='plan': plan(a); return
    c=read_plan(a.run_dir)
    if a.stage=='cpu': cpu(a,c)
    else: globals()[a.stage](a,c['records'])

if __name__=='__main__': main()
