#!/usr/bin/env python3
"""Dataset-scale EoMT/MoGe/CSF/RANSAC runner. Uses existing validated modules.
One run directory per immutable plan. Resume by resubmitting the same directory.
No source model files or original experiment outputs are modified.
"""
import argparse, csv, hashlib, json, math, os, re, shutil, sys, tarfile, time, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np

BASE=Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
DATA=Path('/scratch/user/nitaishah/SemanticDrone')
SETS=('seeandsay','messi','tugraz','uavidpp')
COUNTS={'seeandsay':2666,'messi':350,'tugraz':40,'uavidpp':150}
EXT={'.jpg','.jpeg','.png','.tif','.tiff'}
ROOT=Path(__file__).resolve().parent

def atomic_json(path,value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def write_csv(path,rows,fields):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)
    tmp.replace(path)

def finite(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def old_fusion_lookup(base):
    d=base/'outputs/fusion_test12_v1'
    if not (d/'manifest.csv').is_file():return {}
    with (d/'manifest.csv').open(newline='') as f:
        return {(r['dataset'],r['image'],r.get('archive','')):str(d/(r['id']+'.npz'))
                for r in csv.DictReader(f) if (d/(r['id']+'.npz')).is_file()}

def select(a):
    rows=[]
    reuse=old_fusion_lookup(a.base)
    if a.image_dir:
        if a.datasets or a.videos:raise ValueError('Choose custom images OR datasets')
        for p in sorted(a.image_dir.resolve().rglob('*')):
            if p.is_file() and p.suffix.lower() in EXT:
                rows.append(dict(dataset='custom',image=str(p),mask='',archive='',group='custom',video=''))
    else:
        datasets=a.datasets or ['seeandsay']
        if a.videos and datasets!=['seeandsay']:raise ValueError('--videos requires See&Say only')
        for ds in datasets:
            d=json.loads((a.data_root/'unified/v1/manifests'/f'{ds}.json').read_text())
            records=d[a.split]
            if a.split=='test' and len(records)!=COUNTS[ds]:raise ValueError(f'Frozen count changed: {ds}')
            for r in records:
                video=r.get('video','')
                if a.videos and video not in a.videos:continue
                rows.append(dict(dataset=ds,image=r['image'],mask=r.get('mask',''),
                    archive=r.get('archive',''),group=video or r.get('flight_group') or r.get('sequence') or ds,video=video))
    if not rows:raise ValueError('No selected images')
    telemetry={}
    for video in sorted({r['video'] for r in rows if r['video']}):
        p=a.data_root/'SeeAndSay/telemetry'/f'{video}.csv'
        if p.is_file():
            with p.open(newline='') as f:
                for t in csv.DictReader(f):
                    key=(video,int(t['source_frame']))
                    if key in telemetry:raise ValueError(f'Duplicate telemetry {key}')
                    telemetry[key]={k:finite(t.get(k)) for k in ('time_s','height_m','abs_alt_m',
                        'gimbal_pitch_deg','gimbal_roll_deg','gimbal_yaw_deg','v_speed_mps')}
    seen=set()
    for r in rows:
        p=Path(r['image'])
        if p.suffix.lower() not in EXT:raise ValueError(f'Invalid image: {p}')
        ds=r['dataset']
        if ds=='seeandsay':
            frame=int(p.stem.removeprefix('f'))
            ident=f"{r['video']}_{p.stem}"
            t=telemetry.get((r['video'],frame),{})
        else:
            frame=None;t={}
            safe=re.sub(r'[^A-Za-z0-9_-]','_',p.stem)
            ident=f"{ds}_{safe}_{hashlib.sha256(r['image'].encode()).hexdigest()[:12]}"
        if ident in seen:raise ValueError(f'Duplicate image ID {ident}')
        seen.add(ident)
        r.update(id=ident,staged=ident+p.suffix.lower(),source_frame=frame,telemetry=t,
                 reuse=reuse.get((ds,r['image'],r['archive']),''))
        if not r['archive'] and not (a.data_root/p).is_file():
            raise FileNotFoundError(a.data_root/p)
        if r['archive'] and not (a.data_root/r['archive']).is_file():
            raise FileNotFoundError(a.data_root/r['archive'])
    rows.sort(key=lambda r:(r['dataset'],r['group'],r['source_frame'] if r['source_frame'] is not None else 0,r['image']))
    return rows

def plan(a):
    if a.chunk_size<1:raise ValueError('Invalid chunk size')
    if not 0<=a.max_off_nadir<=30:raise ValueError('Invalid nadir tolerance')
    if a.run_dir.exists() and any(a.run_dir.iterdir()):raise FileExistsError('Run directory already exists; use existing plan for resume')
    rows=select(a)
    a.run_dir.mkdir(parents=True,exist_ok=True)
    cfg=dict(base=str(a.base.resolve()),data_root=str(a.data_root.resolve()),chunk_size=a.chunk_size,
             max_off_nadir=a.max_off_nadir,assume_nadir=a.assume_nadir,split=a.split,records=rows)
    atomic_json(a.run_dir/'plan.json',cfg)
    write_csv(a.run_dir/'manifest.csv',rows,['id','dataset','image','mask','archive','staged','group','video','source_frame','reuse'])
    from collections import Counter
    print('Selected:',dict(Counter(r['dataset'] for r in rows)))
    print('Groups:',dict(Counter(r['group'] for r in rows)))
    print('Telemetry matches:',sum(bool(r['telemetry']) for r in rows))
    print('Previously fused predictions:',sum(bool(r['reuse']) for r in rows))
    print('Chunks:',math.ceil(len(rows)/a.chunk_size))
    print('Plan:',a.run_dir/'plan.json')

def settings(a):
    c=json.loads((a.run_dir/'plan.json').read_text())
    rows=c['records']
    if a.chunk is None or not 0<=a.chunk<math.ceil(len(rows)/c['chunk_size']):
        raise ValueError('Valid --chunk required')
    start=a.chunk*c['chunk_size']
    return c,rows[start:start+c['chunk_size']],a.run_dir/'chunks'/f'{a.chunk:04d}'

def fused_path(a,r):return a.run_dir/'fused'/(r['id']+'.npz')

def prepare(a,c,rows,work):
    rgb=work/'rgb';rgb.mkdir(parents=True,exist_ok=True)
    (a.run_dir/'fused').mkdir(exist_ok=True)
    data=Path(c['data_root'])
    archives=defaultdict(list)
    for r in rows:
        target=fused_path(a,r)
        if r['reuse'] and not target.exists():
            p=Path(r['reuse'])
            if not p.is_file():raise FileNotFoundError(p)
            target.symlink_to(p)
        if (a.run_dir/'frames'/f"{r['id']}.json").is_file() and (a.run_dir/'frames'/f"{r['id']}.jpg").is_file():continue
        dst=rgb/r['staged']
        if dst.is_file() and dst.stat().st_size>0:continue
        if r['archive']:archives[r['archive']].append(r)
        else:
            src=data/r['image']
            if dst.is_symlink():dst.unlink()
            dst.symlink_to(src)
    for archive,recs in archives.items():
        wanted={r['image'].lstrip('./'):r for r in recs}
        found=set()
        with tarfile.open(data/archive,'r:*') as tf:
            for member in tf:
                if not member.isfile():continue
                name=member.name.lstrip('./')
                parts=name.split('/')
                key='/'.join(parts[-2:])
                if key not in wanted:continue
                if key in found:raise ValueError(f'Duplicate archive member {key}')
                r=wanted[key];dst=rgb/r['staged'];tmp=dst.with_suffix(dst.suffix+'.tmp')
                with tf.extractfile(member) as src,tmp.open('wb') as f:shutil.copyfileobj(src,f)
                if tmp.stat().st_size==0:raise ValueError(f'Empty member {key}')
                tmp.replace(dst);found.add(key)
        if found!=set(wanted):raise FileNotFoundError(f'Missing archive members: {set(wanted)-found}')
    print(f'Chunk {a.chunk}: staged {len(rows)} records',flush=True)

def inference(a,c,rows,work):
    # Preserve the exact model loading / preprocessing and decoding from fusion_test12.py.
    import fusion_test12 as old
    old.WORK=work;old.STAGED=work/'rgb';old.EOMT_WORK=work/'eomt';old.MOGE_WORK=work/'moge'
    pending=[r for r in rows if not fused_path(a,r).is_file()]
    old.read_manifest=lambda:pending
    if not pending:print('All chunk predictions already fused');return
    # Validate interrupted intermediate writes before reusing.
    from PIL import Image
    for r in pending:
        with Image.open(old.STAGED/r['staged']) as im:
            shape=(im.height,im.width)
        paths=[old.EOMT_WORK/(r['id']+'.npy')] if a.stage=='eomt' else [old.MOGE_WORK/(r['id']+'_depth.npy')]
        for p in paths:
            if p.exists():
                try:
                    v=np.load(p,mmap_mode='r',allow_pickle=False)
                    if v.shape!=shape:raise ValueError('shape mismatch')
                    del v
                    if a.stage=='moge':
                        meta=json.loads((old.MOGE_WORK/(r['id']+'_meta.json')).read_text())
                        if not all(k in meta['intrinsics'] for k in ('fx','fy','cx','cy','is_normalized')):
                            raise ValueError('bad metadata')
                except Exception:
                    p.unlink(missing_ok=True)
                    if a.stage=='moge':(old.MOGE_WORK/(r['id']+'_meta.json')).unlink(missing_ok=True)
    getattr(old,a.stage)()

def fuse(a,c,rows,work):
    import fusion_test12 as old
    for r in rows:
        dst=fused_path(a,r)
        if dst.is_file():continue
        name=r['id']
        z=np.load(work/'moge'/f'{name}_depth.npy',mmap_mode='r',allow_pickle=False)
        labels=np.load(work/'eomt'/f'{name}.npy',mmap_mode='r',allow_pickle=False)
        intr=json.loads((work/'moge'/f'{name}_meta.json').read_text())['intrinsics']
        if z.shape!=labels.shape or z.ndim!=2:raise ValueError(f'Shape mismatch {name}')
        K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]],np.float32)
        if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError(f'Invalid intrinsics {name}')
        tmp=dst.with_name(dst.stem+'.tmp.npz')
        np.savez_compressed(tmp,depth_m=np.asarray(z,dtype=np.float32),semantic_id=np.asarray(labels,dtype=np.uint8),
                            intrinsics=K,is_normalized=np.array(bool(intr['is_normalized'])),class_names=np.array(old.CLASSES))
        tmp.replace(dst)
        print('[FUSED]',name,flush=True)

def orientation(r,c):
    """Assume telemetry gimbal pitch is earth-referenced, roll ~0; no yaw needed for gravity."""
    if r['dataset']=='seeandsay':
        t=r['telemetry'];p=t.get('gimbal_pitch_deg');roll=t.get('gimbal_roll_deg')
        if p is None or roll is None:return None,'missing_camera_attitude'
        theta=p+90.
        if abs(theta)>c['max_off_nadir'] or abs(roll)>1.:return None,'outside_supported_camera_attitude'
        return math.radians(theta),'telemetry_pitch_assumed_earth_referenced'
    if r['dataset'] in ('messi','tugraz') or c['assume_nadir']:
        return 0.,'nadir_assumption_unverified'
    return None,'unknown_or_oblique_camera_attitude'

def draw_frame(bgr,depth,labels,r,summary,g,chosen,geom,geo,a):
    import cv2
    W,H=960,540
    image=cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA)
    if g is not None:
        # Draw candidate rings in the original image coordinate system.
        sx=W/g['W'];sy=H/g['H']
        for row in chosen:
            center,n=geom[row['id']]
            for radius,color in ((a.radius+a.margin,(255,255,0)),(a.radius,(0,255,80))):
                poly=geo.project(geo.circle_xyz(center,n,radius),g)
                if poly is None:continue
                xy=(poly*g['s']+g['off'])*[sx,sy]
                cv2.polylines(image,[np.rint(xy).astype(np.int32)],True,color,2,cv2.LINE_AA)
            loc=(int(row['image_u']*sx),int(row['image_v']*sy))
            cv2.putText(image,f"#{row['rank']} {row['score']:.0f}",loc,cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,f"#{row['rank']} {row['score']:.0f}",loc,cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    canvas=np.zeros((600,960,3),np.uint8);canvas[:540]=image
    t=r['telemetry']
    def fmt(v):return 'n/a' if v is None else f'{v:.1f}'
    line=f"{r['id']} | time {fmt(t.get('time_s'))} s | height {fmt(t.get('height_m'))} m | pitch {fmt(t.get('gimbal_pitch_deg'))}"
    line2=f"{summary['status']} | ranked {summary.get('ranked',0)} | model geometry, not verified safety"
    cv2.putText(canvas,line[:125],(12,562),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(canvas,line2[:125],(12,585),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv2.LINE_AA)
    return canvas

def delivery(a,c,rows,work):
    # Set thread limits before importing geometry (NumPy may already be loaded).
    import cv2
    sys.path.insert(0,str(ROOT/'delivery_zone'))
    import delivery_zone_batch as geo
    opts=geo.args_parser().parse_args([])
    opts.no_ply=True;opts.no_overview=True
    frames=a.run_dir/'frames';frames.mkdir(exist_ok=True)
    orig_csf=geo.csf_ground_mask
    for r in rows:
        start=time.monotonic()
        target=frames/(r['id']+'.json');jpg=frames/(r['id']+'.jpg')
        if target.is_file() and jpg.is_file():continue
        with np.load(fused_path(a,r),allow_pickle=False) as f:
            depth=f['depth_m'];labels=f['semantic_id'];K=f['intrinsics'];norm=bool(f['is_normalized'])
            if list(f['class_names'])!=geo.NAMES:raise ValueError('Taxonomy mismatch')
        bgr=cv2.imread(str(work/'rgb'/r['staged']))
        if bgr is None or bgr.shape[:2]!=depth.shape:raise ValueError(f'RGB mismatch {r["id"]}')
        theta,attitude=orientation(r,c)
        valid=np.isfinite(depth)&(depth>0)
        summary=dict(sample=r['id'],dataset=r['dataset'],group=r['group'],video=r['video'],
            source_frame=r['source_frame'],source_image=r['image'],orientation=attitude,
            valid_depth_pct=float(100*valid.mean()),median_model_depth_m=float(np.median(depth[valid])) if valid.any() else None,
            semantic_eligible_pct=float(100*geo.blocks_all(valid&np.isin(labels,[4,5]),opts.stride,depth.shape[0]//opts.stride,depth.shape[1]//opts.stride).mean()),
            tested=0,accepted=0,ranked=0,status='orientation_unsupported',rejections={})
        summary.update(r['telemetry'])
        g=None;chosen=[];geom={}
        if theta is not None:
            # Rotate only the CSF input; leave camera coordinates unchanged for
            # RANSAC and image projection. A positive tilt rotates camera Y/Z.
            ct,st=math.cos(theta),math.sin(theta)
            R=np.array([[1.,0.,0.],[0.,ct,-st],[0.,st,ct]])
            geo.csf_ground_mask=lambda P,valid,opts:orig_csf(P@R.T,valid,opts)
            try:
                g=geo.make_scene(depth,labels,K,norm,opts)
            except ValueError as e:
                if 'CSF cloth extent too large' not in str(e):raise
                summary.update(status='geometry_unusable',geometry_error=str(e))
            finally:geo.csf_ground_mask=orig_csf
        if g is not None:
            areas=geo.mesh_areas(g)
            centers,sx,sy,med=geo.proposal_grid(g,opts)
            rng=np.random.default_rng(42+zlib.crc32(r['id'].encode()))
            records=[]
            for i,(rr,cc) in enumerate(centers,1):
                rec,geometry=geo.evaluate(rr,cc,i,r['id'],g,opts,rng)
                records.append(rec)
                if geometry is not None:geom[i]=geometry
            accepted,chosen=geo.rank_candidates(records,geom,opts)
            for row in chosen:
                n=np.array([row['nx'],row['ny'],row['nz']])
                row['assumed_gravity_slope_deg']=math.degrees(math.acos(np.clip(abs((R@n)[2]),0,1)))
            from collections import Counter
            summary.update(status='candidates_found' if chosen else 'no_candidates_passed',
                tested=len(records),accepted=len(accepted),ranked=len(chosen),
                semantic_eligible_pct=float(100*g['semantic_eligible'].mean()),
                csf_ground_pct=float(100*g['ground'].mean()),eligible_pct=float(100*g['eligible'].mean()),
                csf_seconds=float(g['csf_seconds']),components=g['n']-1,
                largest_component_mesh_area_m2=float(areas[1:].max()) if g['n']>1 else 0.,
                best_score=chosen[0]['score'] if chosen else None,
                rejections=dict(Counter(q['reason'] for q in records if q['status']=='rejected')))
        summary['elapsed_seconds']=round(time.monotonic()-start,3)
        canvas=draw_frame(bgr,depth,labels,r,summary,g,chosen,geom,geo,opts)
        tmp=jpg.with_name(jpg.stem+'.tmp.jpg')
        if not cv2.imwrite(str(tmp),canvas,[cv2.IMWRITE_JPEG_QUALITY,85]):raise IOError(tmp)
        tmp.replace(jpg)
        atomic_json(target,dict(summary=summary,candidates=chosen))
        print(f"[DELIVERY] {r['id']} {summary['status']} ranked={summary['ranked']}",flush=True)
    # A marker is only written when all frame outputs exist.
    if not all((frames/(r['id']+'.json')).is_file() and (frames/(r['id']+'.jpg')).is_file() for r in rows):
        raise RuntimeError('Incomplete chunk')
    (work/'DONE').touch()
    for name in ('rgb','eomt','moge','moge_pending'):
        shutil.rmtree(work/name,ignore_errors=True)

def finish(a,c):
    import cv2
    frames=a.run_dir/'frames'; summaries=[];candidates=[];groups=defaultdict(list)
    for r in c['records']:
        path=frames/(r['id']+'.json')
        if not path.is_file():raise FileNotFoundError(path)
        data=json.loads(path.read_text());s=data['summary']
        s['rejections']=json.dumps(s['rejections'],sort_keys=True)
        summaries.append(s);candidates.extend(data['candidates'])
        if r['video']:groups[r['video']].append(r)
    fields=list(dict.fromkeys(k for row in summaries for k in row))
    write_csv(a.run_dir/'summary.csv',summaries,fields)
    fields=list(dict.fromkeys(k for row in candidates for k in row)) or ['sample','rank','score']
    write_csv(a.run_dir/'candidates.csv',candidates,fields)
    for video,rows in groups.items():
        dst=a.run_dir/(video+'_annotated.mp4');tmp=dst.with_name(dst.stem+'.tmp.mp4')
        times=[r['telemetry'].get('time_s') for r in rows]
        dt=np.diff([t for t in times if t is not None]);dt=dt[dt>0]
        fps=float(1/np.median(dt)) if len(dt) else 5.
        writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(960,600))
        if not writer.isOpened():raise RuntimeError(f'Cannot open video writer {tmp}')
        try:
            for r in rows:
                bgr=cv2.imread(str(frames/(r['id']+'.jpg')))
                if bgr is None or bgr.shape[:2]!=(600,960):raise ValueError(f'Missing video frame {r["id"]}')
                writer.write(bgr)
        finally:writer.release()
        tmp.replace(dst)
    print(f"COMPLETE: {len(summaries)} frames; {len(candidates)} ranked candidates",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['plan','chunks','prepare','eomt','moge','fuse','delivery','finish'])
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--data-root',type=Path,default=DATA)
    p.add_argument('--datasets',nargs='+',choices=SETS)
    p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--videos',nargs='+')
    p.add_argument('--image-dir',type=Path)
    p.add_argument('--chunk-size',type=int,default=128)
    p.add_argument('--chunk',type=int)
    p.add_argument('--max-off-nadir',type=float,default=5.)
    p.add_argument('--assume-nadir',action='store_true',help='Explicit assumption for custom/other images; use cautiously')
    a=p.parse_args();a.run_dir=a.run_dir.resolve()
    if a.stage=='plan':plan(a);return
    c=json.loads((a.run_dir/'plan.json').read_text())
    if a.stage=='chunks':
        print(' '.join(str(i) for i in range(math.ceil(len(c['records'])/c['chunk_size']))));return
    if a.stage=='finish':finish(a,c);return
    c,rows,work=settings(a)
    if (work/'DONE').is_file():print(f'SKIP completed chunk {a.chunk}');return
    if a.stage in ('eomt','moge'):inference(a,c,rows,work)
    else:globals()[a.stage](a,c,rows,work)
if __name__=='__main__':main()
