#!/usr/bin/env python3
"""Manual aerial image inference and exploratory landing-zone detection.
Uses the existing fusion_test12 and delivery_zone_batch implementations.
One model load per run, no previous predictions, no videos or chunks.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
EOMT_DEPS = '/scratch/user/nitaishah/venvs/eomt_pydeps'
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--images', nargs='+', type=Path)
    g.add_argument('--image-list', type=Path, help='One image path per line, relative paths resolved from list directory')
    g.add_argument('--input-dir', type=Path)
    g.add_argument('--worker', choices=('eomt', 'moge'), help=argparse.SUPPRESS)
    p.add_argument('--recursive', action='store_true')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--assume-nadir', action='store_true', help='Explicitly enable landing-zone analysis for approximately downward-facing imagery')
    p.add_argument('--stride', type=int, default=8, help='Point cloud export stride; geometry retains its original stride=8')
    return p


def select(a):
    if a.recursive and a.input_dir is None:
        raise ValueError('--recursive requires --input-dir')
    if a.images:
        paths = a.images
    elif a.image_list:
        source = a.image_list.resolve(strict=True)
        paths = [source.parent / line.strip() for line in source.read_text().splitlines() if line.strip()]
    else:
        root = a.input_dir.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        scan = root.rglob('*') if a.recursive else root.iterdir()
        paths = sorted(p for p in scan if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError('No images selected')
    rows, seen = [], set()
    for p in paths:
        p = p.resolve(strict=True)
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            raise ValueError(f'Unsupported image: {p}')
        if p in seen:
            raise ValueError(f'Duplicate image: {p}')
        seen.add(p)
        stem = re.sub(r'[^A-Za-z0-9_-]', '_', p.stem)[:100] or 'image'
        ident = f'{len(rows)+1:03d}_{stem}'
        rows.append(dict(id=ident, image=str(p), staged=ident+p.suffix.lower()))
    return rows


def worker(stage, out):
    import fusion_test12 as old
    work = out / '.work'
    rows = json.loads((work / 'inputs.json').read_text())
    old.WORK = work
    old.STAGED = work / 'rgb'
    old.EOMT_WORK = work / 'eomt'
    old.MOGE_WORK = work / 'moge'
    old.read_manifest = lambda: rows
    getattr(old, stage)()


def csv_write(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def check_image(path, arr):
    import cv2
    if not cv2.imwrite(str(path), arr):
        raise IOError(f'Could not save {path}')


def save_clouds(folder, rgb, depth, labels, K, normalized, stride, colors):
    """Two color variants of the exact same sampled XYZ cloud, excluding sky."""
    import numpy as np
    h, w = depth.shape
    z = depth[::stride, ::stride]
    sem = labels[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0) & (sem < len(colors)) & (sem != 9)
    rr, cc = np.nonzero(valid)
    u = cc.astype(np.float32) * stride
    v = rr.astype(np.float32) * stride
    if normalized:
        u = (u + .5) / w
        v = (v + .5) / h
    zz = z[valid]
    xx = (u - K[0, 2]) / K[0, 0] * zz
    yy = (v - K[1, 2]) / K[1, 1] * zz
    arr = np.empty(len(zz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), ('class_id', 'u1')])
    arr['x'], arr['y'], arr['z'], arr['class_id'] = xx, yy, zz, sem[valid]
    header = ('ply\nformat binary_little_endian 1.0\n'
              'comment Camera coordinates: X right Y down Z forward; model-estimated metres\n'
              f'element vertex {len(arr)}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar class_id\nend_header\n')
    for name, col in [('rgb_cloud.ply', rgb[::stride, ::stride][valid]), ('semantic_cloud.ply', colors[sem[valid]])]:
        for i, k in enumerate(('red', 'green', 'blue')):
            arr[k] = col[:, i]
        with (folder / name).open('wb') as f:
            f.write(header.encode('ascii'))
            arr.tofile(f)
    return len(arr)


def depth_visual(depth):
    import numpy as np
    import cv2
    valid = np.isfinite(depth) & (depth > 0)
    result = np.zeros(depth.shape, np.uint8)
    lo = hi = None
    if valid.any():
        lo, hi = map(float, np.percentile(depth[valid], [2, 98]))
        if hi > lo:
            result[valid] = np.rint(np.clip((depth[valid]-lo)/(hi-lo), 0, 1)*255).astype(np.uint8)
        else:
            result[valid] = 128
    vis = cv2.applyColorMap(result, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis, lo, hi


def landing_image(bgr, g, chosen, geometry, opts, geo, status):
    import cv2
    import numpy as np
    h, w = bgr.shape[:2]
    scale = min(1., 1920/max(h, w))
    image = cv2.resize(bgr, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    sx, sy = image.shape[1]/w, image.shape[0]/h
    if g is not None:
        for row in reversed(chosen):
            center, normal = geometry[row['id']]
            for radius, color in [(opts.radius+opts.margin, (255,255,0)), (opts.radius, (0,255,80))]:
                poly = geo.project(geo.circle_xyz(center,normal,radius),g)
                if poly is None:
                    continue
                xy = (poly*g['s']+g['off'])*[sx,sy]
                cv2.polylines(image, [np.rint(xy).astype(np.int32)], True, (0,0,0), 5, cv2.LINE_AA)
                cv2.polylines(image, [np.rint(xy).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            loc = (round(row['image_u']*sx), round(row['image_v']*sy))
            label = f"#{row['rank']} {row['score']:.0f}"
            cv2.putText(image,label,loc,cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,label,loc,cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
    canvas = cv2.copyMakeBorder(image,0,60,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
    lines = [f'{status} | ranked: {len(chosen)} | model geometry only', 'Green: 4 m footprint; cyan: 1 m additional buffer (model scale)']
    for i, text in enumerate(lines):
        cv2.putText(canvas,text,(8,image.shape[0]+23+25*i),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    return canvas


def process(row, out, assume_nadir, stride, old, geo, opts):
    import cv2
    import numpy as np
    from collections import Counter
    start = time.monotonic()
    ident = row['id']
    work = out/'.work'
    folder = out/ident
    folder.mkdir()
    path = Path(row['image'])
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f'Cannot read {path}')
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    depth = np.load(work/'moge'/f'{ident}_depth.npy',allow_pickle=False).astype(np.float32,copy=False)
    labels = np.load(work/'eomt'/f'{ident}.npy',allow_pickle=False)
    intr = json.loads((work/'moge'/f'{ident}_meta.json').read_text())['intrinsics']
    K = np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]],np.float32)
    normalized = bool(intr['is_normalized'])
    if depth.ndim != 2 or depth.shape != labels.shape or depth.shape != rgb.shape[:2]:
        raise ValueError(f'Shape mismatch for {ident}')
    if not np.isfinite(K).all() or min(K[0,0],K[1,1]) <= 0:
        raise ValueError(f'Invalid intrinsics for {ident}')
    if not np.issubdtype(labels.dtype,np.integer) or np.any((labels < 0)|(labels >= len(old.CLASSES))):
        raise ValueError(f'Unexpected predicted class IDs for {ident}')
    if list(old.CLASSES) != list(geo.NAMES):
        raise ValueError('Taxonomy mismatch')
    labels = labels.astype(np.uint8,copy=False)
    shutil.copyfile(path,folder/('original'+path.suffix.lower()))
    vis,lo,hi = depth_visual(depth)
    check_image(folder/'depth.png',vis)
    check_image(folder/'segmentation.png',cv2.cvtColor(old.COLORS[labels],cv2.COLOR_RGB2BGR))
    np.savez_compressed(folder/'fused.npz',depth_m=depth,semantic_id=labels,intrinsics=K,is_normalized=np.array(normalized),class_names=np.array(old.CLASSES))
    npoints = save_clouds(folder,rgb,depth,labels,K,normalized,stride,old.COLORS)
    valid = np.isfinite(depth)&(depth>0)
    summary = dict(sample=ident,source_image=str(path),height=depth.shape[0],width=depth.shape[1],cloud_points=npoints,cloud_stride=stride,depth_p02_m=lo,depth_p98_m=hi,valid_depth_pct=float(100*valid.mean()),orientation='nadir_assumption_unverified' if assume_nadir else 'unknown',status='orientation_unsupported',tested=0,accepted=0,ranked=0)
    g = None
    geometry = {}
    chosen = []
    if assume_nadir:
        try:
            g = geo.make_scene(depth,labels,K,normalized,opts)
        except ValueError as e:
            if 'CSF cloth extent too large' not in str(e):
                raise
            summary.update(status='geometry_unusable',geometry_error=str(e))
    if g is not None:
        centers,sx,sy,med = geo.proposal_grid(g,opts)
        rng = np.random.default_rng(42+zlib.crc32(ident.encode()))
        records = []
        for i,(r,c) in enumerate(centers,1):
            rec,plane = geo.evaluate(r,c,i,ident,g,opts,rng)
            records.append(rec)
            if plane is not None:
                geometry[i] = plane
        accepted,chosen = geo.rank_candidates(records,geometry,opts)
        geo.write_ply(folder/'landing_zones.ply',g,records,geometry,chosen,opts)
        summary.update(status='candidates_found' if chosen else 'no_candidates_passed',tested=len(records),accepted=len(accepted),ranked=len(chosen),semantic_eligible_pct=float(100*g['semantic_eligible'].mean()),csf_ground_pct=float(100*g['ground'].mean()),eligible_pct=float(100*g['eligible'].mean()),best_score=chosen[0]['score'] if chosen else None,csf_seconds=g['csf_seconds'],rejections=json.dumps(dict(Counter(r['reason'] for r in records if r['status']=='rejected')),sort_keys=True))
    check_image(folder/'landing_zones.jpg',landing_image(bgr,g,chosen,geometry,opts,geo,summary['status']))
    summary['elapsed_seconds'] = round(time.monotonic()-start,2)
    print(f"[RESULT] {ident}: {summary['status']} | tested={summary['tested']} accepted={summary['accepted']} ranked={summary['ranked']} | {summary['elapsed_seconds']}s",flush=True)
    return summary,chosen


def main():
    a = parser().parse_args()
    out = a.out.resolve()
    if a.worker:
        worker(a.worker,out)
        return
    if a.stride < 1:
        raise ValueError('--stride must be positive')
    rows = select(a)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    import fusion_test12 as old
    sys.path.insert(0,str(ROOT/'delivery_zone'))
    import delivery_zone_batch as geo
    if a.assume_nadir:
        import CSF
    opts = geo.args_parser().parse_args([])
    out.mkdir(parents=True)
    work = out/'.work'
    (work/'rgb').mkdir(parents=True)
    (work/'inputs.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        (work/'rgb'/r['staged']).symlink_to(r['image'])
        print(f"[INPUT] {r['id']} {r['image']}",flush=True)
    env = os.environ.copy()
    env.pop('PYTHONPATH',None)
    eomt_env = dict(env,PYTHONPATH=EOMT_DEPS)
    for stage,worker_env in [('eomt',eomt_env),('moge',env)]:
        print(f'===== {stage.upper()} : {len(rows)} images =====',flush=True)
        python = os.environ.get('EOMT_PYTHON',sys.executable) if stage=='eomt' else sys.executable
        subprocess.run([python,'-u',str(Path(__file__).resolve()),'--worker',stage,'--out',str(out)],env=worker_env,check=True)
    summaries, candidates, errors = [], [], []
    for row in rows:
        try:
            summary,chosen = process(row,out,a.assume_nadir,a.stride,old,geo,opts)
            summaries.append(summary)
            candidates.extend(chosen)
        except Exception as e:
            import traceback
            traceback.print_exc()
            errors.append(dict(sample=row['id'],source_image=row['image'],status='error',error=repr(e)))
        # Persist results after every image, including failures.
        report=summaries+errors
        fields=list(dict.fromkeys(k for r in report for k in r))
        csv_write(out/'summary.csv',report,fields)
        csv_write(out/'candidates.csv',candidates,geo.FIELDS)
    if errors:
        raise SystemExit(f'{len(errors)} failed image(s); .work retained for diagnosis')
    shutil.rmtree(work)
    print(f'COMPLETE: {len(summaries)} images | {len(candidates)} ranked candidates | {out}',flush=True)


if __name__ == '__main__':
    main()
