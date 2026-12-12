#!/usr/bin/env python3
"""Frozen-test 12-frame EoMT + MoGe2-Aerial semantic point-cloud experiment.

Stages (in order): prepare, eomt, moge, fuse.
- Uses original frozen test manifests (3 images per dataset; seed 42).
- Reuses existing trained EoMT inference/model code and MoGe2 demo.
- Keeps only: <id>.npz, <id>_semantic.ply per image + summary.csv,
  manifest.csv, and overview.jpg. Temporary material is deleted on success.
- No fine-tuning, no new Python environment, no modification to source repos.
"""
import argparse
import csv
from collections import defaultdict
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

SEMANTIC_ROOT = Path('/scratch/user/nitaishah/UAVSemanticSegmentation')
DATA_ROOT = Path('/scratch/user/nitaishah/SemanticDrone')
MOGE_BASE = Path('/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth')
MOGE_REPO = MOGE_BASE / 'AerialMetric'
MOGE_CKPT = MOGE_BASE / 'checkpoints/weights/Moge2-Aerial.pt'
OUT = MOGE_BASE / 'outputs/fusion_test12_v1'
WORK = OUT / '_work'
STAGED = WORK / 'rgb'
MOGE_WORK = WORK / 'moge'
EOMT_WORK = WORK / 'eomt'

DATASETS = ('seeandsay', 'messi', 'tugraz', 'uavidpp')
PER_DATASET = 3
SEED = 42
STRIDE = 8
CLASSES = [
    'person', 'animal', 'vehicle', 'structure', 'hard_surface',
    'soft_ground', 'rough_ground', 'tree_shrub', 'water', 'sky',
    'obstacle_object',
]
COLORS = np.array([
    [235, 70, 70], [246, 158, 66], [65, 155, 237],
    [146, 88, 184], [230, 203, 67], [176, 137, 87],
    [130, 110, 96], [54, 170, 91], [46, 185, 208],
    [118, 191, 242], [245, 96, 170],
], dtype=np.uint8)


def entries():
    rng = random.Random(SEED)
    result = []
    for dataset in DATASETS:
        path = DATA_ROOT / 'unified/v1/manifests' / f'{dataset}.json'
        data = json.loads(path.read_text())
        test = data['test']
        expected = {'seeandsay': 2666, 'messi': 350, 'tugraz': 40, 'uavidpp': 150}[dataset]
        if len(test) != expected:
            raise RuntimeError(f'{dataset} test partition changed: {len(test)} != {expected}')
        # Dataset-level stratification plus diverse sequences/altitudes:
        # sample different test videos (See&Say), flight groups (MESSI),
        # and sequences (UAVid++). TU Graz is sampled uniformly.
        group_key = {'seeandsay':'video', 'messi':'flight_group',
                     'uavidpp':'sequence'}.get(dataset)
        if group_key:
            buckets = defaultdict(list)
            for record in test:
                buckets[record[group_key]].append(record)
            if len(buckets) < PER_DATASET:
                raise RuntimeError(f'Not enough distinct test groups for {dataset}')
            groups = rng.sample(sorted(buckets), PER_DATASET)
            chosen = [rng.choice(sorted(buckets[g], key=lambda r:r['image'])) for g in groups]
        else:
            chosen = rng.sample(test, PER_DATASET)
        for index, record in enumerate(chosen):
            suffix = Path(record['image']).suffix.lower()
            if suffix not in ('.jpg', '.jpeg', '.png', '.tif', '.tiff'):
                raise ValueError(f'Unsupported image extension {record["image"]}')
            result.append({
                'id': f'{dataset}_{index+1:02d}',
                'dataset': dataset,
                'image': record['image'],
                'mask': record['mask'],
                'archive': record.get('archive', ''),
                'staged': f'{dataset}_{index+1:02d}{suffix}',
            })
    return result


def read_manifest():
    path = OUT / 'manifest.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}; run --stage prepare first')
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    expected = entries()
    if rows != expected:
        raise RuntimeError('Manifest no longer agrees with seed=42 frozen-test sample; stopping')
    return rows


def extract_seeandsay(rec):
    archive = DATA_ROOT / rec['archive']
    if not archive.is_file():
        raise FileNotFoundError(f'Missing See&Say archive: {archive}')
    # Archive member names can differ in their leading ./ or data/ directory.
    with tarfile.open(archive, 'r:*') as tf:
        target = rec['image'].lstrip('./')
        candidates = [m for m in tf.getmembers() if m.isfile() and
                      (m.name.lstrip('./') == target or
                       m.name.lstrip('./').endswith('/' + target))]
        if len(candidates) != 1:
            raise RuntimeError(f'Expected unique member {target} in {archive}; found {len(candidates)}')
        source = tf.extractfile(candidates[0])
        if source is None:
            raise RuntimeError(f'Cannot read archive member: {target}')
        with (STAGED / rec['staged']).open('wb') as dst:
            shutil.copyfileobj(source, dst)


def prepare():
    if (OUT / 'summary.csv').exists():
        print('[SKIP] Final summary already exists; experiment previously completed')
        return
    selected = entries()
    OUT.mkdir(parents=True, exist_ok=True)
    STAGED.mkdir(parents=True, exist_ok=True)
    with (OUT / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id','dataset','image','mask','archive','staged'])
        writer.writeheader()
        writer.writerows(selected)
    print(f'Seed={SEED} | {len(selected)} unique frozen-test images (3 per dataset)')
    for rec in selected:
        target = STAGED / rec['staged']
        if not target.is_file():
            if rec['dataset'] == 'seeandsay':
                extract_seeandsay(rec)
            else:
                src = DATA_ROOT / rec['image']
                if not src.is_file():
                    raise FileNotFoundError(src)
                target.symlink_to(src)
        if target.stat().st_size == 0:
            raise RuntimeError(f'Empty staging image {target}')
        print(f"[{rec['dataset']:9s}] {rec['image']} -> {target.name}", flush=True)
    print('PREPARE COMPLETED', flush=True)


def eomt():
    import torch
    import torch.nn.functional as F
    from PIL import Image

    selected = read_manifest()
    pending = [r for r in selected if not (EOMT_WORK / f"{r['id']}.npy").is_file()]
    if not pending:
        print('[SKIP] All EoMT semantic arrays already exist', flush=True)
        return
    EOMT_WORK.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SEMANTIC_ROOT))
    from inference.predict_uavstereo_eomt import preprocess, load_model
    from training.mask2former_ops import mask2former_semantic_scores

    if not torch.cuda.is_available():
        raise RuntimeError('EoMT requires a CUDA GPU in this experiment')
    device = torch.device('cuda')
    print(f'EoMT GPU: {torch.cuda.get_device_name(0)}', flush=True)
    model, epoch = load_model(device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    with torch.inference_mode():
        for rec in pending:
            start = time.perf_counter()
            with Image.open(STAGED / rec['staged']) as im:
                rgb = im.convert('RGB')
            w, h = rgb.size
            x, (x0, y0, nw, nh) = preprocess(rgb)
            x = x.to(device)
            with torch.autocast(device_type='cuda', dtype=dtype):
                output = model(pixel_values=x)
            scores = mask2former_semantic_scores(output, size=(640, 640))
            scores = scores[:, :, y0:y0+nh, x0:x0+nw].float()
            if scores.shape[1] != 11:
                raise RuntimeError('Unexpected number of EoMT semantic class scores')
            # Exact bilinear mapping to original image coordinates but in manageable
            # 128-row stripes: prevents 11 x (20-megapixel) GPU allocations on T4.
            labels = np.empty((h, w), dtype=np.uint8)
            xx = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 - 1
            for row0 in range(0, h, 128):
                row1 = min(row0 + 128, h)
                yy = (torch.arange(row0, row1, device=device, dtype=torch.float32) + 0.5) / h * 2 - 1
                grid = torch.empty((1, row1-row0, w, 2), device=device, dtype=torch.float32)
                grid[0, :, :, 0] = xx.unsqueeze(0)
                grid[0, :, :, 1] = yy.unsqueeze(1)
                chunk = F.grid_sample(scores, grid, mode='bilinear',
                                      padding_mode='border', align_corners=False)
                labels[row0:row1, :] = chunk.argmax(1)[0].byte().cpu().numpy()
            np.save(EOMT_WORK / f"{rec['id']}.npy", labels)
            print(f"[EoMT epoch {epoch}] {rec['id']}: {w}x{h} "
                  f"{time.perf_counter()-start:.1f}s", flush=True)
            del x, scores, output, labels, rgb
    print('EOMT COMPLETED', flush=True)


def moge():
    selected = read_manifest()
    MOGE_WORK.mkdir(parents=True, exist_ok=True)
    ready = []
    pending = []
    for rec in selected:
        name = Path(rec['staged']).stem
        if (MOGE_WORK / f'{name}_depth.npy').is_file() and (MOGE_WORK / f'{name}_meta.json').is_file():
            ready.append(rec)
        else:
            pending.append(rec)
    if not pending:
        print('[SKIP] All MoGe depth arrays already exist', flush=True)
        return
    if not MOGE_CKPT.is_file():
        raise FileNotFoundError(MOGE_CKPT)
    # Only feed pending inputs to avoid redoing costly inference if resuming.
    pending_dir = WORK / 'moge_pending'
    pending_dir.mkdir(parents=True, exist_ok=True)
    for stale in pending_dir.iterdir():
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
    for rec in pending:
        source = STAGED / rec['staged']
        if not source.is_file():
            raise FileNotFoundError(source)
        (pending_dir / source.name).symlink_to(source)
    cmd = [sys.executable, '-u', str(MOGE_REPO/'demo_infer.py'),
           '--input', str(pending_dir), '--model','lora', '--lora_rank','96',
           '--checkpoint', str(MOGE_CKPT), '--output', str(MOGE_WORK),
           '--resize','768', '--resolution_level','6', '--device','cuda', '--fp16']
    print(f'Running MoGe2-Aerial once for {len(pending)} pending test images', flush=True)
    subprocess.run(cmd, cwd=MOGE_REPO, check=True)
    shutil.rmtree(pending_dir)
    print('MOGE COMPLETED', flush=True)


def export_semantic_ply(path, rgb, z, labels, intr, stride=STRIDE):
    h, w = z.shape
    grid_z = np.asarray(z[::stride, ::stride], dtype=np.float32)
    grid_labels = labels[::stride, ::stride]
    grid_rgb = rgb[::stride, ::stride, :]
    valid = np.isfinite(grid_z) & (grid_z > 0) & (grid_labels < 11) & (grid_labels != 9)
    ys, xs = np.nonzero(valid)
    u = xs.astype(np.float32) * stride + 0.5
    v = ys.astype(np.float32) * stride + 0.5
    zz = grid_z[valid]
    fx, fy, cx, cy = [float(intr[k]) for k in ('fx','fy','cx','cy')]
    if not (fx > 0 and fy > 0):
        raise RuntimeError('Invalid predicted intrinsics')
    if intr['is_normalized']:
        xx = ((u/w - cx)/fx)*zz
        yy = ((v/h - cy)/fy)*zz
    else:
        xx = ((u - cx)/fx)*zz
        yy = ((v - cy)/fy)*zz
    orig = grid_rgb[valid]
    col = COLORS[grid_labels[valid]]
    # Native PLY RGB fields contain SEMANTIC colors for direct visualization.
    # Original RGB is preserved in separate properties on the same points.
    ply_dtype = np.dtype([
        ('x','<f4'),('y','<f4'),('z','<f4'),
        ('red','u1'),('green','u1'),('blue','u1'),
        ('class_id','u1'),('orig_red','u1'),('orig_green','u1'),('orig_blue','u1'),
    ])
    cloud = np.empty(len(zz), dtype=ply_dtype)
    for key, arr in [('x',xx),('y',yy),('z',zz)]:
        cloud[key] = arr
    for idx, key in enumerate(('red','green','blue')):
        cloud[key] = col[:,idx]
    cloud['class_id'] = grid_labels[valid]
    for idx,key in enumerate(('orig_red','orig_green','orig_blue')):
        cloud[key] = orig[:,idx]
    header = (f'ply\nformat binary_little_endian 1.0\n'
              f'comment XYZ camera coordinates: X right Y down Z forward\n'
              f'comment Metric depths are model predictions, not calibrated\n'
              f'comment red/green/blue represent 11-class semantic colors\n'
              f'comment orig_red/orig_green/orig_blue preserve source RGB\n'
              f'element vertex {len(cloud)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'property uchar class_id\n'
              'property uchar orig_red\nproperty uchar orig_green\nproperty uchar orig_blue\n'
              'end_header\n')
    with path.open('wb') as f:
        f.write(header.encode('ascii'))
        cloud.tofile(f)
    return len(cloud)


def make_overview(rows):
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    thumb_w, thumb_h, bar = 350, 235, 28
    sheet = Image.new('RGB', (thumb_w*4, (thumb_h+bar)*len(rows)+44), (30,30,30))
    draw = ImageDraw.Draw(sheet)
    for j, title in enumerate(('Original RGB', 'EoMT 11-class', 'MoGe2 depth (per-image scale)', 'Semantic overlay')):
        draw.text((j*thumb_w+8, 10), title, fill='white')
    for i, rec in enumerate(rows):
        p = OUT / f"{rec['id']}.npz"
        with np.load(p) as data:
            z = data['depth_m']
            mask = data['semantic_id']
        bgr = cv2.imread(str(STAGED / rec['staged']), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError('Cannot read staged image for overview')
        # Resize inputs before coloring to keep overview fast and compact.
        rgb_t = cv2.cvtColor(cv2.resize(bgr,(thumb_w,thumb_h)), cv2.COLOR_BGR2RGB)
        mask_t = cv2.resize(mask,(thumb_w,thumb_h),interpolation=cv2.INTER_NEAREST)
        z_t = cv2.resize(z,(thumb_w,thumb_h),interpolation=cv2.INTER_LINEAR)
        sem_t = COLORS[mask_t]
        valid = np.isfinite(z_t) & (z_t>0)
        if valid.any():
            lo,hi = np.percentile(z_t[valid],[2,98])
            norm = np.uint8(np.clip((z_t-lo)/(hi-lo+1e-6)*255,0,255))
        else:
            lo=hi=float('nan')
            norm = np.zeros(z_t.shape,dtype=np.uint8)
        depth_vis = cv2.cvtColor(cv2.applyColorMap(norm,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        depth_vis[~valid] = 0
        overlay = (0.55*rgb_t.astype(np.float32)+0.45*sem_t.astype(np.float32)).astype(np.uint8)
        for j, arr in enumerate((rgb_t,sem_t,depth_vis,overlay)):
            sheet.paste(Image.fromarray(arr), (j*thumb_w,44+i*(thumb_h+bar)+bar))
        draw.text((8,44+i*(thumb_h+bar)+5),f"{rec['id']} | {Path(rec['image']).name}",fill='white')
        draw.text((2*thumb_w+8,44+i*(thumb_h+bar)+5), f'{lo:.1f}–{hi:.1f} m (p02–p98)',fill='white')
    sheet.save(OUT/'overview.jpg',quality=88,subsampling=1)


def fuse():
    import cv2
    selected = read_manifest()
    report = []
    for rec in selected:
        final_npz = OUT/f"{rec['id']}.npz"
        final_ply = OUT/f"{rec['id']}_semantic.ply"
        name = Path(rec['staged']).stem
        if final_npz.exists() and final_ply.exists():
            print(f"[SKIP] Existing completed pair: {rec['id']}",flush=True)
        else:
            depth_path = MOGE_WORK/f'{name}_depth.npy'
            meta_path = MOGE_WORK/f'{name}_meta.json'
            labels_path = EOMT_WORK/f"{rec['id']}.npy"
            for path in (depth_path,meta_path,labels_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            depth = np.load(depth_path,mmap_mode='r')
            labels = np.load(labels_path,mmap_mode='r')
            meta = json.loads(meta_path.read_text())
            intr = meta['intrinsics']
            bgr = cv2.imread(str(STAGED/rec['staged']),cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(STAGED/rec['staged'])
            h,w = bgr.shape[:2]
            if depth.shape != (h,w) or labels.shape != (h,w):
                raise RuntimeError(f"Geometry/mask shape mismatch for {rec['id']}")
            rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            # Keep full-resolution float32 depth and class IDs losslessly compressed.
            np.savez_compressed(final_npz,depth_m=np.asarray(depth),semantic_id=np.asarray(labels),
                                intrinsics=np.array([[intr['fx'],0,intr['cx']],
                                                     [0,intr['fy'],intr['cy']],[0,0,1]],dtype=np.float32),
                                is_normalized=np.array(bool(intr['is_normalized'])),
                                class_names=np.array(CLASSES))
            npoints = export_semantic_ply(final_ply,rgb,depth,labels,intr)
            print(f"[FUSED] {rec['id']} -> {npoints:,} points",flush=True)
        with np.load(final_npz) as data:
            z = data['depth_m'][::STRIDE,::STRIDE]
            ids = data['semantic_id'][::STRIDE,::STRIDE]
        valid = np.isfinite(z) & (z>0)
        report.append({
            'id':rec['id'], 'dataset':rec['dataset'],'source_image':rec['image'],
            'depth_median':round(float(np.median(z[valid])),3) if valid.any() else '',
            'depth_p05':round(float(np.percentile(z[valid],5)),3) if valid.any() else '',
            'depth_p95':round(float(np.percentile(z[valid],95)),3) if valid.any() else '',
            'valid_depth_percent':round(100*float(valid.mean()),2),
            'ply_points':int((valid & (ids<11) & (ids!=9)).sum()),
            'dominant_semantic_class':CLASSES[int(np.bincount(ids.ravel(),minlength=11)[:11].argmax())],
        })
    # Save overview and final summary only after all twelve have been fused.
    make_overview(selected)
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    shutil.rmtree(WORK)
    print(f'ALL COMPLETE: {len(selected)} fused test images | output: {OUT}',flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('prepare','eomt','moge','fuse'))
    args=p.parse_args()
    globals()[args.stage]()


if __name__ == '__main__':
    main()
