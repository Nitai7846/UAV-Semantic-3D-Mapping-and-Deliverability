#!/usr/bin/env python3
"""Shared direct-JPEG MESSI sequence adapter, preserving source frame IDs."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import fuse_temporal_voxels as fusion
from messi_sequence_io import read_bgr
from render_combined_semantic_lz import draw_rgb_rings


def load_inputs(base, video):
    if not video.startswith('messi_') or Path(video).name != video:
        raise ValueError('Use --video messi_<sequence_id>')
    run = base / 'outputs' / ('messi_temporal_' + video.removeprefix('messi_'))
    root = base / 'outputs/temporal_mapping' / video
    folder = root / 'voxel_fusion_v1_050m'
    with np.load(root / 'camera_poses_scaled.npz', allow_pickle=False) as d:
        ids, times, poses, scales = (d[k] for k in ('frame_ids','timestamps','T_wc','depth_scale'))
    n = len(ids)
    assert n > 0 and ids.shape == times.shape == scales.shape == (n,) and poses.shape == (n,4,4)
    assert np.all(np.diff(ids)>0) and np.all(np.diff(times)>0)
    assert np.isfinite(poses).all() and np.isfinite(times).all() and np.isfinite(scales).all() and np.all(scales>0)
    assert np.allclose(poses[:,3,:], [0,0,0,1])
    R = poses[:,:3,:3]
    assert np.allclose(R.transpose(0,2,1) @ R, np.eye(3), atol=1e-6) and np.allclose(np.linalg.det(R),1)
    with np.load(folder / 'fused_voxel_map.npz', allow_pickle=False) as d:
        size = float(d['voxel_size_m'])
        assert np.isclose(size, .5)
        assert np.array_equal(ids, d['frame_ids'])
        assert np.allclose(times,d['timestamps']) and np.allclose(poses,d['T_wc']) and np.allclose(scales,d['depth_scale'])
        assert list(map(str,d['class_names'])) == fusion.NAMES
        refkeys = d['voxel_keys'][d['frame_count']>=3]
    assert len(refkeys)>0
    config = json.loads((folder/'summary.json').read_text())
    assert config['stride']==16 and config['min_display_frames']==3
    with (run/'sequence.csv').open() as f:
        records = list(csv.DictReader(f))
    assert len(records)==n
    assert [int(r['frame']) for r in records] == list(ids)
    assert np.allclose([float(r['time_s']) for r in records], times)
    assert len({r['sample_id'] for r in records})==n
    rows = {int(r['frame']):r for r in records}
    return root,run,folder,size,refkeys,ids,times,poses,scales,rows


def letterbox_rings(bgr, rows, T, K, norm, shape, radius=1.5, buffer=.5):
    h,w = bgr.shape[:2]
    assert shape == (h,w)
    ratio = min(720/w,405/h)
    nw,nh = round(w*ratio),round(h*ratio)
    small = cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_AREA)
    draw_rgb_rings(small,rows,T,K,norm,shape,radius=radius,buffer=buffer)
    canvas = np.full((405,720,3),(24,23,22),np.uint8)
    x,y = (720-nw)//2,(405-nh)//2
    canvas[y:y+nh,x:x+nw] = small
    return canvas


def preflight(video):
    root,run,folder,size,refkeys,ids,times,poses,scales,rows = load_inputs(fusion.BASE,video)
    for fid in ids:
        row = rows[int(fid)]
        bgr = read_bgr(row)
        path = run/'fused'/(row['sample_id']+'.npz')
        with np.load(path,allow_pickle=False) as d:
            depth,sem,K = d['depth_m'],d['semantic_id'],d['intrinsics']
            assert depth.ndim==2 and bgr.shape[:2]==depth.shape==sem.shape, path
            assert K.shape==(3,3) and np.isfinite(K).all() and min(K[0,0],K[1,1])>0, path
            assert list(map(str,d['class_names']))==fusion.NAMES, path
            assert np.asarray(d['is_normalized']).size==1, path
    print('PREFLIGHT OK:',video,'frames=',len(ids),'voxel_m=',size,'supported_voxels=',len(refkeys))
    if len(times)>1:
        print('Source cadence median/min/max seconds:',np.median(np.diff(times)),np.min(np.diff(times)),np.max(np.diff(times)))
    print('Scale min/max:',float(scales.min()),float(scales.max()))
    print('Existing map:',folder)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--video',required=True)
    preflight(p.parse_args().video)
