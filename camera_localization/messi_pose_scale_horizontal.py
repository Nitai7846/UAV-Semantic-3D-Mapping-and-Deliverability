import argparse
import sys
import csv
import cv2
import numpy as np
from pathlib import Path

import optimize_scales as opt

BASE = opt.BASE
EXPECTED = {"agamim_a30": 40, "ha_medinah_60": 52, "iryamim_100": 20}
p = argparse.ArgumentParser(description="Horizontal MESSI pose and scale optimization")
p.add_argument("--sequence", required=True, choices=EXPECTED)
a = p.parse_args()
RUN = BASE / "outputs" / ("messi_temporal_" + a.sequence)
OUT = BASE / "outputs/temporal_mapping" / ("messi_" + a.sequence)
if not (RUN / "FUSED_DONE").is_file():
    raise RuntimeError(f"Inference has not completed: {RUN}")
if OUT.exists():
    raise FileExistsError(OUT)

with (RUN / "sequence.csv").open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == EXPECTED[a.sequence], len(rows)
assert len({r["sample_id"] for r in rows}) == len(rows)
for i, r in enumerate(rows, 1):
    assert int(r["frame"]) == i
    assert Path(r["image_path"]).is_file(), r["image_path"]
    pred = RUN / "fused" / (r["sample_id"] + ".npz")
    assert pred.is_file(), pred
    fields = ("time_s", "lat", "long", "abs_alt", "GimbalRoll_deg", "GimbalPitch_deg", "GimbalYaw_deg")
    assert np.isfinite([float(r[k]) for k in fields]).all(), r["frame"]
cv2.setNumThreads(2)

ids = np.array([int(r["frame"]) for r in rows])
times = np.array([float(r["time_s"]) for r in rows])

assert np.all(np.diff(ids) > 0)
assert np.all(np.diff(times) > 0)

# ===== GPS TO ENU =====

lat0 = np.deg2rad(float(rows[0]["lat"]))
lon0 = np.deg2rad(float(rows[0]["long"]))
alt0 = float(rows[0]["abs_alt"])

def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

R_enu_ned = np.array([
    [0,1,0],[1,0,0],[0,0,-1]
])

R_gimbal_camera = np.array([
    [0,0,1],[1,0,0],[0,1,0]
])

poses = []

for r in rows:

    lat = np.deg2rad(float(r["lat"]))
    lon = np.deg2rad(float(r["long"]))

    t = np.array([
        6371000 * np.cos(lat0) * (lon-lon0),
        6371000 * (lat-lat0),
        float(r["abs_alt"]) - alt0
    ])

    roll, pitch, yaw = np.deg2rad([
        float(r["GimbalRoll_deg"]),
        float(r["GimbalPitch_deg"]),
        float(r["GimbalYaw_deg"])
    ])

    R = (
        R_enu_ned @ Rz(yaw) @ Ry(pitch)
        @ Rx(roll) @ R_gimbal_camera
    )

    assert np.allclose(R.T @ R, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1)

    T = np.eye(4)
    T[:3,:3] = R
    T[:3,3] = t

    poses.append(T)

T = np.array(poses)

assert np.isfinite(T).all()

OUT.mkdir(parents=True, exist_ok=False)

np.savez_compressed(
    OUT / "camera_poses_initial.npz",
    frame_ids=ids,
    timestamps=times,
    positions_enu=T[:,:3,3],
    T_wc_world_yaw=T
)

with (OUT / "camera_trajectory.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["source_frame","time_s","east","north","up"])
    for frame, ts, pose in zip(ids,times,T):
        w.writerow([frame,ts,*pose[:3,3]])

print("POSE GENERATION COMPLETE")
print("Frames:", len(ids))
print("Position minimum:", T[:,:3,3].min(axis=0))
print("Position maximum:", T[:,:3,3].max(axis=0))

# ===== MESSI FEATURE EXTRACTION =====

def extract_features(frame_ids):

    sift = cv2.SIFT_create(nfeatures=1800)
    features = {}

    for i, r in enumerate(rows):

        gray = cv2.imread(
            r["image_path"], cv2.IMREAD_GRAYSCALE
        )

        assert gray is not None, r["image_path"]

        path = RUN / "fused" / f'{r["sample_id"]}.npz'

        with np.load(path, allow_pickle=False) as f:
            z = f["depth_m"]
            sem = f["semantic_id"]
            K = f["intrinsics"]
            normalized = bool(f["is_normalized"])

        h, w = z.shape

        assert gray.shape == z.shape == sem.shape

        # Resize only for feature extraction.
        # Use original depth and intrinsics for 3D.
        ws = min(1920, w)
        hs = round(h * ws / w)

        small = cv2.resize(
            gray, (ws,hs),
            interpolation=cv2.INTER_AREA
        )

        mask = (
            np.isfinite(z) &
            (z > 0) &
            np.isin(sem, opt.STATIC)
        ).astype(np.uint8) * 255

        mask = cv2.resize(
            mask, (ws,hs),
            interpolation=cv2.INTER_NEAREST
        )

        kp, desc = sift.detectAndCompute(small,mask)

        if desc is None:
            features[i] = (
                np.empty((0,2),np.float32),
                None,
                np.empty((0,3)),
                np.empty(0)
            )
            continue

        uv = np.array([k.pt for k in kp],dtype=np.float32)

        u = (uv[:,0]+0.5)*w/ws-0.5
        v = (uv[:,1]+0.5)*h/hs-0.5

        col = np.clip(np.rint(u).astype(int),0,w-1)
        row = np.clip(np.rint(v).astype(int),0,h-1)

        d = z[row,col]
        labels = sem[row,col]

        if normalized:
            u, v = (u+0.5)/w, (v+0.5)/h

        xyz = np.column_stack((
            (u-K[0,2])*d/K[0,0],
            (v-K[1,2])*d/K[1,1],
            d
        ))

        valid = (
            np.isfinite(xyz).all(axis=1) &
            (d > 0) &
            np.isin(labels,opt.STATIC)
        )

        features[i] = (
            uv[valid], desc[valid],
            xyz[valid], labels[valid]
        )

        if (i+1)%10 == 0 or i+1 == len(rows):
            print(f"Features: {i+1}/{len(rows)}",flush=True)

    return features


# ===== PAIR SELECTION =====

def make_pairs(frame_ids):

    n = len(frame_ids)

    fit = {
        (i,i+d)
        for d in (1,2,5,10)
        for i in range(n-d)
    }

    reserved = {
        (i,i+d)
        for d in (3,7)
        for i in range(0,n-d,5)
    }

    fit -= reserved

    return (
        [(i,j,0) for i,j in sorted(fit)] +
        [(i,j,1) for i,j in sorted(reserved)]
    )


# ===== REUSE EXISTING OPTIMIZER =====

opt.OUT = OUT
opt.load_poses = lambda: (ids,times,T)
opt.extract_features = extract_features
opt.make_pairs = make_pairs

# The original optimizer was invoked without command-line options.
sys.argv = sys.argv[:1]
opt.main()
# Validate the optimizer contract before marking this sequence complete.
with np.load(OUT / "camera_poses_scaled.npz", allow_pickle=False) as f:
    assert np.array_equal(f["frame_ids"], ids)
    assert np.allclose(f["timestamps"], times)
    scales = f["depth_scale"]
    assert scales.shape == ids.shape
    assert np.isfinite(scales).all() and np.all(scales > 0)
    assert f["T_wc"].shape == (len(ids), 4, 4)
    assert np.allclose(f["T_wc"], T), "Expected fixed telemetry poses"
(OUT / "POSE_SCALE_DONE").touch()
print(f"POSE/SCALE COMPLETE: {a.sequence} | {len(ids)} frames", flush=True)
