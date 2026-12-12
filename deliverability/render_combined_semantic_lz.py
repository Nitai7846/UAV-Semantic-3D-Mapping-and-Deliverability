#!/usr/bin/env python3
import argparse
import csv
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import fuse_temporal_voxels as fusion

BASE = fusion.BASE
DATA = fusion.DATA
NAMES = fusion.NAMES
COLORS = fusion.COLORS
STATIC = fusion.STATIC


def text(img, s, xy, scale=.5, color=(225,225,225)):
    cv2.putText(
        img, s, xy, cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, 1, cv2.LINE_AA
    )


def world_to_image(points, T, K, norm, shape):
    h, w = shape
    cam = (points - T[:3, 3]) @ T[:3, :3]
    z = cam[:, 2]

    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * cam[:, 0] / z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / z + K[1, 2]

    if norm:
        u = u * w - 0.5
        v = v * h - 0.5

    uv = np.column_stack([u, v])

    ok = (
        np.isfinite(uv).all(axis=1)
        & np.isfinite(z)
        & (z > 1e-6)
        & (uv[:, 0] >= 0) & (uv[:, 0] < w)
        & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    )
    return uv, ok


def dynamic_voxels(xyz, labels, size):
    if len(xyz) == 0:
        return (
            np.empty((0, 3), np.int64),
            np.empty((0,), np.int64)
        )

    keys, inv = np.unique(
        np.floor(xyz / size).astype(np.int64),
        axis=0,
        return_inverse=True
    )

    # labels are only 0/1/2 here
    votes = np.zeros((len(keys), 3), np.int32)
    np.add.at(votes, (inv, labels.astype(np.int64)), 1)
    maj = votes.argmax(axis=1)
    return keys, maj


def simple_status(row):
    raw = row["status"].strip()
    conflict = float(row.get("csf_conflict_pct", 0.0))

    if raw == "BLOCKED":
        return "BLOCKED"
    if raw == "NO DETECTION" and conflict <= 0.0:
        return "SUITABLE"
    return "UNCERTAIN"


def status_rgb(status):
    if status == "SUITABLE":
        return np.array([48, 201, 107], np.uint8)   # green
    if status == "UNCERTAIN":
        return np.array([227, 179, 65], np.uint8)   # yellow
    return np.array([235, 70, 70], np.uint8)        # red


def status_bgr(status):
    c = status_rgb(status)
    return int(c[2]), int(c[1]), int(c[0])


def ring_points(row, radius, n=220):
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)

    east = float(row["east"])
    north = float(row["north"])
    up = float(row["up"])
    a = float(row["plane_a"])
    b = float(row["plane_b"])

    z = up + a * x + b * y

    return np.column_stack([
        east + x,
        north + y,
        z
    ])


def make_ring_voxels(rows, size, radius=1.5, buffer=0.5):
    if not rows:
        return (
            np.empty((0, 3), np.int64),
            np.empty((0, 3), np.uint8)
        )

    # keep last color if keys overlap
    ring_map = {}

    for row in rows:
        s = simple_status(row)
        color = status_rgb(s)

        for r in [radius, radius + buffer]:
            pts = ring_points(row, r, n=260)
            keys = np.floor(pts / size).astype(np.int64)
            for k in keys:
                ring_map[tuple(k.tolist())] = color

        # small center marker
        c = np.array([[float(row["east"]), float(row["north"]), float(row["up"])]])
        ckeys = np.floor(c / size).astype(np.int64)
        ring_map[tuple(ckeys[0].tolist())] = color

    keys = np.array(list(ring_map.keys()), dtype=np.int64)
    colors = np.array(list(ring_map.values()), dtype=np.uint8)
    return keys, colors


def draw_rgb_rings(img, rows, T, K, norm, shape, radius=1.5, buffer=0.5):
    h, w = shape
    H, W = img.shape[:2]

    def draw_poly(points, color, thickness):
        uv, ok = world_to_image(points, T, K, norm, (h, w))
        uv = np.column_stack([
            (uv[:, 0] + 0.5) * W / w - 0.5,
            (uv[:, 1] + 0.5) * H / h - 0.5
        ])

        for i in range(len(uv)):
            j = (i + 1) % len(uv)
            if ok[i] and ok[j]:
                p1 = tuple(np.rint(uv[i]).astype(int))
                p2 = tuple(np.rint(uv[j]).astype(int))
                vis, p1, p2 = cv2.clipLine((0, 0, W, H), p1, p2)
                if vis:
                    cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

    for row in rows:
        s = simple_status(row)
        color = status_bgr(s)

        draw_poly(ring_points(row, radius, 181), color, 2)
        draw_poly(ring_points(row, radius + buffer, 181), color, 1)

        center = np.array([[float(row["east"]), float(row["north"]), float(row["up"])]])
        uv, ok = world_to_image(center, T, K, norm, (h, w))
        if ok[0]:
            x = int(round((uv[0, 0] + 0.5) * W / w - 0.5))
            y = int(round((uv[0, 1] + 0.5) * H / h - 0.5))
            label = f"#{int(float(row['rank']))} {s}"
            x = max(5, min(W - 180, x))
            y = max(20, min(H - 5, y))
            text(img, label, (x, y), .48, color)


def load_candidates(path):
    by_frame = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            by_frame[int(float(row["frame"]))].append(row)

    for k in by_frame:
        by_frame[k].sort(key=lambda r: int(float(r["rank"])))
    return by_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--render-every", type=int, default=5)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--radius", type=float, default=1.5)
    p.add_argument("--buffer", type=float, default=0.5)
    a = p.parse_args()

    cv2.setNumThreads(2)

    root = BASE / "outputs/temporal_mapping" / a.video
    run = BASE / "outputs/seeandsay_full_test"
    folder = root / "voxel_fusion_v1_020m"
    v3 = folder / "temporal_deliverability_v3"

    cand_path = v3 / "temporal_candidates.csv"
    if not cand_path.exists():
        raise FileNotFoundError(cand_path)

    candidates = load_candidates(cand_path)

    with np.load(folder / "fused_voxel_map.npz") as d:
        size = float(d["voxel_size_m"])
        supported = d["frame_count"] >= 3
        refkeys = d["voxel_keys"][supported]
        refids = d["frame_ids"]

    with np.load(root / "camera_poses_scaled.npz") as d:
        ids = d["frame_ids"]
        times = d["timestamps"]
        poses = d["T_wc"]
        scales = d["depth_scale"]

    assert np.array_equal(ids, refids)

    with (run / "manifest.csv").open() as f:
        rows = {
            int(r["source_frame"]): r
            for r in csv.DictReader(f)
            if r["video"] == a.video
        }

    assert set(rows) == set(map(int, ids))

    archives = {rows[int(i)]["archive"] for i in ids}
    assert len(archives) == 1
    archive = DATA / next(iter(archives))

    out = folder / "combined_semantic_lz_v1"
    out.mkdir(exist_ok=False)

    m = fusion.Map(size, 250000)
    view = fusion.View(refkeys, size, poses[:, :3, 3])

    writer = cv2.VideoWriter(
        str(out / "combined_semantic_lz.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        a.fps,
        (1680, 720)
    )
    assert writer.isOpened()

    rendered = 0
    last = None

    try:
        with tarfile.open(archive, "r:*") as tf, \
             (out / "combined_metrics.csv").open("w") as mf:

            metrics = csv.writer(mf)
            metrics.writerow([
                "frame", "time_s", "static_voxels",
                "person_voxels", "animal_voxels", "vehicle_voxels",
                "num_candidates", "num_suitable", "num_uncertain", "num_blocked"
            ])

            wanted = {
                rows[int(i)]["image"].lstrip("./")
                for i in ids
            }

            members = {}
            for member in tf:
                key = "/".join(member.name.lstrip("./").split("/")[-2:])
                if member.isfile() and key in wanted:
                    members[key] = member
            assert set(members) == wanted

            for j, fid in enumerate(ids):
                fid = int(fid)
                row = rows[fid]

                key = row["image"].lstrip("./")
                raw = tf.extractfile(members[key]).read()
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

                with np.load(run / "fused" / (row["id"] + ".npz")) as d:
                    depth = np.asarray(d["depth_m"])
                    sem = np.asarray(d["semantic_id"])
                    K = np.asarray(d["intrinsics"])
                    norm = bool(np.asarray(d["is_normalized"]).item())

                h, w = depth.shape
                assert bgr.shape[:2] == sem.shape == depth.shape

                # update static map exactly like original fusion
                stride = 8
                v, u = np.mgrid[0:h:stride, 0:w:stride]
                z = depth[::stride, ::stride]
                labels = sem[::stride, ::stride]

                good = np.isfinite(z) & (z > 0)
                static = good & np.isin(labels, STATIC)

                uu = u[static].astype(np.float64)
                vv = v[static].astype(np.float64)
                zz = z[static].astype(np.float64) * scales[j]

                if norm:
                    uu = (uu + 0.5) / w
                    vv = (vv + 0.5) / h

                p = np.column_stack([
                    (uu - K[0, 2]) * zz / K[0, 0],
                    (vv - K[1, 2]) * zz / K[1, 1],
                    zz
                ])

                xyz = p @ poses[j][:3, :3].T + poses[j][:3, 3]
                rgb = bgr[::stride, ::stride][static][:, ::-1]
                m.update(xyz, labels[static].astype(np.int64), rgb, fid)

                if j % a.render_every != 0 and j != len(ids) - 1:
                    continue

                # supported static geometry
                if m.cells:
                    state = m.arrays()
                    keep = state["frame_count"] >= 3
                    skeys = state["voxel_keys"][keep]
                    slabels = state["semantic_id"][keep]
                else:
                    skeys = np.empty((0, 3), np.int64)
                    slabels = np.empty((0,), np.int64)

                # current dynamic geometry only
                dynamic = (
                    np.isin(sem, [0, 1, 2])
                    & np.isfinite(depth)
                    & (depth > 0)
                )

                dv, du = np.nonzero(dynamic)
                dz = depth[dv, du].astype(np.float64) * scales[j]

                uu = du.astype(np.float64)
                vv = dv.astype(np.float64)
                if norm:
                    uu = (uu + 0.5) / w
                    vv = (vv + 0.5) / h

                p = np.column_stack([
                    (uu - K[0, 2]) * dz / K[0, 0],
                    (vv - K[1, 2]) * dz / K[1, 1],
                    dz
                ])
                dxyz = p @ poses[j][:3, :3].T + poses[j][:3, 3]
                dkeys, dlabels = dynamic_voxels(dxyz, sem[dv, du], size)

                # candidates for this rendered frame
                frame_rows = candidates.get(fid, [])
                rkeys, rcolors = make_ring_voxels(
                    frame_rows, size, radius=a.radius, buffer=a.buffer
                )

                # hide static voxels that collide with dynamic / ring overlay
                occupied = set()
                for k in dkeys:
                    occupied.add(tuple(k.tolist()))
                for k in rkeys:
                    occupied.add(tuple(k.tolist()))

                if len(skeys):
                    visible = np.fromiter(
                        (tuple(k.tolist()) not in occupied for k in skeys),
                        bool, count=len(skeys)
                    )
                    skeys_vis = skeys[visible]
                    scolors_vis = COLORS[slabels[visible]]
                else:
                    skeys_vis = skeys
                    scolors_vis = np.empty((0, 3), np.uint8)

                dcolors = COLORS[dlabels]

                display_keys = np.concatenate([skeys_vis, dkeys, rkeys], axis=0)
                display_colors = np.concatenate([scolors_vis, dcolors, rcolors], axis=0)

                panel = view.draw(
                    display_keys,
                    display_colors,
                    poses[j][:3, 3],
                    poses[:j+1][:, :3, 3],
                    title="COMBINED SEMANTIC MAP + LANDING ZONES"
                )

                canvas = np.full((720, 1680, 3), (24, 23, 22), np.uint8)

                rgb_panel = cv2.resize(
                    bgr, (720, 405),
                    interpolation=cv2.INTER_AREA
                )
                draw_rgb_rings(
                    rgb_panel, frame_rows, poses[j], K, norm, (h, w),
                    radius=a.radius, buffer=a.buffer
                )

                canvas[100:505, :720] = rgb_panel
                canvas[:, 720:] = panel

                dyn_counts = [int((dlabels == i).sum()) for i in range(3)]

                simple = [simple_status(r) for r in frame_rows]
                n_s = sum(s == "SUITABLE" for s in simple)
                n_u = sum(s == "UNCERTAIN" for s in simple)
                n_b = sum(s == "BLOCKED" for s in simple)

                text(canvas, f"{a.video} | Frame {fid}", (20, 35), .75)
                text(canvas, f"Source time: {times[j]:.1f}s | Frame {j+1}/{len(ids)}", (20, 65))
                text(canvas, f"Persistent static voxels: {len(skeys):,}", (20, 535))
                text(canvas, f"Dynamic voxels | Person: {dyn_counts[0]} | Animal: {dyn_counts[1]} | Vehicle: {dyn_counts[2]}", (20, 560), .48)
                text(canvas, f"Landing zones | Suitable: {n_s} | Uncertain: {n_u} | Blocked: {n_b}", (20, 585), .48)

                # semantic legend
                classes = [0,1,2,3,4,5,6,7,8,10]
                for k, cls in enumerate(classes):
                    x = 20 + (k % 3) * 230
                    y = 612 + (k // 3) * 24
                    cv2.rectangle(
                        canvas, (x, y - 12), (x + 13, y + 1),
                        tuple(map(int, COLORS[cls, ::-1])), -1
                    )
                    text(canvas, NAMES[cls], (x + 22, y), .42)

                # landing zone legend
                lx = 520
                ly = 612
                for i, (name, color) in enumerate([
                    ("SUITABLE", status_bgr("SUITABLE")),
                    ("UNCERTAIN", status_bgr("UNCERTAIN")),
                    ("BLOCKED", status_bgr("BLOCKED"))
                ]):
                    yy = ly + i * 24
                    cv2.rectangle(canvas, (lx, yy - 12), (lx + 13, yy + 1), color, -1)
                    text(canvas, name, (lx + 22, yy), .42)

                # candidate summary
                base_y = 100
                for idx, row in enumerate(frame_rows[:5]):
                    s = simple_status(row)
                    score = float(row["static_score"])
                    rank = int(float(row["rank"]))
                    clr = tuple(map(int, status_bgr(s)))
                    text(canvas, f"#{rank} {s} | score {score:.1f}", (20, base_y + idx * 24), .46, clr)

                writer.write(canvas)
                last = canvas
                rendered += 1

                metrics.writerow([
                    fid, times[j], len(skeys),
                    dyn_counts[0], dyn_counts[1], dyn_counts[2],
                    len(frame_rows), n_s, n_u, n_b
                ])

                if rendered % 20 == 0:
                    print(
                        f"{a.video}: {j+1}/{len(ids)} | renders={rendered} | "
                        f"static={len(skeys)} | dynamic={len(dkeys)} | candidates={len(frame_rows)}",
                        flush=True
                    )

    finally:
        writer.release()

    if last is not None:
        cv2.imwrite(str(out / "final_frame.png"), last)

    summary = {
        "video": a.video,
        "source_frames": int(len(ids)),
        "rendered_frames": int(rendered),
        "voxel_size_m": float(size),
        "static_stride": 8,
        "candidate_source": str(cand_path),
        "status_mapping": {
            "BLOCKED": "BLOCKED",
            "NO DETECTION + no conflict": "SUITABLE",
            "UNCONFIRMED": "UNCERTAIN",
            "NO DETECTION + conflict": "UNCERTAIN"
        }
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Saved to:", out)


if __name__ == "__main__":
    main()
