import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import messi_full_test as m
import fusion_batch as batch

from PIL import Image
import numpy as np

RUN = batch.BASE / "outputs/messi_temporal_100_0036"

DATA = Path(
    "/scratch/user/nitaishah/SemanticDrone/MESSI/"
    "Train_and_Val/Train and Val"
)

IMG = DATA / "images/Agamim/Descend/100_0036"
POSE = DATA / "6DOF/Agamim/Descend/100_0036/6DOF.csv"

WORK = RUN / "chunks/0000"

p = argparse.ArgumentParser()
p.add_argument("--stage", required=True,
               choices=["plan", "eomt", "moge", "fuse"])
a = p.parse_args()
a.run_dir = RUN
a.workers = 4
a.chunk = 0


if a.stage == "plan":

    RUN.mkdir(parents=True, exist_ok=False)

    # Select records using the existing validation manifest.
    batch.old_fusion_lookup = lambda base: {}

    selection = argparse.Namespace(
        run_dir=RUN / "_selection",
        base=batch.BASE,
        data_root=batch.DATA,
        datasets=["messi"],
        split="val",
        videos=None,
        image_dir=None,
        chunk_size=10000,
        max_off_nadir=5.,
        assume_nadir=False,
        chunk=0
    )

    batch.plan(selection)

    c = json.loads(
        (selection.run_dir / "plan.json").read_text()
    )

    rows = [
        r for r in c["records"]
        if Path(r["image"]).parent.as_posix().endswith(
            "Agamim/Descend/100_0036"
        )
    ]

    rows.sort(key=lambda r: Path(r["image"]).stem)

    assert len(rows) == 125, len(rows)
    assert len({r["id"] for r in rows}) == 125
    assert not any(r["reuse"] for r in rows)

    c["records"] = rows

    batch.atomic_json(RUN / "plan.json", c)

    # Reuse the existing staging function.
    selection.run_dir = RUN

    (RUN / "fused").mkdir(exist_ok=True)

    batch.prepare(selection, c, rows, WORK)

    # Save synchronized image, telemetry and timestamp records.
    with POSE.open() as f:
        poses = {
            r["ImageName"]: r for r in csv.DictReader(f)
        }

    records = []
    t0 = None

    for i, r in enumerate(rows):

        path = Path(c["data_root"]) / r["image"]

        assert path.is_file(), path
        assert path.parent.resolve() == IMG.resolve()
        assert path.stem in poses

        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(34665)
            ts = sub.get(36867) or exif.get(306)

        assert ts, path

        t = datetime.strptime(ts, "%Y:%m:%d %H:%M:%S")

        if t0 is None:
            t0 = t

        records.append({
            "frame": i + 1,
            "sample_id": r["id"],
            "image_path": str(path),
            "time_s": (t - t0).total_seconds(),
            **poses[path.stem]
        })

    times = np.array([r["time_s"] for r in records])

    assert np.all(np.diff(times) > 0)

    with (RUN / "sequence.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    print("Images:", len(records))
    print("Duration:", times[-1], "seconds")
    print("Median interval:", np.median(np.diff(times)))
    print("PLAN COMPLETE")


else:

    c = json.loads((RUN / "plan.json").read_text())
    rows = c["records"]

    assert len(rows) == 125

    if a.stage == "eomt":
        m.eomt(a, rows)

    elif a.stage == "moge":
        m.moge(a, rows)

    elif a.stage == "fuse":

        for i, r in enumerate(rows, 1):

            ident = r["id"]

            batch.fuse(a, c, [r], WORK)

            out = RUN / "fused" / f"{ident}.npz"

            assert out.is_file(), out

            with np.load(out, allow_pickle=False) as f:
                assert {
                    "depth_m", "semantic_id",
                    "intrinsics", "is_normalized"
                }.issubset(f.files)

            print(f"Fused {i}/{len(rows)}: {ident}", flush=True)

        print("ALL 125 FRAMES FUSED")
