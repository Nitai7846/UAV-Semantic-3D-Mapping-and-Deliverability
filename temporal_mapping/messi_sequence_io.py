
import csv
import cv2
import numpy as np

def read_sequence(run, ids, times):
    with (run / "sequence.csv").open() as f:
        records = list(csv.DictReader(f))

    assert len(records) == len(ids) == 125
    assert [int(r["frame"]) for r in records] == list(ids)
    assert np.allclose(
        [float(r["time_s"]) for r in records], times
    )

    return {int(r["frame"]): r for r in records}

def read_bgr(row):
    bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(row["image_path"])
    return bgr

def thumbnail(bgr):
    h, w = bgr.shape[:2]
    ratio = min(720/w, 405/h)
    nw, nh = round(w*ratio), round(h*ratio)
    small = cv2.resize(bgr, (nw,nh),
                       interpolation=cv2.INTER_AREA)
    canvas = np.full((405,720,3), (24,23,22), np.uint8)
    x, y = (720-nw)//2, (405-nh)//2
    canvas[y:y+nh,x:x+nw] = small
    return canvas
