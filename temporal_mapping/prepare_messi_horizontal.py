#!/usr/bin/env python3
"""Plan horizontal MESSI inference; no model execution or original-file changes."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image
import fusion_batch as batch

SPECS = (
    ('agamim_a30', 'Train_and_Val/Train and Val', 'Agamim/Path/A/30', 40),
    ('ha_medinah_60', 'Test/Test', 'Ha-Medinah Square/Path/60', 52),
    ('iryamim_100', 'Test/Test', 'IrYamim/Path/100', 20),
)
POSE = ('ImageName', 'FlightYaw_deg', 'FlightPitch_deg', 'FlightRoll_deg',
        'GimbalYaw_deg', 'GimbalPitch_deg', 'GimbalRoll_deg', 'lat', 'long',
        'alt', 'abs_alt', 'rel_alt')
FIELDS = ['id', 'dataset', 'image', 'mask', 'archive', 'staged', 'group',
          'video', 'source_frame', 'reuse']


def timestamp(path):
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(34665)
        raw = sub.get(36867) or exif.get(36867)
        fraction = sub.get(37521) or exif.get(37521)
        if not raw:
            raw = exif.get(306)
            fraction = sub.get(37520) or exif.get(37520)
        if not raw:
            raise ValueError(f'Missing EXIF capture/date timestamp: {path.name}')
        t = datetime.strptime(str(raw).strip('\x00 '), '%Y:%m:%d %H:%M:%S')
        if fraction is not None:
            digits = str(fraction).strip('\x00 ')
            if digits.isdigit():
                t = t.replace(microsecond=int((digits+'000000')[:6]))
        return t


def build(spec, lookup):
    name, partition, suffix, expected = spec
    base = batch.DATA / 'MESSI' / partition
    images = base / 'images' / suffix
    telemetry = base / '6DOF' / suffix / '6DOF.csv'
    run = batch.BASE / 'outputs' / ('messi_temporal_' + name)
    if run.exists():
        raise FileExistsError(f'Will not overwrite {run}')
    paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
    if len(paths) != expected or len({p.stem for p in paths}) != expected:
        raise ValueError(f'{name}: expected {expected} unique image stems, got {len(paths)}')
    with telemetry.open(newline='') as f:
        reader = csv.DictReader(f)
        if not set(POSE).issubset(reader.fieldnames or []):
            raise ValueError(f'{name}: missing 6DOF columns')
        raw = list(reader)
    poses = {r['ImageName'].strip(): r for r in raw}
    if len(raw) != expected or len(poses) != expected or set(poses) != {p.stem for p in paths}:
        raise ValueError(f'{name}: image/telemetry mismatch: missing={sorted({p.stem for p in paths}-set(poses))}, extra={sorted(set(poses)-{p.stem for p in paths})}')
    for stem, r in poses.items():
        for k in POSE[1:]:
            try:
                valid = math.isfinite(float(r[k]))
            except (ValueError, TypeError):
                valid = False
            if not valid:
                raise ValueError(f'{name}: invalid {k} for {stem}')
    ordered = sorted((timestamp(p), p) for p in paths)
    times = [(t-ordered[0][0]).total_seconds() for t, _ in ordered]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f'{name}: duplicate EXIF timestamps; inspect source timing before proceeding')
    records, sequence, provenance = [], [], []
    for i, ((t, path), seconds) in enumerate(zip(ordered, times), 1):
        rel = path.relative_to(batch.DATA).as_posix()
        hits = lookup.get(path.resolve(), [])
        splits = sorted({s for s, _ in hits})
        split = '+'.join(splits) if splits else 'not_in_frozen_manifest'
        # Match the deterministic MESSI ID convention in fusion_batch.select.
        image = hits[0][1]['image'] if hits else rel
        ident = 'messi_' + re.sub(r'[^A-Za-z0-9_-]', '_', path.stem) + '_' + hashlib.sha256(image.encode()).hexdigest()[:12]
        records.append(dict(id=ident,dataset='messi',image=image,
            mask=hits[0][1].get('mask','') if hits else '',archive='',
            staged=ident+path.suffix.lower(),group=name,video='',source_frame=i,
            reuse='',telemetry={},split=split))
        pose = {k:poses[path.stem][k] for k in POSE}
        pose['ImageName'] = path.stem
        sequence.append(dict(frame=i,sample_id=ident,image_path=str(path),time_s=seconds,**pose))
        provenance.append(dict(frame=i,sample_id=ident,image_path=rel,segmentation_split=split))
    if len({r['id'] for r in records}) != expected:
        raise ValueError(f'{name}: duplicate prediction ID')
    cfg = dict(base=str(batch.BASE),data_root=str(batch.DATA),chunk_size=128,
               max_off_nadir=5.,assume_nadir=False,split='mixed_or_unassigned',records=records)
    return run, cfg, sequence, provenance, times


def main():
    manifest = json.loads((batch.DATA/'unified/v1/manifests/messi.json').read_text())
    lookup = defaultdict(list)
    for split in ('train','val','test'):
        for row in manifest[split]:
            lookup[(batch.DATA / row['image']).resolve()].append((split,row))
    # Validate every sequence before writing any plans.
    plans, errors = [], []
    for spec in SPECS:
        try:
            plans.append(build(spec,lookup))
        except Exception as exc:
            errors.append(f'{spec[0]}: {exc}')
    if errors:
        raise RuntimeError('Preflight failed; no plans written:\n'+'\n'.join(errors))
    for run,cfg,seq,prov,times in plans:
        run.mkdir(parents=True,exist_ok=False)
        batch.atomic_json(run/'plan.json',cfg)
        batch.write_csv(run/'manifest.csv',cfg['records'],FIELDS)
        batch.write_csv(run/'sequence.csv',seq,list(seq[0]))
        batch.write_csv(run/'split_provenance.csv',prov,list(prov[0]))
        intervals = sorted(b-a for a,b in zip(times,times[1:]))
        n = len(intervals)
        median = (intervals[(n-1)//2]+intervals[n//2])/2
        print(f'{run.name}: {len(seq)} frames | duration={times[-1]:.3f}s | median interval={median:.3f}s | split={dict(Counter(r["segmentation_split"] for r in prov))}')
    print('PLAN COMPLETE: 3 sequences, 112 images; no inference submitted.')

if __name__ == '__main__':
    main()
