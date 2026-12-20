"""Build the dataset from raw phone photos and split it BY BOX.

Input:
  raw/boxNN/intact/*.jpg     5 photos of the intact box
  raw/boxNN/damaged/*.jpg    5 photos of the same box after damage
                             (no damaged/ folder for boxes with defect_type=none)
  boxes.csv                  box_id,box_style,defect_type,note

Output:
  data/images/<split>/<box_id>_<state>_<k>.jpg   resized copies (max side 1024),
                                                 EXIF kept but GPS removed
  data/labels.csv                                one row per photo

Usage:
  python make_dataset.py --raw raw --boxes boxes.csv --out data --seed 42
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

try:  # iPhone HEIC photos (if the camera was not set to "Most Compatible")
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

DEFECT_TYPES = {"dent", "tear", "wet", "crushed_corner", "none"}  # none = box kept intact only
BOX_STYLES = {"brown", "colored", "printed"}  # brown cardboard / plain non-brown
SPLIT_FRACTIONS = {"test": 0.36, "val": 0.17, "train": 0.47}
IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
GPS_TAG = 0x8825        # GPS block in EXIF: removed for privacy
ORIENTATION_TAG = 0x0112


def assign_splits(boxes: pd.DataFrame, seed: int) -> dict:
    """Stratified split of BOXES (not photos) by (defect_type, box_style).

    Inside each stratum boxes are shuffled, then each box goes to the split
    that is furthest below its target fraction. All photos of a box (intact and
    damaged) therefore end up in the same split -> no leakage between splits.
    """
    rng = random.Random(seed)
    counts = {s: 0 for s in SPLIT_FRACTIONS}
    split_of = {}
    strata = defaultdict(list)
    for row in boxes.itertuples():
        strata[(row.defect_type, row.box_style)].append(row.box_id)
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        for box_id in ids:
            total = sum(counts.values()) + 1
            deficit = {s: SPLIT_FRACTIONS[s] * total - counts[s] for s in counts}
            best = max(deficit, key=lambda s: (deficit[s], s == "test"))
            split_of[box_id] = best
            counts[best] += 1
    return split_of


def save_resized(src: Path, dst: Path, max_side: int) -> str:
    """Resize, keep EXIF without GPS, return md5 of the ORIGINAL file."""
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    img = Image.open(src)
    exif = img.getexif()
    img = ImageOps.exif_transpose(img).convert("RGB")   # apply phone rotation
    img.thumbnail((max_side, max_side))
    if GPS_TAG in exif:
        del exif[GPS_TAG]
    exif[ORIENTATION_TAG] = 1                            # already rotated
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=92, exif=exif.tobytes())
    return md5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--boxes", default="boxes.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_side", type=int, default=1024)
    args = ap.parse_args()

    boxes = pd.read_csv(args.boxes, dtype=str).fillna("")
    boxes["box_id"] = boxes["box_id"].str.strip()
    bad_type = set(boxes.defect_type) - DEFECT_TYPES
    bad_style = set(boxes.box_style) - BOX_STYLES
    assert not bad_type, f"unknown defect_type: {bad_type}"
    assert not bad_style, f"unknown box_style: {bad_style}"
    assert boxes.box_id.is_unique, "duplicate box_id in boxes.csv"

    if "handholes" in boxes:
        bad_h = set(boxes.handholes) - {"yes", "no"}
        assert not bad_h, f"handholes must be yes/no: {bad_h}"
    extra_cols = [c for c in boxes.columns if c not in ("box_id", "box_style", "defect_type")]
    split_of = assign_splits(boxes, args.seed)
    info = boxes.set_index("box_id")
    rows, seen_md5 = [], {}
    raw = Path(args.raw)
    for box_id in sorted(split_of):
        states = ("intact",) if info.loc[box_id, "defect_type"] == "none" else ("intact", "damaged")
        for state in states:
            folder = raw / box_id / state
            files = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT)
            if len(files) == 0:
                raise SystemExit(f"no photos in {folder}")
            for k, src in enumerate(files):
                name = f"{box_id}_{state}_{k}.jpg"
                dst = Path(args.out) / "images" / split_of[box_id] / name
                md5 = save_resized(src, dst, args.max_side)
                if md5 in seen_md5:                      # exact duplicate photo
                    print(f"DUPLICATE skipped: {src} == {seen_md5[md5]}")
                    dst.unlink()
                    continue
                seen_md5[md5] = src
                rows.append(dict(
                    path=str(dst.relative_to(args.out)),
                    box_id=box_id,
                    split=split_of[box_id],
                    state=state,
                    label=int(state == "damaged"),
                    defect_type=info.loc[box_id, "defect_type"] if state == "damaged" else "none",
                    box_style=info.loc[box_id, "box_style"],
                    synthetic=0,
                    source_file=src.name,
                    md5=md5,
                    **{c: info.loc[box_id, c] for c in extra_cols},
                ))
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out) / "labels.csv", index=False)

    print(df.groupby(["split", "state"]).size().unstack())
    print(df[df.label == 1].groupby(["split", "defect_type"]).size().unstack(fill_value=0))
    print("boxes per split:", df.groupby("split").box_id.nunique().to_dict())
    test = df[df.split == "test"]
    if len(test) < 120 or test.label.sum() < 30:
        print("WARNING: test set below the minimum (120 photos, 30 damaged)!")


if __name__ == "__main__":
    main()
