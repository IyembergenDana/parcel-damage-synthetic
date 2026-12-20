"""One-command demo on a new photo.

  python predict.py photo.jpg --run runs/syn1_s0
  python predict.py photo.jpg --run runs/syn1_s0 --threshold 0.3   # live change
"""
import argparse
import json
from pathlib import Path

import torch

from common import build_model, load_small, predict_scores

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--run", required=True)
ap.add_argument("--threshold", type=float, default=None,
                help="default: threshold giving 5%% false alarms on intact val photos")
args = ap.parse_args()

cfg = json.loads((Path(args.run) / "config.json").read_text())
model = build_model(cfg["arch"], pretrained=False)
model.load_state_dict(torch.load(Path(args.run) / "model.pt", map_location="cpu"))
thr = cfg["threshold"] if args.threshold is None else args.threshold
scores = predict_scores(model, [load_small(p) for p in args.images], "cpu")
for p, s in zip(args.images, scores):
    print(f"{p}: P(damaged)={s:.3f} -> {'DAMAGED' if s > thr else 'intact'} (threshold {thr:.3f})")
