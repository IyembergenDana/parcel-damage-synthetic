"""Train one run of the damage classifier.

Conditions (--cond):
  real   real photos only (baseline, 0% synthetic)
  syn1   + synthetic defects, 1x the real train defects  (50% of defect class)
  syn3   + synthetic defects, 3x the real train defects  (75% of defect class)
  aug1   + classical augmentations of real defects, same number as syn1
  aug3   + classical augmentations of real defects, same number as syn3

The intact images, the number of training steps and all hyperparameters are
identical in every run; only the added defect images change.

Example:  python train.py --cond syn1 --seed 0
"""
import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.transforms import v2 as T

from common import (auc, build_model, load_small, predict_scores, recall_far,
                    threshold_at_far, train_tf)

AUG_SEED = 1234  # classical augmentations are generated once, same for all seeds
classical_aug = T.Compose([
    T.RandomResizedCrop((240, 240), scale=(0.6, 1.0), ratio=(0.8, 1.25)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
])


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def added_defects(cond, data, train_real):
    """Rows of extra defect images for this condition (empty for 'real')."""
    if cond == "real":
        return []
    mult = int(cond[-1])
    real_def = train_real[train_real.label == 1]
    if cond.startswith("syn"):
        syn = pd.read_csv(data / "synthetic.csv")
        rej_file = data / "synthetic_rejected.txt"
        rejected = set(rej_file.read_text().split()) if rej_file.exists() else set()
        syn = syn[~syn.path.map(lambda p: Path(p).name).isin(rejected)]
        parts = []
        for dtype, n_real in real_def.defect_type.value_counts().items():
            pick = syn[syn.defect_type == dtype].sort_values("rank").head(n_real * mult)
            if len(pick) < n_real * mult:
                raise SystemExit(f"not enough synthetic '{dtype}': {len(pick)} < {n_real * mult}")
            parts.append(pick)
        rows = pd.concat(parts)
        return [(load_small(data / p), 1) for p in rows.path]
    if cond.startswith("aug"):
        torch.manual_seed(AUG_SEED)
        out = []
        for _ in range(mult):
            for p in real_def.path:
                out.append((classical_aug(load_small(data / p)), 1))
        return out
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["real", "syn1", "syn3", "aug1", "aug3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--no_pretrained", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(args.data)
    labels = pd.read_csv(data / "labels.csv")
    train_real = labels[labels.split == "train"]
    val = labels[labels.split == "val"]
    test = labels[labels.split == "test"]

    train_items = [(load_small(data / p), y) for p, y in zip(train_real.path, train_real.label)]
    extra = added_defects(args.cond, data, train_real)
    train_items += extra
    n_pos = sum(y for _, y in train_items)
    print(f"train: {len(train_items)} images ({n_pos} damaged, {len(extra)} added)")

    model = build_model(args.arch, not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    loss_fn = nn.BCEWithLogitsLoss()       # binary cross-entropy on the logit
    g = torch.Generator().manual_seed(args.seed)

    model.train()
    for step in range(args.steps):
        idx = torch.randint(len(train_items), (args.bs,), generator=g).tolist()
        x = torch.stack([train_tf(train_items[i][0]) for i in idx]).to(device)
        y = torch.tensor([train_items[i][1] for i in idx], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = loss_fn(model(x).squeeze(1).float(), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}")

    # Predictions on val (used for every decision) and test (only saved here,
    # metrics on test are computed once at the end by evaluate.py).
    name = f"{args.cond}_s{args.seed}"
    out = Path(args.runs) / name
    out.mkdir(parents=True, exist_ok=True)
    for split_name, df in (("val", val), ("test", test)):
        scores = predict_scores(model, [load_small(data / p) for p in df.path], device)
        df.assign(score=scores).to_csv(out / f"preds_{split_name}.csv", index=False)
        if split_name == "val":
            thr = threshold_at_far(scores[df.label.values == 0], 0.05)
            v_rec, v_far = recall_far(scores, df.label.values, thr)
            v_auc = auc(scores, df.label.values)
    torch.save(model.state_dict(), out / "model.pt")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "none"
    cfg = dict(vars(args), name=name, threshold=thr, val_recall=v_rec, val_far=v_far,
               val_auc=v_auc, n_train=len(train_items), n_added=len(extra),
               train_time_s=round(time.time() - t0, 1), device=device,
               gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu",
               torch=torch.__version__, commit=commit,
               command=f"python train.py --cond {args.cond} --seed {args.seed} --steps {args.steps}")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = Path("experiments.csv")
    pd.DataFrame([cfg]).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"{name}: val recall@5%FAR={v_rec:.3f} (FAR {v_far:.3f}) AUC={v_auc:.3f} thr={thr:.4f}")


if __name__ == "__main__":
    main()
