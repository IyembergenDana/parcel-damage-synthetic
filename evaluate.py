"""Final evaluation. Run ONCE at the end, after all choices were made on val.

  python evaluate.py --runs runs --data data --out results

Writes results/summary.md, results/per_type.csv, results/errors.csv and
results/error_gallery.jpg.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import recall_far, threshold_at_far

TYPES = ["dent", "tear", "wet", "crushed_corner"]


def load_runs(runs_dir):
    runs = {}
    for d in sorted(Path(runs_dir).iterdir()):
        if not (d / "preds_test.csv").exists():
            continue
        cond, seed = d.name.rsplit("_s", 1)
        val = pd.read_csv(d / "preds_val.csv")
        test = pd.read_csv(d / "preds_test.csv")
        thr = threshold_at_far(val.score[val.label == 0], 0.05)  # chosen on VAL only
        runs.setdefault(cond, []).append(dict(seed=int(seed), val=val, test=test, thr=thr))
    return runs


def run_metrics(r):
    v_rec, v_far = recall_far(r["val"].score, r["val"].label, r["thr"])
    t_rec, t_far = recall_far(r["test"].score, r["test"].label, r["thr"])
    return v_rec, v_far, t_rec, t_far


def paired_bootstrap(runs_a, runs_b, n_boot=10000, seed=0):
    """CI for  mean-over-seeds recall(A) - mean-over-seeds recall(B)  on TEST.

    We resample whole BOXES with replacement (all photos of a box move
    together), and use the same resampled boxes for A and B (paired).
    """
    rng = np.random.default_rng(seed)
    test = runs_a[0]["test"]
    boxes = test.box_id.unique()
    # hit[k][i] = 1 if damaged photo i is detected by run k
    dmg = test.label.values == 1
    box_of = test.box_id.values[dmg]

    def hits(runs):
        return np.stack([(r["test"].score.values[dmg] > r["thr"]).astype(float) for r in runs])

    ha, hb = hits(runs_a), hits(runs_b)              # shape (seeds, damaged photos)
    idx_of_box = {b: np.where(box_of == b)[0] for b in boxes}
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        sample = rng.choice(boxes, size=len(boxes), replace=True)
        idx = np.concatenate([idx_of_box[b] for b in sample])
        diffs[k] = ha[:, idx].mean() - hb[:, idx].mean()
    point = ha.mean() - hb.mean()
    return point, np.percentile(diffs, [2.5, 97.5])


def gallery(errors, data, out_path, ncol=6, size=220):
    """Contact sheet of misclassified test photos with a caption under each."""
    n = len(errors)
    if n == 0:
        return
    nrow = (n + ncol - 1) // ncol
    sheet = Image.new("RGB", (ncol * size, nrow * (size + 34)), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(errors.itertuples()):
        im = Image.open(data / r.path).convert("RGB").resize((size, size))
        x, y = (i % ncol) * size, (i // ncol) * (size + 34)
        sheet.paste(im, (x, y))
        kind = "MISSED " + r.defect_type if r.label == 1 else "FALSE ALARM"
        d.text((x + 3, y + size + 2), f"#{i} {kind}", fill="red")
        d.text((x + 3, y + size + 17), f"{r.box_id} {r.box_style} p={r.score:.2f}", fill="black")
    sheet.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    runs = load_runs(args.runs)

    # 1. Main table: mean and std over seeds
    lines = ["| condition | seeds | val recall | test recall | test FAR |", "|---|---|---|---|---|"]
    mean_val = {}
    for cond, rs in runs.items():
        m = np.array([run_metrics(r) for r in rs])
        mean_val[cond] = m[:, 0].mean()
        f = lambda c: f"{m[:, c].mean():.3f} ± {m[:, c].std(ddof=1) if len(m) > 1 else 0:.3f}"
        lines.append(f"| {cond} | {len(rs)} | {f(0)} | {f(2)} | {f(3)} |")

    # 2. Best synthetic mix is chosen on VALIDATION recall, never on test
    syn = [c for c in runs if c.startswith("syn")]
    summary = {"table": "\n".join(lines)}
    if "real" in runs and syn:
        best = max(syn, key=lambda c: mean_val[c])
        point, ci = paired_bootstrap(runs[best], runs["real"])
        summary["main"] = (f"Best synthetic mix (chosen on val): **{best}**. "
                           f"Test recall difference {best} − real = {point:+.3f}, "
                           f"95% paired bootstrap CI over boxes [{ci[0]:+.3f}, {ci[1]:+.3f}].")
        aug = "aug" + best[-1]
        if aug in runs:
            p2, ci2 = paired_bootstrap(runs[best], runs[aug])
            summary["aug"] = (f"{best} − {aug} = {p2:+.3f}, 95% CI [{ci2[0]:+.3f}, {ci2[1]:+.3f}].")
    else:
        best = next(iter(runs))

    # 3. Recall per defect type (mean over seeds)
    per_type = []
    for cond, rs in runs.items():
        row = {"condition": cond}
        for t in TYPES:
            vals = []
            for r in rs:
                sub = r["test"][r["test"].defect_type == t]
                if len(sub):
                    vals.append((sub.score > r["thr"]).mean())
            row[t] = round(float(np.mean(vals)), 3) if vals else np.nan
        per_type.append(row)
    pt = pd.DataFrame(per_type)
    pt.to_csv(out / "per_type.csv", index=False)

    # 3b. False alarms and recall by box group (look-alikes: hand holes, box style)
    groups = [g for g in ("handholes", "box_style") if g in runs[best][0]["test"]]
    grp_lines = []
    for g in groups:
        t0 = runs[best][0]["test"]
        for val_g in sorted(t0[g].dropna().unique()):
            if t0[t0[g] == val_g].box_id.nunique() < 3:   # too few boxes for a stable number
                continue
            fars, recs = [], []
            for r in runs[best]:
                sub = r["test"][r["test"][g] == val_g]
                rec, far = recall_far(sub.score, sub.label, r["thr"])
                fars.append(far); recs.append(rec)
            grp_lines.append(f"| {g}={val_g} | {np.nanmean(recs):.3f} | {np.nanmean(fars):.3f} |")
    grp_md = ["| group | recall | FAR |", "|---|---|---|"] + grp_lines if grp_lines else []

    # 4. Error gallery for the best condition, seed with the lowest number
    r0 = sorted(runs[best], key=lambda r: r["seed"])[0]
    t = r0["test"].assign(pred=(r0["test"].score > r0["thr"]).astype(int))
    errors = t[t.pred != t.label].reset_index(drop=True)
    errors.assign(cause="").to_csv(out / "errors.csv", index=False)  # fill 'cause' by hand
    gallery(errors, Path(args.data), out / "error_gallery.jpg")

    md = ["# Results (test set, evaluated once)", "", summary["table"], ""]
    md += [summary.get("main", ""), "", summary.get("aug", ""), "",
           "## Recall per defect type", "", pt.to_markdown(index=False), "",
           f"## {best} by group (mean over seeds)", "", *grp_md, "",
           f"Errors of {best} seed {r0['seed']}: {len(errors)} "
           f"(see errors.csv, error_gallery.jpg)"]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
