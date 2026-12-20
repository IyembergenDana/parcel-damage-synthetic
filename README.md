# When do synthetic defects help? (DSSC5113 final project, Option B)

**Research question.** At what share of synthetic data does detection of real parcel damage improve, and when does it start to hurt?

**Hypothesis (written before any experiment).** Adding synthetic defects at 50% of the defect class (1× the real defects) increases recall at 5% false alarms over the real-only baseline; at 75% (3×) the gain disappears or recall drops, mostly on defect types the diffusion model draws badly (wet stains, tears).

## Data

- Own photos of NN boxes taken with a phone (model: ...), date range ...
- Each box is photographed 5 times **intact**, then damaged by hand with one assigned defect type, then 5 times **damaged**, with the same backgrounds and light for both states (so background cannot predict the label).
- Defect types: `dent`, `tear`, `wet`, `crushed_corner`. Box styles: `brown` (brown cardboard, often with logos, prints and tape), `colored` (white, blue, burgundy and other plain non-brown boxes).
- Privacy: shipping labels removed before shooting; GPS removed from EXIF by `make_dataset.py`.

### Labeling rules

- **Not damage:** factory hand/finger holes (clean die-cut edges, symmetric, on both sides), logos, prints, tape, stickers, normal cardboard folds. Boxes with hand holes are marked `handholes=yes` in `boxes.csv`, and false alarms on them are reported separately (look-alike of a tear).
- **Tear vs hand hole:** a tear has ragged, torn fibres and an irregular shape; a hand hole has a clean cut edge and a regular shape. A tear that starts from a hand hole is a tear.
- **Damage:** a dent, tear, wet stain or crushed corner made in the damage step; it must be visible in every damaged photo.
- **dent vs crushed_corner:** `dent` is a pressed-in area on a flat face, the edges and corners keep their shape; `crushed_corner` deforms a corner itself (the right angle is lost). If the deformation reaches a corner or is within ~5 cm of it, it is `crushed_corner`.
- **Ambiguous:** an "intact" box that already had a small old scuff is kept intact and noted in `boxes.csv` (`note`); a box with a clearly visible old damage was excluded.
- Examples: (add 2–3 photos with their labels here)

### Splits (no leakage)

Split **by box**, not by photo (`make_dataset.py`, seed 42, stratified by defect type and box style): test 13 boxes, val 6, train 17. All photos of one box, intact and damaged, are in the same split. Exact duplicate files are removed by MD5. Synthetic images are made only from intact **train** photos and are used only in training. The test set (`data/images/test`) was committed on YYYY-MM-DD before any training (commit `xxxxxxx`) and never changed.

## Method

- Model: ImageNet-pretrained ResNet-18, last layer → 1 logit; loss: binary cross-entropy (`BCEWithLogitsLoss`); AdamW, lr 1e-4, cosine schedule, 400 steps × batch 32 in every run; input 224×224 (whole photo resized, no center crop).
- Synthetic defects: Stable Diffusion 2 inpainting, elliptic mask on an intact train photo, one prompt per defect type (`gen_synthetic.py`). Rejection rule: images where the box is destroyed or the defect is not visible are listed in `data/synthetic_rejected.txt` and replaced by the next one.
- Conditions: `real` (0%), `syn1` (+1× real defects, 50%), `syn3` (+3×, 75%), `aug1`/`aug3` (same number of classical augmentations of real defects: crop, flips, rotation, colour jitter). Intact images and training steps are the same in every run.
- Threshold: the score above which ≤5% of intact **validation** photos fall.
- Main metric: recall on damaged test photos at that threshold, plus the actual false-alarm rate on intact test photos. CI: paired bootstrap over test **boxes** (10,000 resamples), difference of the mean-over-3-seeds recall.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh                    # every reported number
python predict.py my_box.jpg --run runs/syn1_s0     # demo on a new photo
```

Hardware: Colab T4 GPU. Experiment log of every run (including failed ones): `experiments.csv`. Saved predictions for every number: `runs/*/preds_{val,test}.csv`. Weights: (link).

## Results

See `results/summary.md` (filled after the final evaluation).

## Negative result

(to fill in)

## AI-use statement

(to fill in: which parts were written with AI help and how you checked them)
