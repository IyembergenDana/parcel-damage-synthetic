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

### Splits (no leakage)

Split **by box**, not by photo (`make_dataset.py`, seed 42, stratified by defect type and box style): test 13 boxes, val 6, train 17. All photos of one box, intact and damaged, are in the same split. Exact duplicate files are removed by MD5. Synthetic images are made only from intact **train** photos and are used only in training. The test set (`data/images/test`) was committed before any training (commit `dd0a092`) and never changed.

## Method

- Model: ImageNet-pretrained ResNet-18, last layer → 1 logit; loss: binary cross-entropy (`BCEWithLogitsLoss`); AdamW, lr 1e-4, cosine schedule, 400 steps × batch 32 in every run; input 224×224 (whole photo resized, no center crop).
- Synthetic defects: Stable Diffusion 1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`; the SD 2 inpainting model is no longer available on Hugging Face), elliptic mask on an intact train photo, one prompt per defect type (`gen_synthetic.py`). Rejection rule: images where the box is destroyed or the defect is not visible are listed in `data/synthetic_rejected.txt` and replaced by the next one.
- Conditions: `real` (0%), `syn1` (+1× real defects, 50%), `syn3` (+3×, 75%), `aug1`/`aug3` (same number of classical augmentations of real defects: crop, flips, rotation, colour jitter). Intact images and training steps are the same in every run.
- Threshold: the score above which ≤5% of intact **validation** photos fall.
- Main metric: recall on damaged test photos at that threshold, plus the actual false-alarm rate on intact test photos. CI: paired bootstrap over test **boxes** (10,000 resamples), difference of the mean-over-3-seeds recall.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh                    # every reported number
python predict.py my_box.jpg --run runs/syn1_s0     # demo on a new photo
```

Hardware: Colab T4 GPU. Experiment log of every run (including failed ones): `experiments.csv`. Saved predictions for every number: `runs/*/preds_{val,test}.csv`. Weights: [(link)](https://drive.google.com/drive/folders/1g4xnq1ErrXR0wCEAR3cl6ue-w59K-pvh?usp=share_link).

## Results

Test set, evaluated once; mean ± std over 3 seeds. Full output: `results/summary.md`.

| condition | val recall | test recall | test FAR |
|---|---|---|---|
| real (baseline) | 0.413 ± 0.162 | 0.242 ± 0.107 | 0.054 ± 0.014 |
| syn1 (50% synthetic) | 0.320 ± 0.080 | 0.133 ± 0.090 | 0.042 ± 0.019 |
| syn3 (75% synthetic) | 0.360 ± 0.080 | 0.297 ± 0.069 | 0.071 ± 0.080 |
| aug3 (classical aug.) | 0.560 ± 0.106 | 0.358 ± 0.100 | 0.067 ± 0.014 |

**Main comparison** (best mix chosen on val = syn3): syn3 − real = **+0.055, 95% paired bootstrap CI over boxes [−0.076, +0.195]** → no significant improvement. syn3 − aug3 = −0.061, CI [−0.212, +0.086].

Recall by defect type (test): synthetic data helped dents (0.20 → 0.53) and tears (0.40 → 0.56) and hurt wet stains (0.22 → 0.13) and crushed corners (0.13 → 0.04). Error gallery: `results/error_gallery.jpg`, causes: `results/errors.csv`.

Web demo with Grad-CAM: `streamlit run app.py`.

## Negative result

Synthetic crushed corners reduced corner recall from 0.13 to 0.04. The inpainting mask is placed at an *assumed* corner of the central image region, but real box corners are often elsewhere, so many synthetic "corner" defects appear on flat faces or the background. Synthetic wet stains looked like dirt, not soaked cardboard. The hypothesis that 50% synthetic data helps was rejected: syn1 was the worst condition.

## Failed attempts

- SD 2 inpainting was removed from Hugging Face (401) -> switched to SD 1.5 inpainting.
- First Colab run could not find the data folder on Drive -> cloned the repo into Drive.
- Training was once started before generation finished (no synthetic.csv) -> reran cells in order.

## AI-use statement

I used Claude to help with parts of the code, debugging and with editing the text. The data collection, experiments, the choice of design and the interpretation of results are my own.
