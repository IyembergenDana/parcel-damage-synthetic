# Post-hoc review of the 252 synthetic images

All 252 generated images were used in training: `data/synthetic_rejected.txt` is
empty because no images were rejected **before** training. This review was done
**after** the final evaluation, by eye, on contact sheets with the inpainting
mask drawn on each image. It does not change any reported number; it is used
only as evidence to explain the per-type results. Counts are approximate.

| type | images | mask mostly on the box | visible plausible defect | artifacts |
|---|---|---|---|---|
| dent | 54 | ~47 | few (subtle shading at most) | ~2 (text/scribble) |
| tear | 72 | ~60 | ~8 (dark holes) | ~5 (flowers, logos, text) |
| wet | 54 | ~45 | almost none | ~4 (2 black blobs, "WATER" text) |
| crushed_corner | 72 | ~10 (+~10 partly) | almost none | — |

Main findings
1. **Crushed corners:** the mask is placed at a fixed corner of the central image
   region; in ~52 of 72 images it falls on the background (sofa, floor, wall),
   not on a box corner. So most "synthetic corner defects" contain no box
   damage at all. This explains why syn3 reduced corner recall (0.13 -> 0.04).
2. **Wet stains:** SD 1.5 rarely draws a darkened, soaked area; most outputs
   look unchanged, and a few contain text such as "WATER".
3. **Black blobs** (e.g. tear 27/38/46/69, wet 29/37) are most likely outputs
   blacked out by the diffusers safety checker and pasted into the mask.
4. **Dents and tears:** masks are mostly on the box; tears sometimes look like
   real holes. These are the two types where synthetic data helped
   (dent 0.20 -> 0.53, tear 0.40 -> 0.56).

What I would change next time: place masks with a box detector or a manual
box outline; turn off/handle the safety checker; reject images by the written
rule before training.
