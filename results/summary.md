# Results (test set, evaluated once)

| condition | seeds | val recall | test recall | test FAR |
|---|---|---|---|---|
| aug3 | 3 | 0.560 ± 0.106 | 0.358 ± 0.100 | 0.067 ± 0.014 |
| real | 3 | 0.413 ± 0.162 | 0.242 ± 0.107 | 0.054 ± 0.014 |
| syn1 | 3 | 0.320 ± 0.080 | 0.133 ± 0.090 | 0.042 ± 0.019 |
| syn3 | 3 | 0.360 ± 0.080 | 0.297 ± 0.069 | 0.071 ± 0.080 |

Best synthetic mix (chosen on val): **syn3**. Test recall difference syn3 − real = +0.055, 95% paired bootstrap CI over boxes [-0.076, +0.195].

syn3 − aug3 = -0.061, 95% CI [-0.212, +0.086].

## Recall per defect type

| condition   |   dent |   tear |   wet |   crushed_corner |
|:------------|-------:|-------:|------:|-----------------:|
| aug3        |  0.5   |  0.556 | 0.244 |            0.178 |
| real        |  0.2   |  0.4   | 0.222 |            0.133 |
| syn1        |  0.1   |  0.289 | 0.089 |            0.044 |
| syn3        |  0.533 |  0.556 | 0.133 |            0.044 |

## syn3 by group (mean over seeds)

| group | recall | FAR |
|---|---|---|
| handholes=no | 0.260 | 0.062 |
| handholes=yes | 0.667 | 0.200 |
| box_style=brown | 0.356 | 0.060 |
| box_style=colored | 0.033 | 0.089 |

Errors of syn3 seed 0: 49 (see errors.csv, error_gallery.jpg)