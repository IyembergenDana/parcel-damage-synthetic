#!/usr/bin/env bash
# Exact commands for every reported result. Run on a Colab/Kaggle GPU.
set -e
# 0) once, on your laptop: python make_dataset.py --raw raw --boxes boxes.csv --out data --seed 42
#    then COMMIT AND PUSH data/images/test + data/labels.csv BEFORE any training.
# 1) synthetic defects (then review them and fill data/synthetic_rejected.txt)
python gen_synthetic.py --data data --mult 3 --margin 0.2 --seed 0
# 2) baseline and synthetic mixes, 3 seeds each
for cond in real syn1 syn3; do for seed in 0 1 2; do
  python train.py --cond $cond --seed $seed
done; done
# 3) classical augmentation with the same number of added images as the best mix
#    (best mix = higher mean VAL recall in experiments.csv; replace aug1 by aug3 if syn3 won)
for seed in 0 1 2; do python train.py --cond aug1 --seed $seed; done
# 4) final evaluation on the test set, once
python evaluate.py --runs runs --data data --out results
