"""Generate synthetic defects with a pretrained diffusion INPAINTING model.

Only INTACT TRAIN photos are used as sources, so no val/test box is ever seen.
For each defect type we generate 3x (plus a margin) the number of real train
defects of that type. The 1x mix uses the first images by `rank`, so the 1x set
is a subset of the 3x set (nested design).

Every output row has synthetic=1. Run on a Colab/Kaggle GPU:
  pip install diffusers transformers accelerate
  python gen_synthetic.py --data data --mult 3 --margin 0.2 --seed 0
Then look through data/synthetic/ and write the names of broken images into
data/synthetic_rejected.txt (one file name per line). The rejection rule is in
the README; train.py skips rejected images and takes the next rank instead.
"""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter

PROMPTS = {
    "dent": "a cardboard box with a deep dent, crumpled dented cardboard side, realistic photo",
    "tear": "torn cardboard, ripped hole in the side of a cardboard box, realistic photo",
    "wet": "dark water stain on cardboard, wet damp soaked cardboard, realistic photo",
    "crushed_corner": "crushed corner of a cardboard box, smashed bent cardboard corner, realistic photo",
}
NEGATIVE = "clean, intact, text, letters, logo, people, hands, cartoon, blurry"
SIZE = 512  # resolution of the inpainting model


def make_mask(defect_type: str, rng: random.Random) -> Image.Image:
    """Elliptic mask on a SIZE x SIZE canvas.

    Photos are taken with the box filling 50-80% of the frame, so the box is
    assumed to cover the central region. Corners of the central 70% rectangle
    approximate box corners for 'crushed_corner'; other types go to a random
    point inside the central 50%.
    """
    mask = Image.new("L", (SIZE, SIZE), 0)
    if defect_type == "crushed_corner":
        cx = SIZE * rng.choice([0.15, 0.85])
        cy = SIZE * rng.choice([0.15, 0.85])
        r = SIZE * rng.uniform(0.10, 0.16)
    else:
        cx = SIZE * rng.uniform(0.25, 0.75)
        cy = SIZE * rng.uniform(0.25, 0.75)
        r = SIZE * rng.uniform(0.08, 0.18)
    rx, ry = r * rng.uniform(0.7, 1.3), r * rng.uniform(0.7, 1.3)
    ImageDraw.Draw(mask).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-inpainting")
    ap.add_argument("--mult", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.2, help="extra images to replace rejected ones")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import AutoPipelineForInpainting
    pipe = AutoPipelineForInpainting.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    data = Path(args.data)
    labels = pd.read_csv(data / "labels.csv")
    train = labels[labels.split == "train"]
    sources = train[train.label == 0].reset_index(drop=True)
    real_def = train[train.label == 1].defect_type.value_counts().to_dict()
    print("real train defects per type:", real_def)

    rng = random.Random(args.seed)
    rows, k = [], 0
    for dtype in sorted(real_def):
        n = math.ceil(real_def[dtype] * args.mult * (1 + args.margin))
        out_dir = data / "synthetic" / dtype
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        for rank in range(n):
            src = sources.iloc[rng.randrange(len(sources))]
            orig = Image.open(data / src.path).convert("RGB")
            mask = make_mask(dtype, rng)
            g_seed = args.seed * 100000 + k
            out = pipe(
                prompt=PROMPTS[dtype], negative_prompt=NEGATIVE,
                image=orig.resize((SIZE, SIZE)), mask_image=mask,
                num_inference_steps=args.steps, guidance_scale=args.guidance,
                generator=torch.Generator("cuda").manual_seed(g_seed),
            ).images[0]
            # paste only the masked area back onto the full-resolution original
            big_out = out.resize(orig.size)
            big_mask = mask.resize(orig.size)
            result = Image.composite(big_out, orig, big_mask)
            name = f"syn_{dtype}_{rank:04d}.jpg"
            result.save(out_dir / name, quality=92)
            mask.save(out_dir / "masks" / name.replace(".jpg", ".png"))
            rows.append(dict(
                path=str((out_dir / name).relative_to(data)), box_id=src.box_id,
                split="train", state="damaged", label=1, defect_type=dtype,
                box_style=src.box_style, synthetic=1, source_file=Path(src.path).name,
                rank=rank, gen_seed=g_seed, prompt=PROMPTS[dtype], model=args.model,
            ))
            k += 1
        print(f"{dtype}: generated {n}")
    pd.DataFrame(rows).to_csv(data / "synthetic.csv", index=False)
    (data / "synthetic_rejected.txt").touch()


if __name__ == "__main__":
    main()
