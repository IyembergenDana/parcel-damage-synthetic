"""Web demo: upload a box photo -> P(damaged), decision, Grad-CAM heatmap.

  pip install streamlit
  streamlit run app.py

The threshold slider starts at the value chosen on validation (5% false alarms)
and can be moved live during the defense.
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from common import PRE, build_model, eval_tf

RUN = Path("runs/syn3_s0")   # which trained model to show


@st.cache_resource
def load():
    cfg = json.loads((RUN / "config.json").read_text())
    model = build_model(cfg["arch"], pretrained=False)
    model.load_state_dict(torch.load(RUN / "model.pt", map_location="cpu"))
    return model.eval(), cfg


def grad_cam(model, x):
    """Grad-CAM on the last conv block (layer4) of ResNet-18.

    weights = mean over space of d(logit)/d(feature map);
    cam = ReLU(sum_k weight_k * feature_map_k), scaled to [0, 1].
    """
    feats = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: feats.update(a=o))
    logit = model(x).squeeze()
    h.remove()
    grads = torch.autograd.grad(logit, feats["a"])[0]          # (1, 512, 7, 7)
    weights = grads.mean(dim=(2, 3), keepdim=True)              # (1, 512, 1, 1)
    cam = torch.relu((weights * feats["a"]).sum(1)).squeeze()   # (7, 7)
    cam = cam / (cam.max() + 1e-8)
    return torch.sigmoid(logit).item(), cam.detach().numpy()


def overlay(img, cam):
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    heat = np.asarray(heat, dtype=np.float32)[..., None] / 255
    red = np.zeros_like(np.asarray(img), dtype=np.float32); red[..., 0] = 255
    out = np.asarray(img, dtype=np.float32) * (1 - 0.5 * heat) + red * 0.5 * heat
    return Image.fromarray(np.uint8(out))


st.title("Parcel damage detector")
model, cfg = load()
st.caption(f"Model: {RUN.name} (ResNet-18). Validation threshold for 5% false alarms: {cfg['threshold']:.3f}")
thr = st.slider("Threshold", 0.0, 1.0, float(cfg["threshold"]), 0.01)
file = st.file_uploader("Box photo", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB").resize((PRE, PRE))
    p, cam = grad_cam(model, eval_tf(img).unsqueeze(0))
    st.metric("P(damaged)", f"{p:.3f}")
    if p > thr:
        st.error("DAMAGED")
    else:
        st.success("intact")
    c1, c2 = st.columns(2)
    c1.image(img, caption="input (as the model sees it)")
    c2.image(overlay(img, cam), caption="Grad-CAM: where the model looks")
