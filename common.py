"""Shared code: model, image preprocessing, metrics."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import v2 as T

IMG = 224          # network input size
PRE = 240          # images are cached at PRE x PRE, train uses a random 224 crop
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics

# The whole photo is squashed to a square (no center crop), so a damaged
# corner at the edge of the frame is never cut away.
train_tf = T.Compose([
    T.ToImage(), T.RandomCrop(IMG), T.RandomHorizontalFlip(),
    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD),
])
eval_tf = T.Compose([
    T.ToImage(), T.Resize((IMG, IMG)),
    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD),
])


def load_small(path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((PRE, PRE), Image.BILINEAR)


def build_model(arch="resnet18", pretrained=True) -> nn.Module:
    """ImageNet-pretrained backbone, last layer replaced by 1 logit (damaged)."""
    if arch == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()
def predict_scores(model, images, device, bs=64) -> np.ndarray:
    """Return P(damaged) = sigmoid(logit) for a list of PIL images."""
    model.eval()
    out = []
    for i in range(0, len(images), bs):
        x = torch.stack([eval_tf(im) for im in images[i:i + bs]]).to(device)
        out.append(torch.sigmoid(model(x).squeeze(1)).float().cpu().numpy())
    return np.concatenate(out)


def threshold_at_far(intact_scores, far=0.05) -> float:
    """Threshold so that at most `far` of INTACT validation photos score above it.

    A photo is called damaged if score > threshold.
    """
    s = np.sort(np.asarray(intact_scores))
    n_allowed = int(np.floor(far * len(s)))       # false alarms we may have
    return float(s[len(s) - 1 - n_allowed])


def recall_far(scores, labels, thr):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred = scores > thr
    recall = pred[labels == 1].mean() if (labels == 1).any() else np.nan
    far = pred[labels == 0].mean() if (labels == 0).any() else np.nan
    return float(recall), float(far)


def auc(scores, labels) -> float:
    """ROC AUC via the rank (Mann-Whitney) formula."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    order = scores.argsort()
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):                  # average ranks for ties
        idx = scores == v
        ranks[idx] = ranks[idx].mean()
    n1, n0 = (labels == 1).sum(), (labels == 0).sum()
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
