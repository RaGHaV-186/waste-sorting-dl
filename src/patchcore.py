"""E6: PatchCore-lite (Roth et al., CVPR 2022, simplified). Trains on NORMAL images only.
Question: can we find defects without ever seeing one?

1. Frozen ResNet-18. Take layer2 (28x28 grid, 128 ch) and layer3 (14x14 -> upsampled to 28x28, 256 ch).
   -> every image = 784 small patches, each described by 384 numbers ("patch features").
2. Memory bank = patch features of fit-NORMAL images (random 10% subsample to fit in RAM).
3. Test patch score = distance to its nearest normal patch (kNN, k=1). Far away = unusual = defect.
4. Heatmap = 28x28 patch scores -> upsample to 224x224 -> Gaussian blur.  Image score = max of heatmap.
Run: python src/patchcore.py
"""
import time

import numpy as np
import torch
import torch.nn.functional as F_
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet18, ResNet18_Weights

import sys

from data import CATEGORIES, MVTEC_CATEGORIES, SEED, FIGS, get_data, normalize
from metrics import evaluate, save_result

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BANK_FRACTION = 0.10


class PatchFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stem = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3 = r.layer2, r.layer3

    @torch.no_grad()
    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F_.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F_.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F_.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        return f.permute(0, 2, 3, 1)


def batches(X, batch_size=32):
    for i in range(0, len(X), batch_size):
        yield torch.from_numpy(normalize(X[i:i + batch_size])).to(DEVICE)


def build_bank(model, X_normal):
    gen = torch.Generator().manual_seed(SEED)
    bank = []
    for xb in batches(X_normal):
        p = model(xb).reshape(-1, 384)
        keep = torch.randperm(len(p), generator=gen)[: int(len(p) * BANK_FRACTION)]
        bank.append(p[keep.to(p.device)])
    return torch.cat(bank)


def nearest_distance(patches, bank, chunk=4096):
    """Euclidean distance of each patch to its nearest bank patch: ||a-b||^2 = a^2 + b^2 - 2ab."""
    bank_sq = (bank ** 2).sum(1)
    out = []
    for i in range(0, len(patches), chunk):
        a = patches[i:i + chunk]
        d2 = (a ** 2).sum(1, keepdim=True) + bank_sq[None, :] - 2 * a @ bank.T
        out.append(d2.min(dim=1).values.clamp_min(0).sqrt())
    return torch.cat(out)


def score_images(model, bank, X):
    maps = []
    for xb in batches(X):
        f = model(xb)
        b, h, w, c = f.shape
        d = nearest_distance(f.reshape(-1, c), bank).reshape(b, 1, h, w)
        d = F_.interpolate(d, size=X.shape[1:3], mode="bilinear", align_corners=False)
        maps.append(d[:, 0].cpu().numpy())
    maps = np.concatenate(maps)
    maps = np.stack([gaussian_filter(m, sigma=4) for m in maps])
    return maps.max(axis=(1, 2)), maps


def heatmap_figure(cat, d, maps, scores, thr, idx, prefix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(idx), figsize=(3 * len(idx), 6.4))
    vmax = np.percentile(maps, 99.5)
    for j, i in enumerate(idx):
        axes[0, j].imshow(d["X"][i])
        if d["y"][i]:
            axes[0, j].contour(d["masks"][i], levels=[0.5], colors="red", linewidths=1.2)
        axes[0, j].set_title(d["defect"][i][:26], fontsize=9)
        axes[1, j].imshow(d["X"][i])
        axes[1, j].imshow(maps[i], cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        flag = "DEFECT" if scores[i] >= thr else "ok"
        axes[1, j].set_title(f"score {scores[i]:.2f} -> {flag}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"E6 PatchCore-lite, {cat} (test set). Top: image + true mask (red). "
                 f"Bottom: anomaly heatmap. Threshold {thr:.2f}")
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{prefix}E6_heatmaps_{cat}.png", dpi=110)
    plt.close(fig)


def run(cat, model, dataset="visa"):
    d = get_data(cat, 224, dataset)
    prefix = "MV_" if dataset == "mvtec" else ""
    y, split = d["y"], d["split"]
    fit_normal = (split == "fit") & (y == 0)
    bank = build_bank(model, d["X"][fit_normal])

    scores = np.full(len(y), np.nan)
    maps = np.zeros(d["masks"].shape, dtype=np.float32)
    ev = split != "fit"
    t0 = time.perf_counter()
    scores[ev], maps[ev] = score_images(model, bank, d["X"][ev])
    ms = (time.perf_counter() - t0) / ev.sum() * 1000

    val, test = split == "val", split == "test"
    res = evaluate(y[test], scores[test], scores[val], y[val], ms)
    res["pixel_auroc"] = roc_auc_score(d["masks"][test].ravel(), maps[test].ravel())
    res["bank_patches"] = len(bank)
    save_result(f"{prefix}E6", cat, res, d, scores)
    print(f"   pixel AUROC {res['pixel_auroc']:.3f}  bank {len(bank)} patches")

    rng = np.random.default_rng(SEED)
    test_anom = np.where(test & (y == 1))[0]
    test_norm = np.where(test & (y == 0))[0]
    idx = list(rng.choice(test_anom, 4, replace=False)) + list(rng.choice(test_norm, 2, replace=False))
    heatmap_figure(cat, d, maps, scores, res["threshold"], idx, prefix)


if __name__ == "__main__":
    print("device:", DEVICE)
    model = PatchFeatures().to(DEVICE)
    if "mvtec" in sys.argv:
        for cat in MVTEC_CATEGORIES:
            run(cat, model, "mvtec")
    else:
        for cat in CATEGORIES:
            run(cat, model)
