"""Neural nets for trash classification (9 classes, CrossEntropyLoss).
  T1: MLP on raw 64x64 pixels
  T2: SimpleCNN from scratch (224)
  T3: SAME SimpleCNN + augmentation (flips, 90-degree rotations, brightness jitter)
  T4: ResNet-18 pretrained, frozen + linear head
  T5: ResNet-18 pretrained, fine-tuned (+ flip augmentation)
Early stopping on validation loss, best weights restored.
Run: python trash/tnets.py T4 T5 T2 T1
"""
import sys
import time
import copy

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from tdata import ROOT, SEED, get_trash, normalize
from tmetrics import evaluate_save
from models import MLP, SimpleCNN

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = ROOT / "models"


def to_batch(X, augment=False, rng=None):
    if augment == "strong":
        X = X.copy()
        for i in range(len(X)):
            X[i] = np.rot90(X[i], k=rng.integers(4))
        scale = rng.uniform(0.8, 1.2, size=(len(X), 1, 1, 1))
        X = np.clip(X.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    X = normalize(X)
    if augment:
        flip = rng.random(len(X)) < 0.5
        X[flip] = X[flip][..., ::-1]
        flip = rng.random(len(X)) < 0.5
        X[flip] = X[flip][..., ::-1, :]
    return torch.from_numpy(np.ascontiguousarray(X)).to(DEVICE)


@torch.no_grad()
def predict(model, X, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(torch.softmax(model(to_batch(X[i:i + batch_size])), 1).cpu())
    return torch.cat(out).numpy()


def train(model, X, y, fit, val, epochs=30, patience=5, batch_size=32, lr=1e-3, augment=False,
          frozen=False):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    X_fit, y_fit = X[fit], torch.tensor(y[fit])
    X_val, y_val = X[val], torch.tensor(y[val])

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        if frozen:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        order = rng.permutation(len(X_fit))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = to_batch(X_fit[idx], augment, rng)
            yb = y_fit[idx].to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in range(0, len(X_val), 64):
                yb = y_val[i:i + 64].to(DEVICE)
                val_loss += loss_fn(model(to_batch(X_val[i:i + 64])), yb).item() * len(yb)
        val_loss /= len(X_val)
        print(f"   epoch {epoch:2d}  val loss {val_loss:.3f}")
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, epoch


def run(exp):
    size = 64 if exp == "T1" else 224
    d = get_trash(size)
    n = len(d["classes"])
    y, split = d["y"], d["split"]
    fit, val = split == "fit", split == "val"

    if exp == "T1":
        model, kw = MLP(n_out=n), {}
    elif exp == "T2":
        model, kw = SimpleCNN(n_out=n), {}
    elif exp == "T3":
        model, kw = SimpleCNN(n_out=n), {"augment": "strong", "epochs": 40, "patience": 8}
    else:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(512, n)
        if exp == "T4":
            for name, p in model.named_parameters():
                p.requires_grad = name.startswith("fc.")
            kw = {"epochs": 40, "patience": 6, "frozen": True}
        else:
            kw = {"lr": 1e-4, "epochs": 15, "patience": 4, "augment": True}
    print(f"== {exp}")
    model, last_epoch = train(model, d["X"], y, fit, val, **kw)
    t0 = time.perf_counter()
    probs = predict(model, d["X"])
    ms = (time.perf_counter() - t0) / len(probs) * 1000
    MODELS.mkdir(exist_ok=True)
    names = {"T1": "T1_MLP", "T2": "T2_SimpleCNN", "T3": "T3_SimpleCNN_augmented", "T4": "T4_ResNet_frozen", "T5": "T5_ResNet_finetuned"}
    torch.save(model.state_dict(), MODELS / f"{names[exp]}.pt")
    evaluate_save(names[exp], d, probs, ms, {"stopped_epoch": last_epoch})


if __name__ == "__main__":
    for exp in sys.argv[1:] or ["T4", "T5", "T2", "T1"]:
        run(exp)
