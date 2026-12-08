"""Supervised neural nets (trained on normal AND defect photos).
  E1: MLP on raw 64x64 pixels          - can a plain neural net do it?
  E2: SimpleCNN from scratch, 224x224  - do convolutions beat an MLP?
  E4: ResNet-18 pretrained, FROZEN + linear head - does ImageNet knowledge help?
  E5: ResNet-18 pretrained, ALL layers fine-tuned (small lr) - is adapting the network worth it?
All: BCEWithLogitsLoss with pos_weight (defects ~10x rarer), Adam,
early stopping on validation loss, best weights restored.
Run: python src/supervised.py E1 E2 E4
"""
import sys
import time
import copy

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from data import CATEGORIES, SEED, get_data, normalize
from metrics import evaluate, save_result
from models import MLP, SimpleCNN

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def make_loss(y_fit):
    pos_weight = torch.tensor([(y_fit == 0).sum() / (y_fit == 1).sum()], dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))


@torch.no_grad()
def predict(model, X, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(normalize(X[i:i + batch_size])).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).squeeze(1).cpu())
    return torch.cat(out).numpy()


def train(model, X, y, fit, val, epochs=40, patience=8, batch_size=32, lr=1e-3):
    """Mini-batch training loop on images (E1, E2)."""
    torch.manual_seed(SEED)
    model = model.to(DEVICE)
    loss_fn = make_loss(y[fit])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_fit, y_fit = X[fit], torch.tensor(y[fit], dtype=torch.float32)
    X_val, y_val = X[val], torch.tensor(y[val], dtype=torch.float32)
    rng = np.random.default_rng(SEED)

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(X_fit))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = torch.from_numpy(normalize(X_fit[idx])).to(DEVICE)
            yb = y_fit[idx].to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for i in range(0, len(X_val), 64):
                xb = torch.from_numpy(normalize(X_val[i:i + 64])).to(DEVICE)
                yb = y_val[i:i + 64].to(DEVICE)
                val_loss += loss_fn(model(xb).squeeze(1), yb).item() * len(yb)
        val_loss /= len(X_val)
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, epoch


def run_scratch(exp, cat):
    size = 64 if exp == "E1" else 224
    d = get_data(cat, size)
    y, split = d["y"], d["split"]
    fit, val, test = (split == s for s in ["fit", "val", "test"])
    model = MLP() if exp == "E1" else SimpleCNN()
    model, last_epoch = train(model, d["X"], y, fit, val)

    t0 = time.perf_counter()
    scores = predict(model, d["X"])
    ms = (time.perf_counter() - t0) / len(scores) * 1000
    res = evaluate(y[test], scores[test], scores[val], y[val], ms)
    res["stopped_epoch"] = last_epoch
    res["n_params"] = sum(p.numel() for p in model.parameters())
    save_result(exp, cat, res, d, scores)


def get_backbone():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(DEVICE)


@torch.no_grad()
def extract_features(model, X, batch_size=64):
    feats = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(normalize(X[i:i + batch_size])).to(DEVICE)
        feats.append(model(xb).cpu())
    return torch.cat(feats)


def train_head(F_fit, y_fit, F_val, y_val, epochs=300, patience=30):
    """Full-batch loop for the linear head on frozen features (E4)."""
    torch.manual_seed(SEED)
    head = nn.Linear(F_fit.shape[1], 1)
    pos_weight = ((y_fit == 0).sum() / (y_fit == 1).sum()).reshape(1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        head.train()
        optimizer.zero_grad()
        loss = loss_fn(head(F_fit).squeeze(1), y_fit)
        loss.backward()
        optimizer.step()

        head.eval()
        with torch.no_grad():
            val_loss = loss_fn(head(F_val).squeeze(1), y_val).item()
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(head.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    head.load_state_dict(best_state)
    return head, epoch


def run_e4(cat, backbone):
    d = get_data(cat, 224)
    t0 = time.perf_counter()
    F = extract_features(backbone, d["X"])
    feat_ms = (time.perf_counter() - t0) / len(F) * 1000

    y = torch.tensor(d["y"], dtype=torch.float32)
    fit, val, test = (torch.from_numpy(d["split"] == s) for s in ["fit", "val", "test"])
    head, last_epoch = train_head(F[fit], y[fit], F[val], y[val])

    with torch.no_grad():
        scores = torch.sigmoid(head(F).squeeze(1)).numpy()
    y_np, val, test = d["y"], val.numpy(), test.numpy()
    res = evaluate(y_np[test], scores[test], scores[val], y_np[val], feat_ms)
    res["stopped_epoch"] = last_epoch
    save_result("E4", cat, res, d, scores)


def run_e5(cat):
    d = get_data(cat, 224)
    y, split = d["y"], d["split"]
    fit, val, test = (split == s for s in ["fit", "val", "test"])
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 1)
    model, last_epoch = train(model, d["X"], y, fit, val, epochs=20, patience=5, lr=1e-4)

    t0 = time.perf_counter()
    scores = predict(model, d["X"])
    ms = (time.perf_counter() - t0) / len(scores) * 1000
    res = evaluate(y[test], scores[test], scores[val], y[val], ms)
    res["stopped_epoch"] = last_epoch
    save_result("E5", cat, res, d, scores)


if __name__ == "__main__":
    exps = sys.argv[1:] or ["E1", "E2", "E4"]
    print("device:", DEVICE)
    backbone = get_backbone() if "E4" in exps else None
    for exp in exps:
        for cat in CATEGORIES:
            if exp == "E4":
                run_e4(cat, backbone)
            elif exp == "E5":
                run_e5(cat)
            else:
                run_scratch(exp, cat)
