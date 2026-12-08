"""E0: classical baseline = hand-made features + XGBoost ("Beat XGBoost").
Question: is deep learning needed at all?

Features per image (no learning, fixed rules):
  colour : HSV histogram, 16 bins x 3 channels            -> 48
  shape  : HOG on grayscale, 32x32 cells                    -> 1296
  texture: LBP histograms at 2 radii (uniform patterns)     -> 10 + 18
Run: python src/classical.py
"""
import time

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import hog, local_binary_pattern
from xgboost import XGBClassifier

from data import CATEGORIES, SEED, CACHE, get_data
from metrics import evaluate, save_result


def features(img):
    hsv = rgb2hsv(img)
    colour = np.concatenate([np.histogram(hsv[..., c], bins=16, range=(0, 1), density=True)[0]
                             for c in range(3)])
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    shape = hog(gray, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(2, 2))
    texture = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        texture.append(np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)[0])
    return np.concatenate([colour, shape, *texture]).astype(np.float32)


GROUPS = {"colour": slice(0, 48), "hog": slice(48, 1344), "lbp": slice(1344, 1372)}


def get_features(cat, d):
    """Compute once, cache to data/cache/e0_<cat>.npz (features + ms/image)."""
    f = CACHE / f"e0_{cat}.npz"
    if f.exists():
        z = np.load(f)
        return z["F"], float(z["ms"])
    t0 = time.perf_counter()
    F = np.stack(Parallel(n_jobs=-1)(delayed(features)(x) for x in d["X"]))
    ms = (time.perf_counter() - t0) / len(F) * 1000
    np.savez(f, F=F, ms=ms)
    return F, ms


def make_xgb(y_fit):
    return XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5,
        scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum(),
        eval_metric="logloss", early_stopping_rounds=50, random_state=SEED)


def run(cat):
    d = get_data(cat, 224)
    F, feat_ms = get_features(cat, d)

    fit, val, test = (d["split"] == s for s in ["fit", "val", "test"])
    y = d["y"]
    model = make_xgb(y[fit])
    model.fit(F[fit], y[fit], eval_set=[(F[val], y[val])], verbose=False)

    t0 = time.perf_counter()
    scores = model.predict_proba(F)[:, 1]
    pred_ms = (time.perf_counter() - t0) / len(F) * 1000

    res = evaluate(y[test], scores[test], scores[val], y[val], feat_ms + pred_ms)
    res["n_features"] = F.shape[1]
    res["best_iteration"] = model.best_iteration
    save_result("E0", cat, res, d, scores)


if __name__ == "__main__":
    for cat in CATEGORIES:
        run(cat)
