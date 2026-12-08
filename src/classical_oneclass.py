"""E0-oc: classical baseline in the REALISTIC setting: no defect photos for training.
Same hand-made features as E0 (colour + HOG + LBP), same scoring idea as E6:
score = distance to the nearest NORMAL training photo (kNN, k=1).
E0-oc vs E6 changes exactly ONE thing: hand-made features vs learned CNN features.
Run: python src/classical_oneclass.py   (needs E0 features cached by classical.py)
"""
import sys
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from data import CATEGORIES, MVTEC_CATEGORIES, get_data
from classical import get_features
from metrics import evaluate, save_result


def run(cat, dataset="visa"):
    d = get_data(cat, 224, dataset)
    prefix = "MV_" if dataset == "mvtec" else ""
    F, feat_ms = get_features(f"{prefix}{cat}", d)
    y, split = d["y"], d["split"]
    fit_normal = (split == "fit") & (y == 0)
    val, test = split == "val", split == "test"

    scaler = StandardScaler().fit(F[fit_normal])
    Fs = scaler.transform(F)
    knn = NearestNeighbors(n_neighbors=1).fit(Fs[fit_normal])

    scores = np.full(len(y), np.nan)
    ev = ~(split == "fit")
    t0 = time.perf_counter()
    scores[ev] = knn.kneighbors(Fs[ev])[0][:, 0]
    ms = feat_ms + (time.perf_counter() - t0) / ev.sum() * 1000

    res = evaluate(y[test], scores[test], scores[val], y[val], ms)
    save_result(f"{prefix}E0oc", cat, res, d, scores)


if __name__ == "__main__":
    if "mvtec" in sys.argv:
        for cat in MVTEC_CATEGORIES:
            run(cat, "mvtec")
    else:
        for cat in CATEGORIES:
            run(cat)
