"""T0: classical baseline for trash = same hand-made features as E0 (colour + HOG + LBP)
+ multi-class XGBoost. Question: is deep learning needed at all?
Run: python trash/tclassical.py
"""
import time

import numpy as np
from joblib import Parallel, delayed
from xgboost import XGBClassifier

from tdata import CACHE, SEED, get_trash
from tmetrics import evaluate_save
from classical import features


def main():
    d = get_trash(224)
    f = CACHE / "realwaste_e0_features.npz"
    if f.exists() and len(np.load(f)["F"]) == len(d["X"]):
        z = np.load(f)
        F, feat_ms = z["F"], float(z["ms"])
    else:
        t0 = time.perf_counter()
        F = np.stack(Parallel(n_jobs=-1)(delayed(features)(x) for x in d["X"]))
        feat_ms = (time.perf_counter() - t0) / len(F) * 1000
        np.savez(f, F=F, ms=feat_ms)

    y, split = d["y"], d["split"]
    fit, val = split == "fit", split == "val"
    model = XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.5,
                          objective="multi:softprob", eval_metric="mlogloss",
                          early_stopping_rounds=50, random_state=SEED)
    model.fit(F[fit], y[fit], eval_set=[(F[val], y[val])], verbose=False)
    t0 = time.perf_counter()
    probs = model.predict_proba(F)
    ms = feat_ms + (time.perf_counter() - t0) / len(F) * 1000
    evaluate_save("T0_classical", d, probs, ms, {"best_iteration": model.best_iteration})


if __name__ == "__main__":
    main()
