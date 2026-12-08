"""Shortcut score per category (decided BEFORE looking at model results).
One number per photo = mean of one colour channel, computed on pixels OUTSIDE the defect mask.
Score = best AUROC of these single numbers. 0.5 = clean (photo colour says nothing),
1.0 = defect photos can be recognised from lighting/colour alone.
Run: python src/shortcut.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import CATEGORIES, get_data
from metrics import RESULTS


def main():
    rows = []
    for cat in CATEGORIES:
        d = get_data(cat, 64)
        X = d["X"].astype(np.float32)
        outside = (d["masks"] == 0)[..., None]
        means = (X * outside).sum((1, 2)) / outside.sum((1, 2))
        aucs = [roc_auc_score(d["y"], means[:, k]) for k in range(3)]
        rows.append({"category": cat,
                     "shortcut_auroc": max(max(a, 1 - a) for a in aucs),
                     "defect_size_pct": d["masks"][d["y"] == 1].mean() * 100})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "shortcut.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
