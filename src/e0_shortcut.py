"""Shortcut test (Clever Hans): does E0 need the defect at all?

Colour histogram computed ONLY on pixels outside the defect mask (mask dilated by 5 px
so the defect edge is also removed). Normal images keep all pixels.
If XGBoost still separates normal vs defect photos, it is using photo-level differences
(lighting / colour cast between capture sessions), not the defect.
Run: python src/e0_shortcut.py
"""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from skimage.color import rgb2hsv
from sklearn.metrics import roc_auc_score

from data import CATEGORIES, get_data
from classical import make_xgb
from metrics import RESULTS


def colour_hist(img, keep):
    hsv = rgb2hsv(img)[keep]
    return np.concatenate([np.histogram(hsv[:, c], bins=16, range=(0, 1), density=True)[0]
                           for c in range(3)])


def main():
    rows = []
    for cat in CATEGORIES:
        d = get_data(cat, 224)
        y, split = d["y"], d["split"]
        fit, val, test = split == "fit", split == "val", split == "test"
        F_full = np.stack([colour_hist(x, np.ones(x.shape[:2], bool)) for x in d["X"]])
        F_cut = np.stack([colour_hist(x, ~binary_dilation(m > 0, iterations=5))
                          for x, m in zip(d["X"], d["masks"])])
        for name, F in [("colour, full image", F_full), ("colour, defect CUT OUT", F_cut)]:
            model = make_xgb(y[fit])
            model.fit(F[fit], y[fit], eval_set=[(F[val], y[val])], verbose=False)
            s = model.predict_proba(F)[:, 1]
            rows.append({"category": cat, "features": name,
                         "test_auroc": roc_auc_score(y[test], s[test])})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "E0_shortcut.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
