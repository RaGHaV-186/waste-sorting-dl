"""Two honesty checks on the classical baseline E0.

Check A - feature ablation: train XGBoost on ONE feature group at a time.
  If colour-only already scores ~0.95 on tiny defects, the model may be using a
  shortcut (e.g. anomaly photos taken under different lighting), not the defect.

Check B - unseen defect type: remove one defect type from fit+val, test only on
  that type vs. test normals. A supervised model can only learn what it has seen.
Run: python src/e0_checks.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import get_data
from classical import GROUPS, get_features, make_xgb
from metrics import RESULTS

HELD_OUT = {"pcb1": "melt", "capsules": "leak",
            "candle": "different colour spot", "cashew": "small holes"}


def fit_predict(F, y, fit, val):
    model = make_xgb(y[fit])
    model.fit(F[fit], y[fit], eval_set=[(F[val], y[val])], verbose=False)
    return model.predict_proba(F)[:, 1]


def main():
    rows = []
    for cat in HELD_OUT:
        d = get_data(cat, 224)
        F, _ = get_features(cat, d)
        y, split = d["y"], d["split"]
        fit, val, test = split == "fit", split == "val", split == "test"

        for name, cols in GROUPS.items():
            s = fit_predict(F[:, cols], y, fit, val)
            rows.append({"category": cat, "check": f"A only-{name}",
                         "auroc": roc_auc_score(y[test], s[test])})

        held = np.array([HELD_OUT[cat] in t for t in d["defect"]])
        fit_b, val_b = fit & ~held, val & ~held
        s = fit_predict(F, y, fit_b, val_b)
        eval_b = test & ((y == 0) | held)
        seen_b = test & ((y == 0) | (y == 1) & ~held)
        rows.append({"category": cat, "check": f"B unseen '{HELD_OUT[cat]}'",
                     "auroc": roc_auc_score(y[eval_b], s[eval_b]),
                     "n_test_defects": int((test & held).sum())})
        rows.append({"category": cat, "check": "B seen types (same model)",
                     "auroc": roc_auc_score(y[seen_b], s[seen_b])})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "E0_checks.csv", index=False)
    pd.set_option("display.width", 120)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
