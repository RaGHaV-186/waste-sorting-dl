"""Shared evaluation for every experiment (E0-E6): same metrics, same threshold rule."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FALSE_ALARM_BUDGET = 0.05


def evaluate(y_test, s_test, s_val, y_val, ms_per_image):
    """Higher score = more anomalous.
    Threshold = 95th percentile of VALIDATION-normal scores (max ~5% false alarms),
    chosen before looking at the test set."""
    y_test, s_test = np.asarray(y_test), np.asarray(s_test)
    thr = np.percentile(np.asarray(s_val)[np.asarray(y_val) == 0], 100 * (1 - FALSE_ALARM_BUDGET))
    pred = s_test >= thr
    return {
        "auroc": roc_auc_score(y_test, s_test),
        "aupr": average_precision_score(y_test, s_test),
        "recall_at_thr": pred[y_test == 1].mean(),
        "false_alarm_test": pred[y_test == 0].mean(),
        "threshold": thr,
        "ms_per_image": ms_per_image,
    }


def save_result(exp, cat, res, d, scores):
    """results/<exp>_<cat>.csv (one summary row) + results/scores/<exp>_<cat>.csv (per image)."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scores").mkdir(exist_ok=True)
    row = {"exp": exp, "category": cat, **res}
    pd.DataFrame([row]).to_csv(RESULTS / f"{exp}_{cat}.csv", index=False)
    pd.DataFrame({"image": d["image"], "split": d["split"], "y": d["y"],
                  "defect": d["defect"], "score": scores}).to_csv(
        RESULTS / "scores" / f"{exp}_{cat}.csv", index=False)
    print(f"{exp} {cat:9s} AUROC {res['auroc']:.3f}  AU-PR {res['aupr']:.3f}  "
          f"recall@thr {res['recall_at_thr']:.2f}  FA-test {res['false_alarm_test']:.2f}  "
          f"{res['ms_per_image']:.1f} ms/img")
