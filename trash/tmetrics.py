"""Multi-class evaluation, same for every trash experiment."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from tdata import ROOT

RESULTS = ROOT / "results" / "trash"


def evaluate_save(exp, d, probs, ms_per_image, extra=None):
    """probs: (N, n_classes). Reports on the TEST split only."""
    test = d["split"] == "test"
    pred = probs.argmax(1)
    y = d["y"]
    res = {"exp": exp,
           "accuracy": accuracy_score(y[test], pred[test]),
           "macro_f1": f1_score(y[test], pred[test], average="macro"),
           "val_accuracy": accuracy_score(y[d["split"] == "val"], pred[d["split"] == "val"]),
           "ms_per_image": ms_per_image, **(extra or {})}
    for k, c in enumerate(d["classes"]):
        m = test & (y == k)
        res[f"recall_{c}"] = (pred[m] == k).mean()
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([res]).to_csv(RESULTS / f"{exp}.csv", index=False)
    pd.DataFrame({"image": d["image"], "split": d["split"], "y": y, "pred": pred}).to_csv(
        RESULTS / f"{exp}_preds.csv", index=False)
    print(f"{exp}: test accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}  "
          f"(val acc {res['val_accuracy']:.3f})  {ms_per_image:.1f} ms/img")
    return res
