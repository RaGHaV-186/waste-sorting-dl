"""Trash results table + confusion matrix of the best model.
Run: python trash/tsummary.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from tdata import FIGS, load_split
from tmetrics import RESULTS

ORDER = ["T0_classical", "T1_MLP", "T2_SimpleCNN", "T3_SimpleCNN_augmented", "T4_ResNet_frozen", "T5_ResNet_finetuned"]

rows = [pd.read_csv(RESULTS / f"{e}.csv") for e in ORDER if (RESULTS / f"{e}.csv").exists()]
df = pd.concat(rows).set_index("exp")
cols = ["accuracy", "macro_f1", "ms_per_image"] + [c for c in df if c.startswith("recall_")]
df[cols].round(3).to_csv(RESULTS / "summary.csv")
pd.set_option("display.width", 220)
print(df[["accuracy", "macro_f1", "ms_per_image"]].round(3).to_string())
print("\nper-class recall:\n", df[[c for c in df if c.startswith("recall_")]].T.round(2).to_string())

_, classes = load_split()
for exp in [df["macro_f1"].idxmax(), "T0_classical"]:
    p = pd.read_csv(RESULTS / f"{exp}_preds.csv")
    p = p[p["split"] == "test"]
    cm = confusion_matrix(p["y"], p["pred"], normalize="true")
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{exp}: test confusion matrix (row-normalised = recall)")
    fig.tight_layout()
    fig.savefig(FIGS / f"trash_confusion_{exp}.png", dpi=140)
    plt.close(fig)
print("figures ->", FIGS)
