"""Slide/README charts for the waste-sorting results (reads results/trash/*.csv).
Run: python trash/tcharts.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tdata import FIGS
from tmetrics import RESULTS

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
GREY, DL = "#9c9c9c", "#1757ac"
LADDER = [("T1_MLP", "T1\nMLP", "#84b9f3"), ("T2_SimpleCNN", "T2\nSimpleCNN", "#84b9f3"),
          ("T3_SimpleCNN_augmented", "T3\nSimpleCNN\n+ augment.", "#84b9f3"),
          ("T0_classical", "T0\nClassical\nfeatures + XGB", GREY),
          ("T4_ResNet_frozen", "T4\nResNet-18\nfrozen", "#338ced"),
          ("T5_ResNet_finetuned", "T5\nResNet-18\nfine-tuned", DL)]

res = {e: pd.read_csv(RESULTS / f"{e}.csv").iloc[0] for e, _, _ in LADDER
       if (RESULTS / f"{e}.csv").exists()}
rows = [(lab, res[e]["macro_f1"], c) for e, lab, c in LADDER if e in res]

fig, ax = plt.subplots(figsize=(12, 5.6))
bars = ax.bar([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], width=0.62)
for b, (_, v, _) in zip(bars, rows):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=13)
base = res["T0_classical"]["macro_f1"]
ax.axhline(base, color=GREY, ls="--", lw=1.2)
ax.text(-0.3, base + 0.012, "classical baseline", color="#6b6b6b", fontsize=11)
ax.set_ylim(0, 1.02)
ax.set_ylabel("Macro-F1 on test set (9 classes)")
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIGS / "trash_ladder.png", dpi=170)

cls = [c for c in res["T0_classical"].index if c.startswith("recall_")]
t0 = np.array([res["T0_classical"][c] for c in cls])
t5 = np.array([res["T5_ResNet_finetuned"][c] for c in cls])
order = np.argsort(t0)
names = [cls[i].replace("recall_", "").replace(" Trash", "").replace("Miscellaneous", "Misc.").replace("Food Organics", "Food") for i in order]
x, w = np.arange(len(cls)), 0.38
fig, ax = plt.subplots(figsize=(11, 5.4))
ax.bar(x - w / 2, t0[order], w, color=GREY, label="T0 classical")
ax.bar(x + w / 2, t5[order], w, color=DL, label="T5 ResNet-18 fine-tuned")
for i, k in enumerate(order):
    if t5[k] - t0[k] >= 0.2:
        ax.text(i, t5[k] + 0.03, f"+{(t5[k] - t0[k]) * 100:.0f}", ha="center", color=DL, fontweight="bold")
ax.set_xticks(x, names)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Recall per class (test)")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIGS / "trash_per_class.png", dpi=170)
print("saved trash_ladder.png, trash_per_class.png ->", FIGS)
