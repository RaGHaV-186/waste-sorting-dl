"""Collect all results -> summary table + slide figures.
Works with whatever experiments have finished so far.
Run: python src/plots.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CATEGORIES, FIGS, get_data
from metrics import RESULTS

EXPS = ["E0", "E0oc", "E1", "E2", "E4", "E5", "E6"]
NAMES = {"E0": "E0 classical + XGBoost (sees defects)", "E0oc": "E0-oc classical, normal-only", "E1": "E1 MLP", "E2": "E2 SimpleCNN",
         "E4": "E4 ResNet-18 frozen", "E5": "E5 ResNet-18 fine-tuned", "E6": "E6 PatchCore-lite, normal-only"}
COLOURS = {"E0": "#257de0", "E0oc": "#7a7a7a", "E1": "#f47230", "E2": "#00b894", "E4": "#f2a600", "E5": "#008a17", "E6": "#ee7fac"}
MARKERS = {"E0": "s", "E0oc": "P", "E1": "v", "E2": "^", "E4": "D", "E5": "h", "E6": "o"}
TIE = 0.01

plt.rcParams.update({"font.family": "Arial", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def load_all():
    rows = []
    for exp in EXPS:
        for cat in CATEGORIES:
            f = RESULTS / f"{exp}_{cat}.csv"
            if f.exists():
                rows.append(pd.read_csv(f).iloc[0])
    return pd.DataFrame(rows)


def summary(df):
    auroc = df.pivot(index="category", columns="exp", values="auroc").reindex(CATEGORIES)
    recall = df.pivot(index="category", columns="exp", values="recall_at_thr").reindex(CATEGORIES)
    table = auroc.round(3).add_prefix("AUROC_").join(recall.round(2).add_prefix("recall_"))
    dl = [e for e in ["E1", "E2", "E4", "E5", "E6"] if e in auroc]
    if "E0oc" in auroc and "E6" in auroc:
        table["normal_only_E6_minus_E0oc"] = (auroc["E6"] - auroc["E0oc"]).round(3)
    best_dl = auroc[dl].max(axis=1)
    table["best_DL"] = auroc[dl].idxmax(axis=1)
    table["DL_minus_E0"] = (best_dl - auroc["E0"]).round(3)
    table["winner"] = np.where(table["DL_minus_E0"] > TIE, "deep learning",
                               np.where(table["DL_minus_E0"] < -TIE, "classical", "tie"))
    sc = RESULTS / "shortcut.csv"
    if sc.exists():
        table = table.join(pd.read_csv(sc).set_index("category").round(3))
    if "pixel_auroc" in df:
        pix = df[df["exp"] == "E6"].set_index("category")["pixel_auroc"]
        table["E6_pixel_AUROC"] = pix.reindex(table.index).round(3)
    table.to_csv(RESULTS / "summary.csv")
    try:
        (RESULTS / "summary.md").write_text(table.to_markdown())
    except ImportError:
        pass
    return table, auroc


def dot_plot(auroc):
    """One row per category, one marker per method. Sorted by how much DL gains over E0."""
    dl = [e for e in ["E1", "E2", "E4", "E5", "E6"] if e in auroc]
    order = (auroc[dl].max(axis=1) - auroc["E0"]).sort_values().index
    fig, ax = plt.subplots(figsize=(9, 7.5))
    y = np.arange(len(order))
    for k, exp in enumerate([e for e in EXPS if e in auroc]):
        ax.scatter(auroc.loc[order, exp], y + (k - 3) * 0.1, s=55, marker=MARKERS[exp],
                   color=COLOURS[exp], edgecolor="white", linewidth=1, label=NAMES[exp], zorder=3)
    ax.set_yticks(y, order)
    ax.set_xlabel("Image AUROC on official test set (1.0 = perfect, 0.5 = guessing)")
    ax.set_xlim(left=max(0.4, np.nanmin(auroc.values) - 0.05), right=1.005)
    ax.grid(axis="x", color="#e5e5e5", zorder=0)
    ax.set_title("Which method wins per VisA category?\n"
                 "top = deep learning gains most over classical, bottom = classical wins",
                 fontsize=12, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "auroc_by_category.png", dpi=150)
    plt.close(fig)


def shortcut_plot(table):
    if "shortcut_auroc" not in table or "AUROC_E5" not in table:
        return
    x = table["shortcut_auroc"]
    yv = table["AUROC_E5"] - table["AUROC_E0"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    ax.scatter(x, yv, s=60, color=COLOURS["E5"], edgecolor="white", linewidth=1, zorder=3)
    for cat in table.index:
        ax.annotate(cat, (x[cat], yv[cat]), xytext=(5, 4), textcoords="offset points", fontsize=9)
    r = np.corrcoef(x, yv)[0, 1]
    ax.set_xlabel("Shortcut score: AUROC of photo colour alone, defect pixels removed\n"
                  "(0.5 = clean dataset, 1.0 = lighting gives the answer away)")
    ax.set_ylabel("E5 fine-tuned ResNet minus E0 classical\n(AUROC, > 0: deep learning better)")
    ax.set_title(f"Does the lighting shortcut decide who wins? Correlation r = {r:.2f} (n = {len(x)})",
                 fontsize=12, loc="left")
    ax.grid(color="#e5e5e5", zorder=0)
    fig.tight_layout()
    fig.savefig(FIGS / "shortcut_vs_gain.png", dpi=150)
    plt.close(fig)


def failure_cases(table):
    """Category where E6 gains most over E0: E0's 3 most-missed defects + E0's worst false alarm."""
    if "AUROC_E6" not in table:
        return
    cat = (table["AUROC_E6"] - table["AUROC_E0"]).idxmax()
    d = get_data(cat, 224)
    s0 = pd.read_csv(RESULTS / "scores" / f"E0_{cat}.csv")["score"].to_numpy()
    s6 = pd.read_csv(RESULTS / "scores" / f"E6_{cat}.csv")["score"].to_numpy()
    thr0 = pd.read_csv(RESULTS / f"E0_{cat}.csv")["threshold"].iloc[0]
    thr6 = pd.read_csv(RESULTS / f"E6_{cat}.csv")["threshold"].iloc[0]
    test = d["split"] == "test"
    anom = np.where(test & (d["y"] == 1))[0]
    norm = np.where(test & (d["y"] == 0))[0]
    idx = list(anom[np.argsort(s0[anom])[:3]]) + [norm[np.argmax(s0[norm])]]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    for ax, i in zip(axes, idx):
        ax.imshow(d["X"][i])
        if d["y"][i]:
            ax.contour(d["masks"][i], levels=[0.5], colors="red", linewidths=1.5)
        e0 = "DEFECT" if s0[i] >= thr0 else "ok"
        e6 = "DEFECT" if s6[i] >= thr6 else "ok"
        truth = d["defect"][i][:24] if d["y"][i] else "NORMAL"
        ax.set_title(f"truth: {truth}\nE0 says {e0} | E6 says {e6}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{cat}: E0's 3 most-missed defects (red = true defect) and E0's worst false alarm",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / f"failure_cases_{cat}.png", dpi=150)
    plt.close(fig)
    print("failure-case category:", cat)


if __name__ == "__main__":
    df = load_all()
    table, auroc = summary(df)
    pd.set_option("display.width", 200)
    print(table.to_string())
    print("\nwinner count:", table["winner"].value_counts().to_dict())
    dot_plot(auroc)
    shortcut_plot(table)
    failure_cases(table)
    print("figures ->", FIGS)
