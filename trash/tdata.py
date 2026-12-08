"""RealWaste (Single et al., 2023, UCI, CC BY 4.0): 4,752 landfill photos, 9 material classes.
No official split -> stratified 70% fit / 15% val / 15% test, seed 42. Test untouched.
Run: python trash/tdata.py   -> caches data/cache/realwaste_<size>.npz, prints class counts.
"""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import CACHE, FIGS, SEED, normalize  # noqa: E402

RW = ROOT / "data" / "realwaste"


def load_split():
    """Works for both layouts: UCI (<Class>/<Class>_12.jpg) and the Hugging Face
    mirror (flat folder, class = file name before the last '_')."""
    files = sorted(RW.rglob("*.jpg"))
    labels = [f.stem.rsplit("_", 1)[0].replace("_", " ") for f in files]
    classes = sorted(set(labels))
    df = pd.DataFrame({"image": [str(f) for f in files], "label": labels})
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)})
    rest, test = train_test_split(df.index, test_size=0.15, random_state=SEED, stratify=df["y"])
    fit, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=SEED,
                                stratify=df.loc[rest, "y"])
    df.loc[fit, "split"], df.loc[val, "split"], df.loc[test, "split"] = "fit", "val", "test"
    return df, classes


def _load(args):
    path, size = args
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    return np.array(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def get_trash(size=224):
    df, classes = load_split()
    f = CACHE / f"realwaste_{size}.npz"
    stale = True
    if f.exists():
        z = np.load(f)
        stale = "image" not in z or list(z["image"]) != list(df["image"])
    if not stale:
        X = z["X"]
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            X = np.stack(list(pool.map(_load, [(p, size) for p in df["image"]])))
        np.savez(f, X=X, image=df["image"].to_numpy(str))
    return {"X": X, "y": df["y"].to_numpy(), "split": df["split"].to_numpy(),
            "image": df["image"].to_numpy(), "classes": classes}


def sanity_plot(d, per_class=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    k = len(d["classes"])
    fig, axes = plt.subplots(per_class, k, figsize=(2 * k, 2.1 * per_class))
    for j, c in enumerate(d["classes"]):
        idx = rng.choice(np.where(d["y"] == j)[0], per_class, replace=False)
        for i, n in enumerate(idx):
            axes[i, j].imshow(d["X"][n])
            axes[i, j].axis("off")
        axes[0, j].set_title(c, fontsize=9)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "trash_sanity.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    df, classes = load_split()
    print(pd.crosstab(df["label"], df["split"]).assign(total=lambda t: t.sum(axis=1)))
    for size in [224, 64]:
        d = get_trash(size)
        print(size, d["X"].shape)
    sanity_plot(get_trash(224))
