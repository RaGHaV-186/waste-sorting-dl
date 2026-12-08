"""VisA data loading: official 2cls_highshot split + our validation split + image cache.

Run once:  python src/data.py
  -> caches data/cache/<cat>_<size>.npz, prints split counts, saves sanity plots.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
VISA = ROOT / "data" / "visa"
CACHE = ROOT / "data" / "cache"
FIGS = ROOT / "results" / "figures"
MVTEC = ROOT / "data" / "mvtec"
MVTEC_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
                    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
                    "wood", "zipper"]

CATEGORIES = ["pcb1", "pcb2", "pcb3", "pcb4", "capsules", "candle", "chewinggum",
              "cashew", "fryum", "pipe_fryum", "macaroni1", "macaroni2"]
SEED = 42
VAL_FRACTION = 0.15

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_split(cat):
    """One row per image: path, y (1 = anomaly), split (fit/val/test), defect type."""
    df = pd.read_csv(VISA / "split_csv" / "2cls_highshot.csv")
    df = df[df["object"] == cat].copy()
    df["y"] = (df["label"] == "anomaly").astype(int)

    anno = pd.read_csv(VISA / cat / "image_anno.csv")
    anno = anno.rename(columns={"label": "defect"})[["image", "defect"]]
    df = df.merge(anno, on="image", how="left")
    df["mask"] = df["mask"].fillna("")

    train_idx = df.index[df["split"] == "train"]
    fit_idx, val_idx = train_test_split(
        train_idx, test_size=VAL_FRACTION, random_state=SEED,
        stratify=df.loc[train_idx, "y"])
    df.loc[fit_idx, "split"] = "fit"
    df.loc[val_idx, "split"] = "val"
    return df.reset_index(drop=True)


def _load_one(args):
    img_path, mask_path, size = args
    im = Image.open(VISA / img_path)
    im.draft("RGB", (size * 2, size * 2))
    im = im.convert("RGB").resize((size, size), Image.BILINEAR)
    if mask_path:
        m = Image.open(VISA / mask_path).resize((size, size), Image.NEAREST)
        m = (np.array(m) > 0).astype(np.uint8)
    else:
        m = np.zeros((size, size), dtype=np.uint8)
    return np.array(im, dtype=np.uint8), m


def load_mvtec_split(cat):
    """MVTec AD official split: train = normal only, test = normal + defects.
    15% of train normals -> validation (threshold calibration), rest -> fit."""
    rows = []
    for p in sorted((MVTEC / cat / "train" / "good").glob("*.png")):
        rows.append({"image": str(p), "split": "train", "y": 0, "defect": "normal", "mask": ""})
    for p in sorted((MVTEC / cat / "test").glob("*/*.png")):
        defect = p.parent.name
        mask = "" if defect == "good" else str(MVTEC / cat / "ground_truth" / defect / f"{p.stem}_mask.png")
        rows.append({"image": str(p), "split": "test", "y": int(defect != "good"),
                     "defect": "normal" if defect == "good" else defect, "mask": mask})
    df = pd.DataFrame(rows)
    train_idx = df.index[df["split"] == "train"].to_numpy()
    rng = np.random.default_rng(SEED)
    val_idx = rng.choice(train_idx, int(round(len(train_idx) * VAL_FRACTION)), replace=False)
    df.loc[train_idx, "split"] = "fit"
    df.loc[val_idx, "split"] = "val"
    return df


def get_mvtec(cat, size=224):
    return get_data(cat, size, dataset="mvtec")


def get_data(cat, size=224, dataset="visa"):
    """Returns dict with X (N,H,W,3 uint8), masks (N,H,W uint8), y, split, defect, image."""
    if dataset == "mvtec":
        cache_file = CACHE / f"mvtec_{cat}_{size}.npz"
        df = load_mvtec_split(cat)
    else:
        cache_file = CACHE / f"{cat}_{size}.npz"
        df = load_split(cat)
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=False)
        X, masks = d["X"], d["masks"]
        assert list(d["image"]) == list(df["image"]), "cache out of date: delete data/cache"
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        jobs = [(p, m, size) for p, m in zip(df["image"], df["mask"])]
        with ThreadPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(_load_one, jobs))
        X = np.stack([o[0] for o in out])
        masks = np.stack([o[1] for o in out])
        np.savez(cache_file, X=X, masks=masks, image=df["image"].to_numpy(str))
    return {"X": X, "masks": masks, "y": df["y"].to_numpy(),
            "split": df["split"].to_numpy(), "defect": df["defect"].fillna("normal").to_numpy(),
            "image": df["image"].to_numpy()}


def normalize(X):
    """uint8 (N,H,W,3) -> float32 (N,3,H,W) with ImageNet mean/std, ready for PyTorch."""
    X = X.astype(np.float32) / 255.0
    X = (X - IMAGENET_MEAN) / IMAGENET_STD
    return X.transpose(0, 3, 1, 2)


def sanity_plot(cat, d, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    normals = rng.choice(np.where(d["y"] == 0)[0], n, replace=False)
    anomalies = rng.choice(np.where(d["y"] == 1)[0], n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4))
    for ax, i in zip(axes[0], normals):
        ax.imshow(d["X"][i])
        ax.set_title(f"normal ({d['split'][i]})", fontsize=9)
    for ax, i in zip(axes[1], anomalies):
        ax.imshow(d["X"][i])
        ax.contour(d["masks"][i], levels=[0.5], colors="red", linewidths=1.5)
        ax.set_title(f"{d['defect'][i][:28]} ({d['split'][i]})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"VisA {cat}: top = normal, bottom = anomaly (red = mask)")
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"sanity_{cat}.png", dpi=110)
    plt.close(fig)


def split_table():
    rows = []
    for cat in CATEGORIES:
        df = load_split(cat)
        for s in ["fit", "val", "test"]:
            part = df[df["split"] == s]
            rows.append({"category": cat, "split": s,
                         "normal": int((part["y"] == 0).sum()),
                         "anomaly": int((part["y"] == 1).sum())})
    return pd.DataFrame(rows).pivot(index="category", columns="split",
                                    values=["normal", "anomaly"])


if __name__ == "__main__":
    print(split_table(), "\n")
    for cat in CATEGORIES:
        for size in [224, 64]:
            d = get_data(cat, size)
            print(f"{cat:9s} {size:3d}px  X {d['X'].shape}  masks {d['masks'].shape}  "
                  f"anomalies {d['y'].sum()}  defect-pixels in anomaly masks: "
                  f"{d['masks'][d['y'] == 1].mean() * 100:.2f}%")
        sanity_plot(cat, get_data(cat, 224))
        print()
    print("\nSanity plots ->", FIGS)
