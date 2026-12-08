# AI-Based Waste Sorting: when is deep learning really needed?

SbA group project · AI & Deep Learning (Prof. Ziekow) · Hochschule Furtwangen (HFU) · WiSe 2026/27

We classify **one waste item from one photo into 9 materials** and compare a strong
**classical ML baseline** (hand-crafted features + XGBoost) with a **ladder of neural networks**
from the lectures (MLP → CNN → transfer learning). Each experiment changes one thing, so we can
explain where every improvement comes from.

**Feasibility result (Presentation 1):** a fine-tuned ResNet-18 reaches **0.905 macro-F1** on the
held-out test set, **+15 points over the classical baseline (0.758)**, at the same inference time
(about 2.6 ms per photo on a MacBook Air). Neural networks trained from scratch are worse than the
classical baseline, even with augmentation. Transfer learning is what makes the difference.

---

## Dataset: RealWaste

| | |
|---|---|
| Source | Single, Iranmanesh & Raad (2023), UCI ML Repository, doi:10.24432/C5SS4G |
| Content | 4,752 colour photos of single waste items, taken at a real landfill (Whyte's Gully, Wollongong, Australia), 524×524 px |
| Classes | Cardboard 461 · Food Organics 411 · Glass 420 · Metal 790 · Miscellaneous Trash 495 · Paper 500 · Plastic 921 · Textile Trash 318 · Vegetation 436 |
| Licence | CC BY 4.0, free, no account needed |
| Download used | Hugging Face mirror `shahzaibvohra/realwaste` (same 4,752 images; the UCI download was very slow) |

![Three example photos per class](results/figures/trash_sanity.png)

**Why RealWaste and not TrashNet (our original proposal)?** TrashNet photos show clean items on a
white background, so a model may learn the studio setting instead of the material. RealWaste shows
real, dirty, crumpled items on landfill floors, closer to a real sorting line.

**Split:** no official split exists, so we use a stratified 70 % fit / 15 % validation / 15 % test
split with a fixed seed (42). Validation is used only for early stopping; the test set (713 photos)
is used once, at the end.

**Main metric:** macro-F1 (every class counts equally, because the classes are imbalanced), plus
accuracy, recall per class and milliseconds per image.

## Experiment ladder

| Exp. | Model | Changes one thing | Lecture topic |
|---|---|---|---|
| T0 | Hand-crafted features (HSV colour histogram, HOG, LBP; 1,372 numbers) + XGBoost | classical baseline | "Beat XGBoost" |
| T1 | MLP on raw 64×64 pixels | first neural net | MLP basics |
| T2 | SimpleCNN from scratch (4 conv blocks), 224×224 | convolutions | CNNs |
| T3 | Same SimpleCNN + augmentation (flips, 90° rotations, brightness ±20 %) | augmentation | Overfitting |
| T4 | ResNet-18 pretrained on ImageNet, frozen, new linear head | ImageNet features | Transfer learning |
| T5 | ResNet-18 fine-tuned (all layers, lr 1e-4) + flip augmentation | adapt all layers | Fine-tuning |

All neural nets: PyTorch, Adam, cross-entropy loss, mini-batches of 32, early stopping on
validation loss (best weights restored), Apple MPS GPU.

## Results (test set, 713 photos)

| Exp. | Model | Accuracy | Macro-F1 | ms / image |
|---|---|---|---|---|
| T1 | MLP | 0.485 | 0.445 | 0.04 |
| T2 | SimpleCNN from scratch | 0.624 | 0.617 | 0.9 |
| T3 | SimpleCNN + augmentation | 0.718 | 0.718 | 1.0 |
| T0 | **Classical: features + XGBoost** | 0.770 | 0.758 | 2.6 |
| T4 | ResNet-18 frozen | 0.811 | 0.801 | 2.6 |
| T5 | **ResNet-18 fine-tuned** | **0.905** | **0.905** | 2.6 |

![Macro-F1 per experiment](results/figures/trash_ladder.png)

**Recall per class, classical vs. fine-tuned ResNet:**

| Class | T0 classical | T5 fine-tuned | Gain |
|---|---|---|---|
| Textile Trash | 0.46 | 0.79 | +33 |
| Miscellaneous Trash | 0.53 | 0.80 | +27 |
| Glass | 0.71 | 0.97 | +25 |
| Paper | 0.71 | 0.88 | +17 |
| Cardboard | 0.81 | 0.93 | +12 |
| Metal | 0.82 | 0.90 | +8 |
| Plastic | 0.85 | 0.92 | +7 |
| Food Organics | 0.90 | 0.95 | +5 |
| Vegetation | 0.97 | 0.98 | +2 |

![Recall per class](results/figures/trash_per_class.png)

**What we learn**
1. **From scratch is not enough.** With about 3,300 training photos the MLP (0.445) and the
   SimpleCNN (0.617) stay below the classical baseline; the SimpleCNN's validation loss rises after
   epoch 4 (overfitting). Convolutions still beat the MLP clearly.
2. **Augmentation fights overfitting.** The same SimpleCNN with flips, rotations and brightness
   changes reaches 0.718 (+10 points), but still stays below classical (0.758).
3. **Transfer learning is the key.** Frozen ImageNet features already beat classical (0.801);
   fine-tuning all layers reaches 0.905.
4. **The gain is largest where hand-crafted features fail:** glass is transparent (a colour
   histogram mostly sees the floor), textiles and miscellaneous trash come in any colour and shape.
5. **Remaining confusions** (T5): textile → miscellaneous trash 12 %, metal ↔ plastic 5 %,
   paper ↔ cardboard 4 %.

![Confusion matrix of the fine-tuned ResNet-18](results/figures/trash_confusion_T5_ResNet_finetuned.png)

## Limitations and plan for the final presentation

| Limitation | Next step |
|---|---|
| One run per model | 3 seeds, mean ± std |
| SimpleCNN overfits (augmentation helped: +10) | stronger augmentation, dropout, weight decay, one at a time |
| Backgrounds differ between photos | Grad-CAM: does the model look at the item or the floor? |
| Small classes (textile, misc.) are weakest | class-weighted loss, error analysis of the most confident mistakes |
| One dataset, own split | test on our own phone photos (~60, never used for training) |
| Real sorting lines are messier | robustness test (blur, darker, brighter); learning curve (how many photos are needed) |
| Demo | photo → material → German bin, answering "unsure" below a confidence threshold chosen on validation |

## How to reproduce

Tested on macOS (Apple Silicon), Python 3.12, [uv](https://github.com/astral-sh/uv).

```
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
hf download shahzaibvohra/realwaste --repo-type dataset --local-dir data/realwaste/hf
bash trash/run_trash.sh 2>&1 | tee results/trash_run.log
```

`xgboost` on macOS may need `brew install libomp`. The full run takes about 30–40 minutes on a
MacBook Air. Every result is written to `results/trash/` as soon as it is finished.

## Repository layout

```
trash/            waste sorting (main project)
  tdata.py        RealWaste loading, stratified split, image cache, sanity plot
  tclassical.py   T0: hand-crafted features + XGBoost
  tnets.py        T1-T5: MLP, SimpleCNN, ResNet-18 (frozen / fine-tuned), training loop
  tmetrics.py     accuracy, macro-F1, recall per class, saved per experiment
  tsummary.py     results table + confusion matrices
  tcharts.py      result charts
  run_trash.sh    runs everything in order
src/              shared code (features, models, normalisation) + earlier VisA exploration
results/trash/    one CSV per experiment + per-image predictions
results/figures/  all figures
```

## Earlier exploration: industrial defect detection (VisA)

Before settling on waste sorting we ran the same kind of ladder on the VisA anomaly-detection
dataset (Zou et al., ECCV 2022, CC BY 4.0; 12 categories, official `2cls_highshot` split).
Code: `src/` and `run_all.sh`; results: `results/E*_*.csv`, `results/summary.csv`.

On these controlled, aligned factory photos the classical baseline was already very strong
(mean image AUROC 0.965) and a fine-tuned ResNet-18 only matched it (0.970). A normal-only
PatchCore-style model (no defect photos in training) beat a normal-only classical baseline in
10 of 12 categories (0.878 vs. 0.834). Because deep learning brought much less on VisA than on
messy real-world waste photos, we chose waste sorting as our project.

## References

- Single, S., Iranmanesh, S., Raad, R. (2023). RealWaste [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G
- Single, S., Iranmanesh, S., Raad, R. (2023). RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning. *Information*, 14(12), 633. https://doi.org/10.3390/info14120633
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.
- Dalal, N., Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR.
- Ojala, T., Pietikäinen, M., Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. IEEE TPAMI.
- Zou, Y. et al. (2022). SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA). ECCV.

## AI-use statement

We used Claude (Anthropic) as an assistant for drafting code, explaining concepts and drafting
slides. All experiments were run, checked and interpreted by the team.
