"""Load the saved fine-tuned ResNet-18 (T5) and classify one photo -> material + German bin.
Answers "unsure" when the top probability is below the threshold.
Run: python trash/predict.py path/to/photo.jpg
"""
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18

from tdata import ROOT, normalize, load_split

BINS = {"Cardboard": "Altpapier (blue bin)", "Paper": "Altpapier (blue bin)",
        "Glass": "Altglas (glass container)", "Plastic": "Gelber Sack / Gelbe Tonne",
        "Metal": "Gelber Sack / Gelbe Tonne", "Food Organics": "Biotonne",
        "Vegetation": "Biotonne", "Textile Trash": "Altkleider or Restmuell",
        "Miscellaneous Trash": "Restmuell (grey bin)"}
THRESHOLD = 0.8


def load_model(n_classes, path=ROOT / "models" / "T5_ResNet_finetuned.pt"):
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, n_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def predict(model, path, classes):
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = torch.from_numpy(normalize(np.array(img, dtype=np.uint8)[None]))
    probs = torch.softmax(model(x), dim=1)[0].numpy()
    order = probs.argsort()[::-1]
    for k in order[:3]:
        print(f"  {classes[k]:20s} {probs[k]:.2f}")
    best = classes[order[0]]
    if probs[order[0]] < THRESHOLD:
        print(f"-> unsure ({probs[order[0]]:.2f} < {THRESHOLD}), please check")
    else:
        print(f"-> {best} ({probs[order[0]]:.2f}) -> {BINS[best]}")


if __name__ == "__main__":
    _, classes = load_split()
    model = load_model(len(classes))
    for p in sys.argv[1:]:
        print(p)
        predict(model, p, classes)
