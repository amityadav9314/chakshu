"""
LESSON 05 - A CNN that learns to see shapes
===========================================

For images, we don't use plain nn.Linear layers. We use CONVOLUTIONS (Conv2d):
a small 3x3 filter slides over the image and looks for a local pattern (an edge, a corner, a curve).

- Layer 1 filters learn edges.  Layer 2 combines edges into corners/curves.  Layer 3 into whole shapes.
- MaxPool shrinks the image by 2 after each block, so deeper layers see a bigger area.
- YOLO's "backbone" is exactly this idea with ~50 layers; it looks for "head", "shoulders", "legs"
  and combines them into "person".

This lesson also teaches the 2 most important habits in ML:
- TRAIN / VALIDATION split: you test on images the model NEVER trained on. Otherwise you are
  measuring memory, not learning. (The first Chakshu training used the same images for both!)
- OVERFITTING: train accuracy keeps going up but validation accuracy stops or drops.

We generate our own images (circles, squares, triangles), so nothing needs downloading.

Run:  make learn N=05
"""

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ["circle", "square", "triangle"]
SIZE = 64
rng = np.random.default_rng(0)
torch.manual_seed(0)


def make_image(label: int) -> np.ndarray:
    img = np.zeros((SIZE, SIZE), np.uint8)
    r = int(rng.integers(8, 20))
    cx, cy = (int(v) for v in rng.integers(r, SIZE - r, 2))
    if label == 0:
        cv2.circle(img, (cx, cy), r, 255, -1)
    elif label == 1:
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), 255, -1)
    else:
        pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
        cv2.fillPoly(img, [pts], 255)
    noise = rng.normal(0, 25, img.shape)  # make it harder, like a grainy CCTV camera
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_dataset(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    labels = rng.integers(0, 3, n)
    images = np.stack([make_image(int(label)) for label in labels])
    x = torch.from_numpy(images).float().unsqueeze(1) / 255.0  # (n, 1 channel, 64, 64), values 0..1
    return x, torch.from_numpy(labels).long()


x_train, y_train = make_dataset(1500)
x_val, y_val = make_dataset(300)  # separate images the model never trains on
print(f"train: {len(x_train)} images   validation: {len(x_val)} images   shape of one: {tuple(x_train[0].shape)}")

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64 -> 32, finds edges
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 -> 16, finds corners/curves
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8, finds shape parts
    nn.Flatten(),  # 32 * 8 * 8 = 2048 numbers
    nn.Linear(32 * 8 * 8, 64), nn.ReLU(),
    nn.Linear(64, len(CLASSES)),  # one score per class
).to(device)
print("parameters:", sum(p.numel() for p in model.parameters()), " device:", device, "\n")

loss_fn = nn.CrossEntropyLoss()  # the standard loss for "pick one of N classes"
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
BATCH = 64


def accuracy(x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(x.to(device)).argmax(dim=1).cpu()
    model.train()
    return (preds == y).float().mean().item()


for epoch in range(1, 9):
    order = torch.randperm(len(x_train))  # shuffle every epoch
    for i in range(0, len(order), BATCH):  # "mini-batches": small groups of images per step
        idx = order[i : i + BATCH]
        xb, yb = x_train[idx].to(device), y_train[idx].to(device)
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(
        f"epoch {epoch}  last loss={loss.item():.3f}  "
        f"train acc={accuracy(x_train, y_train):.1%}  val acc={accuracy(x_val, y_val):.1%}"
    )

# ---- Look at some predictions on validation images ----
model.eval()
with torch.no_grad():
    preds = model(x_val[:12].to(device)).argmax(dim=1).cpu()
tiles = []
for img, pred, true in zip(x_val[:12], preds.tolist(), y_val[:12].tolist()):
    tile = cv2.cvtColor((img[0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    tile = cv2.resize(tile, (160, 160), interpolation=cv2.INTER_NEAREST)
    color = (0, 200, 0) if pred == true else (0, 0, 255)  # green = correct, red = wrong
    cv2.putText(tile, CLASSES[pred], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    tiles.append(tile)
grid = np.vstack([np.hstack(tiles[i : i + 6]) for i in (0, 6)])
cv2.imshow("Lesson 05 - predictions on unseen images (press any key)", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ---- Try this -------------------------------------------------------------------------------
# 1. Use only 60 training images (make_dataset(60)). Train acc -> 100%, val acc much lower = OVERFITTING.
# 2. Increase the noise to 80. Harder to see -> lower accuracy. This is why night CCTV is hard.
# 3. Remove the 3rd Conv block (and change Linear to 16 * 16 * 16). Better or worse?
# 4. Add a 4th class "ellipse" with cv2.ellipse.
