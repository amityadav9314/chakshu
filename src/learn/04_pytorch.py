"""
LESSON 04 - PyTorch: the same thing, without writing the calculus
=================================================================

PyTorch gives you three things:

1. TENSORS  - like NumPy arrays, but they can live on a GPU (CUDA, AMD ROCm, Apple "mps").
2. AUTOGRAD - it records every operation you do, and `loss.backward()` computes ALL the
              gradients for you. No more hand-written backward pass from lesson 03.
3. BUILDING BLOCKS - nn.Linear, nn.Conv2d, optimizers (SGD, Adam), loss functions.

Ultralytics (YOLO), which Chakshu uses for training, is built on PyTorch.

Run:  make learn N=04
"""

import torch
from torch import nn

torch.manual_seed(0)

# ---- 1. Autograd on a tiny example ----
x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2 * x  # dy/dx = 2x + 2 = 8 at x=3
y.backward()
print("Autograd: d(x^2 + 2x)/dx at x=3 =", x.grad.item(), "(expected 8)\n")

# ---- 2. Pick the fastest device available ----
if torch.cuda.is_available():
    device = "cuda"  # NVIDIA, or AMD on a ROCm build
elif torch.backends.mps.is_available():
    device = "mps"  # Apple GPU
else:
    device = "cpu"
print("Using device:", device)

# ---- 3. Lesson 03's circle problem, in PyTorch ----
X = torch.rand(400, 2) * 2 - 1
y = ((X**2).sum(dim=1) < 0.5).float().unsqueeze(1)
X, y = X.to(device), y.to(device)

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.Tanh(),
    nn.Linear(16, 1),  # outputs a raw score; the loss below applies sigmoid itself
).to(device)
print(model)
print("Number of parameters:", sum(p.numel() for p in model.parameters()), "\n")

loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy, like lesson 03
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)  # a smarter "step downhill"

# ---- The training loop. Every PyTorch project has this same shape. ----
for epoch in range(501):
    logits = model(X)  # 1. forward
    loss = loss_fn(logits, y)  # 2. loss
    optimizer.zero_grad()  #    clear old gradients
    loss.backward()  # 3. backward (autograd!)
    optimizer.step()  # 4. update

    if epoch % 100 == 0:
        accuracy = ((logits > 0) == y).float().mean().item()
        print(f"epoch {epoch:>3}  loss={loss.item():.4f}  accuracy={accuracy:.1%}")

# ---- Using the trained model ("inference") ----
model.eval()
with torch.no_grad():  # no gradients needed when just predicting -> faster
    test = torch.tensor([[0.0, 0.0], [0.9, 0.9]], device=device)
    probs = torch.sigmoid(model(test)).squeeze(1).tolist()
print(f"\nP(inside) for the centre (0,0): {probs[0]:.2f}   for the corner (0.9,0.9): {probs[1]:.2f}")

# ---- Try this -------------------------------------------------------------------------------
# 1. Replace Adam with torch.optim.SGD(model.parameters(), lr=0.5). Faster or slower?
# 2. Add another layer: nn.Linear(16, 16), nn.Tanh() in the middle. Does it help?
# 3. Save and load: torch.save(model.state_dict(), "m.pt"). Chakshu's best.pt is the same idea.
