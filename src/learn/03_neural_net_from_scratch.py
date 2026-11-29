"""
LESSON 03 - A neural network, by hand
=====================================

Lesson 02 learned a straight line. But most real problems are not straight lines.
Here: points inside a circle are class 1, points outside are class 0. No straight line can separate them.

A NEURAL NETWORK is just lesson 02 stacked in layers, with a bend in between:

    input (x, y)  ->  [16 neurons: tanh(x*w + b)]  ->  [1 neuron: sigmoid(h*w + b)]  ->  probability of "inside"
                       "hidden layer"                    "output layer"

- Each neuron = weighted sum of its inputs + bias, then an "activation" (tanh, sigmoid, relu).
- The activation is the bend. Without it, 10 layers would still only be one straight line.
- BACKPROPAGATION = the chain rule from calculus, used to compute the gradient of the loss for EVERY
  weight, going backwards from the output to the input. Then it's the same "step downhill" as lesson 02.

Read the backward pass slowly - this is the most important code in all of deep learning.
PyTorch (lesson 04) does this part for you automatically.

Run:  make learn N=03
"""

import numpy as np

rng = np.random.default_rng(0)

# ---- Data: 400 random points, label 1 if inside a circle ----
N = 400
X = rng.uniform(-1, 1, (N, 2))
y = ((X**2).sum(axis=1) < 0.5).astype(np.float64).reshape(-1, 1)
print(f"{N} points, {int(y.sum())} inside the circle\n")

# ---- Parameters ----
HIDDEN = 16
W1 = rng.normal(0, 1, (2, HIDDEN))
b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 1, (HIDDEN, 1))
b2 = np.zeros(1)
learning_rate = 0.5


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


for epoch in range(3001):
    # ---- Forward pass: input -> prediction ----
    z1 = X @ W1 + b1  # (N, 16) weighted sums
    h = np.tanh(z1)  # (N, 16) the bend
    z2 = h @ W2 + b2  # (N, 1)
    p = sigmoid(z2)  # (N, 1) probability of "inside"

    # ---- Loss: binary cross-entropy (punishes confident wrong answers heavily) ----
    eps = 1e-9
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

    # ---- Backward pass: chain rule, from the output back to the input ----
    dz2 = (p - y) / N  # d loss / d z2  (sigmoid + cross-entropy simplify to this)
    dW2 = h.T @ dz2  # d loss / d W2
    db2 = dz2.sum(axis=0)
    dh = dz2 @ W2.T  # push the error back into the hidden layer
    dz1 = dh * (1 - h**2)  # derivative of tanh is (1 - tanh^2)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)

    # ---- Update: step downhill, exactly like lesson 02 ----
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 500 == 0:
        accuracy = np.mean((p > 0.5) == y)
        print(f"epoch {epoch:>4}  loss={loss:.4f}  accuracy={accuracy:.1%}")

# ---- See what it learned: its prediction on a grid (# = inside, . = outside) ----
print("\nWhat the network thinks (# = inside circle):")
for gy in np.linspace(1, -1, 21):
    row = ""
    for gx in np.linspace(-1, 1, 41):
        prob = sigmoid(np.tanh(np.array([gx, gy]) @ W1 + b1) @ W2 + b2)[0]
        row += "#" if prob > 0.5 else "."
    print("   " + row)
print("\nNobody told it 'circle'. It discovered the shape from 400 labelled points.")

# ---- Try this -------------------------------------------------------------------------------
# 1. HIDDEN = 2. Can it still make a circle? (too few neurons = "underfitting")
# 2. Replace np.tanh with no activation (h = z1) and fix the derivative (dz1 = dh). Accuracy drops - why?
# 3. Change the label to a square: (abs(X).max(axis=1) < 0.6). Does the grid show a square?
# 4. YOLOv8n has ~3,000,000 of these weights. Same idea, just much bigger.
