"""
LESSON 02 - What "learning" actually means
==========================================

Forget neural networks for a moment. Here is ALL of machine learning in 4 steps:

1. MODEL:  a formula with adjustable numbers ("parameters" or "weights").
           Here: price = w * size + b        (w and b start as random guesses)
2. LOSS:   one number that says how wrong the model is on the data.
           Here: mean of (prediction - true_price)^2    ("mean squared error")
3. GRADIENT: for each parameter, "if I increase it a tiny bit, does the loss go up or down, and how fast?"
           That is the derivative (calculus). It points uphill.
4. UPDATE: move every parameter a small step DOWNHILL:   w = w - learning_rate * gradient
           Repeat thousands of times. The loss goes down. The model "learned".

That's it. YOLO in Chakshu does exactly this, just with ~3 million parameters instead of 2,
and a more complicated formula and loss. The "box_loss", "cls_loss" you saw in results.csv are step 2.

Run:  make learn N=02
"""

import numpy as np

rng = np.random.default_rng(0)

# ---- Fake data: house size (in 100 sq ft) -> price (in lakhs). True rule: price = 3*size + 10 ----
size = rng.uniform(5, 30, 100)
price = 3 * size + 10 + rng.normal(0, 4, 100)  # plus noise, like real life

# ---- 1. Model with random starting parameters ----
w, b = rng.normal(), rng.normal()
learning_rate = 0.001

print(f"Start: w={w:.2f}  b={b:.2f}   (true answer: w=3, b=10)\n")
for step in range(20001):
    prediction = w * size + b

    # ---- 2. Loss ----
    error = prediction - price
    loss = np.mean(error**2)

    # ---- 3. Gradients (derivative of the loss with respect to w and b) ----
    grad_w = np.mean(2 * error * size)
    grad_b = np.mean(2 * error)

    # ---- 4. Step downhill ----
    w -= learning_rate * grad_w
    b -= learning_rate * grad_b

    if step in (0, 10, 100, 1000, 5000, 20000):
        print(f"step {step:>5}  loss={loss:9.2f}  w={w:.3f}  b={b:.3f}")

print("\nThe model found w and b close to 3 and 10 WITHOUT being told the rule. It learned it from data.")
print(f"Prediction for a 2000 sq ft house (size=20): {w * 20 + b:.1f} lakhs")

# ---- Try this -------------------------------------------------------------------------------
# 1. Set learning_rate = 0.01. The loss explodes to inf/nan. Why? (steps too big -> jumps over the valley)
# 2. Set learning_rate = 0.00001. It learns, but very slowly. Finding a good learning rate is a real job.
# 3. Make the noise bigger (normal(0, 20)). Does it still find w=3? How far off is it?
# 4. In runs/detect/*/args.yaml find "lr0: 0.01" - that is YOLO's learning rate.
