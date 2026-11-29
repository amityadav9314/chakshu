"""
LESSON 01 - An image is just numbers
====================================

A computer does not "see" a picture. It sees a grid of numbers.

- A grayscale image is a 2D grid:  height x width. Each number is brightness, 0 (black) .. 255 (white).
- A color image is a 3D grid:      height x width x 3. The 3 numbers per pixel are Blue, Green, Red
  (OpenCV uses BGR order; most other libraries use RGB).

So a 640x480 webcam frame is 480 * 640 * 3 = 921,600 numbers. A machine learning model is a
function that takes these numbers and outputs other numbers (e.g. "box at x=120, y=40, 90% person").

Everything in Chakshu - resizing, padding, normalizing - is just math on this grid.

Run:  make learn N=01
"""

import cv2
import numpy as np

# ---- 1. Build an image by hand -------------------------------------------------------------
img = np.zeros((100, 200, 3), dtype=np.uint8)  # 100 rows (height), 200 columns (width), 3 colors
print("Shape (height, width, channels):", img.shape)
print("Total numbers in this tiny image:", img.size)

img[20:80, 30:90] = (255, 0, 0)  # rows 20..79, cols 30..89 -> Blue (B, G, R)
img[40:60, 120:180] = (0, 0, 255)  # a Red rectangle
print("Pixel at row 50, col 50 (inside blue square):", img[50, 50])
print("Pixel at row 5,  col 5  (background):        ", img[5, 5])

# ---- 2. Grayscale: 3 numbers -> 1 number per pixel ------------------------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("\nGrayscale shape:", gray.shape, "-> one brightness value per pixel")
print("Average brightness of the whole image:", round(float(gray.mean()), 1))
# The old src/archive/03_check_for_false_triggers.py used exactly this to find "too dark" images.

# ---- 3. Normalizing: models like small numbers ----------------------------------------------
# Neural networks train better with inputs around 0..1 instead of 0..255.
normalized = img.astype(np.float32) / 255.0
print("\nAfter /255 -> min", normalized.min(), "max", normalized.max())
# Chakshu does this in src/detectors/tflite_backend.py (_quantize_input).

# ---- 4. Resizing changes the grid size ------------------------------------------------------
small = cv2.resize(img, (50, 25))  # (width, height)!
print("\nResized to:", small.shape, "- the model sees less detail, but runs much faster")
# Chakshu shrinks frames to 320x320 for the Coral TPU. Small people far from the camera may vanish.

# ---- 5. Look at it --------------------------------------------------------------------------
big = cv2.resize(img, (800, 400), interpolation=cv2.INTER_NEAREST)
cv2.imshow("Lesson 01 - press any key", big)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ---- Try this -------------------------------------------------------------------------------
# 1. Draw a green square. What are the (B, G, R) numbers for green? For yellow?
# 2. Read a real photo: photo = cv2.imread("some.jpg"); print(photo.shape). How many numbers is it?
# 3. Make the image darker by multiplying by 0.5. What happens if you multiply by 2 (hint: uint8 overflow)?
# 4. Flip the image: img[:, ::-1]. This is "horizontal flip", a data augmentation used in training.
