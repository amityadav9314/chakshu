"""
LESSON 06 - From "what is it?" to "where is it?": object detection
==================================================================

Lesson 05 was CLASSIFICATION: one image -> one label.
DETECTION (what Chakshu does) is: one image -> MANY boxes, each with a label and a confidence.

A YOLO model outputs thousands of candidate boxes per image (2100 at 320x320, 8400 at 640x640).
Each candidate is: [center_x, center_y, width, height, score for each class].
Then we clean them up:

1. CONFIDENCE THRESHOLD - throw away boxes with a low score (Chakshu: --conf 0.35).
2. IoU (Intersection over Union) - how much two boxes overlap: 0 = not at all, 1 = identical.
3. NMS (Non-Maximum Suppression) - many candidates fire on the same person. Keep the best one,
   delete others that overlap it with IoU > 0.5 (Chakshu: --iou 0.5).

And to MEASURE a detector:
- A prediction is CORRECT (true positive) if its IoU with a real person's box is >= 0.5.
- PRECISION = of the boxes I drew, how many were real people?      (low = false alarms)
- RECALL    = of the real people, how many did I find?             (low = missed people)
- mAP50     = precision averaged over all recall levels, at IoU 0.5. The main score in results.csv.

This lesson uses the real functions from src/detectors/postprocess.py.

Run:  make learn N=06
"""

import cv2
import numpy as np

from src.detectors.postprocess import decode_yolo, nms


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Boxes as [x1, y1, x2, y2] (top-left and bottom-right corners)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


# ---- 1. IoU ----
person = np.array([100, 50, 180, 250], float)
print("IoU examples (real box = [100, 50, 180, 250]):")
for name, box in [
    ("same box      ", [100, 50, 180, 250]),
    ("shifted a bit ", [110, 60, 190, 260]),
    ("half overlap  ", [140, 50, 220, 250]),
    ("far away      ", [300, 50, 380, 250]),
]:
    print(f"  {name} IoU = {iou(person, np.array(box, float)):.2f}")

# ---- 2. A fake raw YOLO output: 6 candidate boxes (cx, cy, w, h, person_score) ----
candidates = np.array(
    [
        [140, 150, 80, 200, 0.92],  # person A - best box
        [145, 155, 80, 195, 0.85],  # person A - duplicate
        [135, 148, 85, 205, 0.60],  # person A - another duplicate
        [320, 170, 70, 180, 0.78],  # person B
        [325, 165, 72, 185, 0.40],  # person B - weak duplicate
        [500, 60, 30, 30, 0.20],  # noise - low confidence
    ],
    np.float32,
)
raw = candidates.T[None]  # the real model output shape is (1, 5, N)
print(f"\nRaw candidates: {len(candidates)}")

dets = decode_yolo(raw, (320, 640), conf_threshold=0.35, iou_threshold=0.5)
print(f"After confidence >= 0.35 and NMS: {len(dets)} people")
for box, conf in zip(dets.xyxy, dets.confidence):
    print(f"  box {box.round().astype(int).tolist()}  confidence {conf:.2f}")

# NMS directly, to see which candidates it keeps:
xyxy = np.column_stack(
    [candidates[:, 0] - candidates[:, 2] / 2, candidates[:, 1] - candidates[:, 3] / 2,
     candidates[:, 0] + candidates[:, 2] / 2, candidates[:, 1] + candidates[:, 3] / 2]
)
print("NMS keeps candidate numbers:", nms(xyxy, candidates[:, 4], 0.5).tolist(), "(before the confidence filter)")

# ---- 3. Precision and recall ----
truth = [np.array([100, 50, 180, 250], float), np.array([285, 80, 355, 260], float), np.array([420, 100, 470, 230], float)]
matched = set()
true_pos = 0
for box in dets.xyxy:
    ious = [iou(box, t) for t in truth]
    best = int(np.argmax(ious))
    if ious[best] >= 0.5 and best not in matched:
        matched.add(best)
        true_pos += 1
precision = true_pos / len(dets)
recall = true_pos / len(truth)
print(f"\nThere are {len(truth)} real people; the detector drew {len(dets)} boxes, {true_pos} correct.")
print(f"precision = {precision:.2f}  (no false alarms)")
print(f"recall    = {recall:.2f}  (it missed the 3rd person - the model never proposed a box there)")

# ---- 4. Draw it: green = real people, red = all candidates, blue = final detections ----
canvas = np.full((320, 640, 3), 40, np.uint8)
def draw(box, color, thickness):
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)


for box in xyxy:
    draw(box, (0, 0, 180), 1)
for box in truth:
    draw(box, (0, 200, 0), 2)
for box in dets.xyxy:
    draw(box, (255, 128, 0), 2)
cv2.putText(canvas, "green=truth  red=candidates  blue=after NMS", (10, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.imshow("Lesson 06 - press any key", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ---- Try this -------------------------------------------------------------------------------
# 1. conf_threshold=0.1 -> the noise box appears: precision drops (false alarm), recall same.
# 2. conf_threshold=0.9 -> only one box: precision 1.0 but recall drops. That's the trade-off you tune.
# 3. iou_threshold=0.95 -> NMS barely removes anything: duplicates on the same person.
# 4. Run `make webcam` and change --conf in the Makefile. Watch false alarms vs missed people.
