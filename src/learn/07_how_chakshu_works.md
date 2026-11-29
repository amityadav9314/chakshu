# Lesson 07 — How Chakshu works, end to end

You now know every idea this project uses. Here is how they connect.

```
COCO photos + labels ──prepare──▶ YOLO dataset ──train──▶ best.pt ──export──▶ .onnx / int8 .tflite / _edgetpu.tflite
                                                                                          │
               camera / video ──▶ detect people in each frame ──▶ track (give IDs) ──▶ video + CSV
```

## Step 1 — Data (`make prepare`, `src/prepare_data.py`)
**COCO** is a public dataset: 118,000 photos where humans drew boxes around 80 kinds of objects.
We only want people, so we keep the `person` boxes and convert them to **YOLO format**: one `.txt` per image,
one line per person: `0 center_x center_y width height`, all divided by the image size so they are 0..1.

We also add ~10% photos with **no people** ("background"). Without them, the model never sees an empty
street and learns "there is always someone" → false alarms.

We split into **train** (the model learns from these) and **val** (we test on these, never trained on) — lesson 05.

## Step 2 — Training (`make train`, `src/train.py`)
We don't start from random weights. `yolov8n.pt` was already trained on all of COCO (it already knows people,
which is why `make webcam` works without training!). We **fine-tune** it: keep training on our data so it
specialises in people. This is **transfer learning** — much faster and better than starting from zero.

Each **epoch** = one pass over all training images. For every batch: forward → loss → backward → update
(lessons 02–04). YOLO's loss has three parts:
- `box_loss`: how far the predicted boxes are from the real ones (uses IoU, lesson 06).
- `cls_loss`: how wrong the "is this a person?" score is.
- `dfl_loss`: a refinement of box edges.

After each epoch it measures precision, recall, mAP50 on val (lesson 06) and saves the best as `best.pt`.

### The bug in the first training (a real lesson)
Open `runs/detect/chakshu_yolov8n/results.csv`. Every `box_loss`, `precision`, `mAP50` is **0**.
Ultralytics finds a label file by replacing `/images/` with `/labels/` in the image path. The old script
wrote labels to a folder it never looked in, so **every image looked like "no people"**. The model happily
learned "never predict anyone" — loss 0 because it was perfectly right about the wrong labels.
It trained 2+ hours on garbage and reported nothing wrong.

Lessons: **look at your data and your metrics, not just "training finished"**. A loss of exactly 0 is a
red flag, not a success. And validation used the same images as training, so even good numbers would have lied.

## Step 3 — Export (`make export`, `src/export.py`)
`best.pt` needs PyTorch (big). For small devices we convert it:
- **ONNX** — a standard format many runtimes can run.
- **int8 TFLite** — **quantization**: weights stored as 8-bit integers (-128..127) instead of 32-bit floats.
  4× smaller, much faster, tiny accuracy loss. Needs a few "calibration" images to pick the scale.
- **Edge TPU** — the int8 model compiled for the Coral chip, which only does int8 math, but does it very fast
  and at ~2 watts.

## Step 4 — Detection (`src/detectors/`)
For each frame:
1. **Letterbox**: resize to 320×320 (or 640) keeping the shape, fill the rest with gray (lesson 01).
2. Convert pixels to the model's number format (0..1 floats, or int8 for the TPU).
3. Run the model → thousands of candidate boxes.
4. Confidence filter + **NMS** → final boxes (lesson 06).
5. Undo the letterbox so boxes line up with the original frame.

Three **backends** do step 3 differently — Ultralytics (GPU/CPU), TFLite (CPU), Edge TPU (Coral) —
and `auto` picks the best one available. Steps 1, 2, 4, 5 for TFLite/TPU are in `postprocess.py`.

## Step 5 — Tracking (`src/tracking.py`)
Detection only says "a person is here" in *this* frame. **Tracking** links boxes across frames:
"this box is the same person as #3 in the last frame". ByteTrack does it by predicting where each person
moves next (a Kalman filter) and matching new boxes to predictions by IoU. That's how we count *unique* people
and know how long each one stayed — the `tracks.csv` log.

## Where to go from here
- Run `make webcam`, then change `--conf` / `--iou` and watch the effect.
- Record 10 minutes of real CCTV, label ~300 frames (Label Studio or CVAT), add them to training,
  and compare mAP50 before vs after. That single experiment will teach you more than any tutorial.
- Then pick a project from `src/learn/README.md`.
