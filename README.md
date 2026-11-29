# Chakshu (चक्षु)

**Chakshu** (Sanskrit for "Eye") detects and tracks people in CCTV footage. It runs:

- **without an Edge TPU** — on a GPU (NVIDIA CUDA, AMD ROCm, Apple MPS) or plain CPU, and
- **with a Google Coral USB Edge TPU** — e.g. a Raspberry Pi + Coral as a low-power camera box.

With `--backend auto` (the default) it uses the Coral if one is plugged in and falls back to GPU/CPU otherwise.

## Setup
Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

| Machine | Command |
| --- | --- |
| Training / GPU box | `make setup` |
| Edge device (Pi + Coral, or CPU-only) | `make setup-edge` |
| Both | `make setup-all` |

All `make` targets pass `--native-tls` to uv so they work behind TLS-inspecting proxies.

### Coral USB Edge TPU driver
The Edge TPU also needs the `libedgetpu` driver on the host:

- **Debian / Ubuntu / Raspberry Pi OS:** add the [Coral apt repo](https://coral.ai/docs/accelerator/get-started/) and `sudo apt install libedgetpu1-std`
  (`libedgetpu1-max` for higher clock, runs hotter).
- **macOS:** install the Edge TPU runtime from the same Coral page.
- If you get delegate/segfault errors with newer TFLite runtimes, use a matching build from
  [feranick/libedgetpu](https://github.com/feranick/libedgetpu/releases).

Unplug and replug the Coral after installing the driver, then run `make check`.

## Usage
```bash
uv run python main.py check                      # which backends work here, and what auto picks
uv run python main.py prepare                    # COCO 2017 -> person-only YOLO dataset
uv run python main.py train --epochs 50          # train YOLOv8n person detector
uv run python main.py export --format all        # models/chakshu.onnx, chakshu_int8.tflite, chakshu_edgetpu.tflite
uv run python main.py track --source cctv.mp4 --output out.mp4 --log tracks.csv
```

Every command takes `--help`.

### Tracking
```bash
# Video file, auto backend
uv run python main.py track --source cctv.mp4 --output out.mp4 --log tracks.csv

# RTSP camera on the Coral, live window (press q to quit)
uv run python main.py track --source "rtsp://user:pass@192.168.1.10/stream1" --backend edgetpu --show

# Webcam on GPU/CPU, every 2nd frame
uv run python main.py track --source 0 --backend ultralytics --vid-stride 2 --show
```

- Each person gets a stable ID (ByteTrack). The overlay shows FPS, people in view and total unique people.
- `--log` writes one CSV row per person: first/last seen (wall clock and video time), duration, frames, confidence.
- Streams reconnect automatically if the camera drops.
- Without a trained model, the Ultralytics backend uses the COCO-pretrained `yolov8n.pt` (person class), so tracking works out of the box.

### Perimeter intrusion alarm
```bash
make zone SOURCE="rtsp://user:pass@192.168.1.10/stream1"   # click the corners of the restricted area, press s
make guard SOURCE="rtsp://user:pass@192.168.1.10/stream1"  # alarm when a person enters it
make guard SOURCE=... WEBHOOK=https://ntfy.sh/my-secret-topic   # + phone notification (ntfy app)
make guard-headless SOURCE=... BACKEND=edgetpu             # on a Raspberry Pi + Coral, no window
```

- Only **people** trigger it, and only after being inside for `--alarm-after` seconds (default 0.5), so a single bad frame does not.
- A person is "inside" when their **feet** (bottom-centre of the box) are in the zone. For a camera looking straight down, use `--anchor center`.
- One alarm per person per entry; they must be out of the zone for 3 s before re-entering alarms again.
- Every alarm saves a snapshot and a row in `alarms/events.csv`, plays a sound, and optionally POSTs to `--webhook`.
- Zones are stored normalized (0..1) in `zones.json`: draw them on your laptop, copy the file to the Pi.

### Identify objects in photos (80 COCO classes)
A second model recognises all 80 COCO object types (person, dog, cat, car, bicycle, cup, laptop, ...):

```bash
make detect IMAGE=photo.jpg          # or a folder; annotated copies go to runs/detect_images/
make pipeline-coco80                 # build your own: prepare-coco80 -> train-coco80 -> export-coco80
make train-coco80-scratch EPOCHS=300 # or train from random weights (days on one GPU)
```

Until you train it, `detect` uses the COCO-pretrained `yolov8n.pt`.

### Backends
| `--backend` | Runs on | Model (default) |
| --- | --- | --- |
| `ultralytics` | GPU or CPU | `runs/detect/chakshu/weights/best.pt`, else `yolov8n.pt` |
| `edgetpu` | Coral USB Edge TPU | `models/chakshu_edgetpu.tflite` |
| `tflite` | CPU, no PyTorch needed | `models/chakshu_int8.tflite` |
| `auto` | Edge TPU → GPU/CPU → TFLite CPU | |

### Deploying to a Raspberry Pi + Coral
1. On the Linux x86_64 training box: `uv run python main.py export --format all` (the Edge TPU compiler only runs there).
2. Copy the repo and `models/` to the Pi, run `make setup-edge`, install `libedgetpu`.
3. `uv run python main.py track --source rtsp://... --log tracks.csv`

## Data
Paths are set in `src/constants.py`; override the data root with `CHAKSHU_DATA_ROOT=/path/to/Data`.
`prepare` expects COCO 2017 under `<data root>/COCO_TD/` and writes the YOLO dataset to `<data root>/chakshu_person/`
(images are symlinked, not copied). If `val2017` is missing, 5% of `train2017` is held out for validation.

## Project Structure
- [ARCH.md](ARCH.md): architecture, context and rules.
- `main.py`: command line entry point.
- `src/prepare_data.py`, `src/train.py`, `src/export.py`: data → model → deployable models.
- `src/track.py`, `src/tracking.py`: the CCTV tracking app.
- `src/detectors/`: Ultralytics, TFLite CPU and Edge TPU backends behind one interface.
- `src/check.py`: hardware / backend report.
- [`src/learn/`](src/learn/README.md): ML lessons from zero to how Chakshu works, plus 10 project ideas. Start with `make learn N=01`.
