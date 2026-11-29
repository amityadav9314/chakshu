SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(PATH)

# Use the OS certificate store (needed behind corporate proxies / TLS inspection).
UV := uv --native-tls
RUN := $(UV) run python main.py

# ---- Settings you can override: make track SOURCE=cctv.mp4 BACKEND=edgetpu ----
# SOURCE:  webcam index, video file, or rtsp:// URL
# BACKEND: auto | ultralytics | tflite | edgetpu
# OUTPUT:  annotated video written by `make record` / `make track`
# LOG:     per-person CSV written by `make record` / `make track`
# EPOCHS:  training epochs
# IMAGE:   photo or folder for `make detect`
# ZONES:   perimeter zones file for `make zone` / `make guard`
# WEBHOOK: optional alert URL for `make guard`, e.g. https://ntfy.sh/<your-secret-topic>
SOURCE ?= 0
IMAGE ?= photo.jpg
ZONES ?= zones.json
WEBHOOK ?=
BACKEND ?= auto
OUTPUT ?= out.mp4
LOG ?= tracks.csv
EPOCHS ?= 50

.DEFAULT_GOAL := help
.PHONY: help uv lock setup setup-edge setup-all check \
        webcam record track webcam-tflite webcam-tpu zone guard guard-headless \
        prepare train export export-tflite export-edgetpu pipeline learn \
        detect webcam-detect webcam-detect-quiet prepare-coco80 train-coco80 train-coco80-scratch export-coco80 pipeline-coco80

## help: show this list
help:
	@echo "Usage: make <target> [SOURCE=... IMAGE=... BACKEND=... OUTPUT=... LOG=... EPOCHS=...]"
	@echo
	@grep -E '^## ' $(MAKEFILE_LIST) | sed -e 's/^## //' | \
		awk '{ i = index($$0, ":"); printf "  %-16s %s\n", substr($$0, 1, i - 1), substr($$0, i + 2) }'

# ============================== Install ==============================

uv:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "uv not found. Installing..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	else \
		echo "uv is already installed."; \
	fi

## lock: re-resolve dependencies into uv.lock (after editing pyproject.toml)
lock: uv
	$(UV) lock

## setup: install for training / GPU / CPU (Mac, Ubuntu training box)
setup: uv
	$(UV) sync --extra train

## setup-edge: install for edge device only (Raspberry Pi + Coral, no PyTorch)
setup-edge: uv
	$(UV) sync --extra edgetpu

## setup-all: install everything (with and without Edge TPU)
setup-all: uv
	$(UV) sync --extra train --extra edgetpu

## check: show which backends work here (GPU / TFLite CPU / Edge TPU) and what auto picks
check:
	$(RUN) check

# ============================== Run (tracking) ==============================

## webcam: live webcam, auto backend, window only (press q to quit)
webcam:
	$(RUN) track --source 0 --backend $(BACKEND) --show

## record: live webcam + save annotated video (OUTPUT) and per-person CSV (LOG)
record:
	$(RUN) track --source 0 --backend $(BACKEND) --show --output $(OUTPUT) --log $(LOG)

## track: any source -> OUTPUT + LOG, e.g. make track SOURCE=cctv.mp4 or SOURCE=rtsp://user:pass@ip/stream
track:
	$(RUN) track --source "$(SOURCE)" --backend $(BACKEND) --output $(OUTPUT) --log $(LOG)

## webcam-tflite: live webcam on the no-PyTorch TFLite CPU path (run `make export-tflite` first)
webcam-tflite:
	$(RUN) track --source 0 --backend tflite --show

## webcam-tpu: live webcam on the Coral USB Edge TPU (needs libedgetpu + models/chakshu_edgetpu.tflite)
webcam-tpu:
	$(RUN) track --source 0 --backend edgetpu --show

# ============================== Perimeter alarm ==============================

## zone: draw the restricted area on a camera frame -> zones.json, e.g. make zone SOURCE=rtsp://...
zone:
	$(RUN) zone --source "$(SOURCE)" --zones $(ZONES)

## guard: watch SOURCE, alarm when a person enters a zone (snapshots + events.csv in alarms/). WEBHOOK=https://ntfy.sh/<topic> for phone alerts
guard:
	$(RUN) track --source "$(SOURCE)" --backend $(BACKEND) --zones $(ZONES) --show $(if $(WEBHOOK),--webhook "$(WEBHOOK)")

## guard-headless: same as guard without a window (Raspberry Pi / server)
guard-headless:
	$(RUN) track --source "$(SOURCE)" --backend $(BACKEND) --zones $(ZONES) $(if $(WEBHOOK),--webhook "$(WEBHOOK)")

# ============================== Train & export ==============================

## prepare: COCO 2017 -> person-only YOLO dataset (set CHAKSHU_DATA_ROOT if data is elsewhere)
prepare:
	$(RUN) prepare

## train: train the person detector for EPOCHS epochs -> runs/detect/chakshu/weights/best.pt
train:
	$(RUN) train --epochs $(EPOCHS)

## export: write models/chakshu.onnx, chakshu_int8.tflite, chakshu_edgetpu.tflite (Edge TPU part: Linux x86_64 only)
export:
	$(RUN) export --format all

## export-tflite: write only models/chakshu_int8.tflite (works on Mac too)
export-tflite:
	$(RUN) export --format tflite

## export-edgetpu: write only models/chakshu_edgetpu.tflite (Linux x86_64 only)
export-edgetpu:
	$(RUN) export --format edgetpu

## pipeline: full training box flow: prepare -> train -> export
pipeline: prepare train export

# ============================== 80-class object model (person, dog, car, ...) ==============================

## webcam-detect: live Mac webcam, identify ALL object types and print what it sees (q = quit)
webcam-detect:
	$(RUN) detect --source "$(SOURCE)" --backend $(BACKEND) --show

## webcam-detect-quiet: same, terminal output only, no window
webcam-detect-quiet:
	$(RUN) detect --source "$(SOURCE)" --backend $(BACKEND)

## detect: identify objects in a photo or folder, e.g. make detect IMAGE=photo.jpg (saves to runs/detect_images)
detect:
	$(RUN) detect --image $(IMAGE) --backend $(BACKEND) --show

## prepare-coco80: COCO 2017 -> YOLO dataset with all 80 classes
prepare-coco80:
	$(RUN) prepare --classes all

## train-coco80: fine-tune pretrained yolov8n on all 80 classes -> runs/detect/chakshu_coco80/weights/best.pt
train-coco80:
	$(RUN) train --data dataset_coco80.yaml --name chakshu_coco80 --epochs $(EPOCHS)

## train-coco80-scratch: train from random weights (100% your own model; slow, use EPOCHS=300)
train-coco80-scratch:
	$(RUN) train --data dataset_coco80.yaml --name chakshu_coco80 --scratch --epochs $(EPOCHS)

## export-coco80: write models/chakshu_coco80.onnx, _int8.tflite, _edgetpu.tflite (Edge TPU: Linux x86_64 only)
export-coco80:
	$(RUN) export --name chakshu_coco80 --format all

## pipeline-coco80: prepare-coco80 -> train-coco80 -> export-coco80
pipeline-coco80: prepare-coco80 train-coco80 export-coco80

# ============================== Learn ==============================

## learn: run a lesson from src/learn, e.g. make learn N=01 (start with src/learn/README.md)
N ?= 01
learn:
	@lesson=$$(ls src/learn/$(N)_* 2>/dev/null | head -1); \
	if [ -z "$$lesson" ]; then echo "No lesson $(N) in src/learn"; exit 1; fi; \
	case "$$lesson" in \
		*.py) PYTHONPATH=. $(UV) run python "$$lesson" ;; \
		*) echo "Lesson $(N) is a reading lesson: open $$lesson" ;; \
	esac
