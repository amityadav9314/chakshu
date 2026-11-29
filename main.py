"""
Chakshu command line.

    uv run python main.py check                      # which backends work here (GPU / CPU / Edge TPU)
    uv run python main.py prepare                    # COCO -> person-only YOLO dataset
    uv run python main.py train --epochs 50          # train the person detector
    uv run python main.py export --format all        # ONNX, int8 TFLite, Edge TPU
    uv run python main.py track --source video.mp4   # detect + track people
    uv run python main.py detect --image photo.jpg   # identify objects (80 COCO classes) in images
    uv run python main.py zone --source 0            # draw perimeter zones -> zones.json
    uv run python main.py track --source 0 --zones zones.json --show   # perimeter intrusion alarm

Run `uv run python main.py <command> --help` for the options of each command.
"""

import importlib
import sys

COMMANDS = {
    "check": "src.check",
    "prepare": "src.prepare_data",
    "train": "src.train",
    "export": "src.export",
    "track": "src.track",
    "detect": "src.detect",
    "zone": "src.zone_editor",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 1)
    command, argv = sys.argv[1], sys.argv[2:]
    sys.argv = [f"main.py {command}", *argv]
    importlib.import_module(COMMANDS[command]).main(argv)


if __name__ == "__main__":
    main()
