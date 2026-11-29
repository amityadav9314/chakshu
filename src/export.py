"""
Export trained weights for deployment into models/ (<name> is "chakshu" or "chakshu_coco80"):

    <name>.onnx               CPU/GPU inference without PyTorch
    <name>_int8.tflite        CPU TFLite inference (e.g. Raspberry Pi without a Coral)
    <name>_edgetpu.tflite     Google Coral USB Edge TPU

The Edge TPU compiler only runs on Linux x86_64 (Ultralytics installs it via apt).
"""

import argparse
import platform
import shutil
from pathlib import Path

from rich.console import Console

from src.constants import (
    COCO80_WEIGHTS,
    DATASET_COCO80_YAML,
    DATASET_YAML,
    MODELS_DIR,
    PRETRAINED_WEIGHTS,
    TRAINED_WEIGHTS,
)
from src.detectors.factory import COCO80_PREFIX, PERSON_PREFIX

console = Console()

FORMATS = ("onnx", "tflite", "edgetpu")
PRESETS = {
    PERSON_PREFIX: (TRAINED_WEIGHTS, DATASET_YAML),
    COCO80_PREFIX: (COCO80_WEIGHTS, DATASET_COCO80_YAML),
}


def default_weights(name: str) -> Path:
    trained = PRESETS[name][0]
    if trained.exists():
        return trained
    console.print(f"[yellow]{trained} not found; exporting COCO-pretrained {PRETRAINED_WEIGHTS.name}[/yellow]")
    return PRETRAINED_WEIGHTS


def edgetpu_compiler_supported() -> bool:
    return platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")


def usable_calibration_data(yaml_path: Path | None) -> bool:
    """True if the dataset yaml exists and points at a dataset that is present on this machine."""
    if not yaml_path or not yaml_path.exists():
        return False
    for line in yaml_path.read_text().splitlines():
        if line.startswith("path:"):
            return (Path(line.split(":", 1)[1].strip()) / "val.txt").exists()
    return False


def export(
    weights: Path,
    formats: list[str],
    imgsz: int = 320,
    calib_data: Path | None = DATASET_YAML,
    calib_fraction: float = 0.05,
    out_dir: Path = MODELS_DIR,
    name: str = PERSON_PREFIX,
) -> list[Path]:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    int8_kwargs = {"int8": True, "fraction": calib_fraction}
    if usable_calibration_data(calib_data):
        int8_kwargs["data"] = str(calib_data)
    else:
        console.print("[yellow]Chakshu dataset not found; Ultralytics will calibrate int8 on its coco8 sample[/yellow]")

    targets = {"onnx": f"{name}.onnx", "tflite": f"{name}_int8.tflite", "edgetpu": f"{name}_edgetpu.tflite"}
    written = []
    for fmt in formats:
        if fmt == "edgetpu" and not edgetpu_compiler_supported():
            console.print(
                "[bold red]Edge TPU compilation needs Linux x86_64 (edgetpu_compiler). "
                f"Run this export on the training box, then copy models/{targets['edgetpu']} to the device.[/bold red]"
            )
            continue

        console.print(f"[blue]Exporting {weights} -> {fmt} (imgsz={imgsz})...[/blue]")
        kwargs = int8_kwargs if fmt in ("tflite", "edgetpu") else {}
        produced = Path(YOLO(str(weights)).export(format=fmt, imgsz=imgsz, **kwargs))

        target = out_dir / targets[fmt]
        shutil.copy2(produced, target)
        written.append(target)
        console.print(f"[green]Saved {target}[/green]")

        if fmt == "edgetpu":
            # The same export also produced the CPU int8 model the Edge TPU one was compiled from.
            int8 = next(produced.parent.glob("*_full_integer_quant.tflite"), None)
            if int8 is not None:
                shutil.copy2(int8, out_dir / targets["tflite"])
                written.append(out_dir / targets["tflite"])
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Chakshu weights for CPU / GPU / Edge TPU")
    parser.add_argument("--name", choices=tuple(PRESETS), default=PERSON_PREFIX, help="which model to export")
    parser.add_argument("--weights", type=Path, default=None, help="defaults to the trained best.pt for --name")
    parser.add_argument("--format", nargs="+", choices=(*FORMATS, "all"), default=["all"])
    parser.add_argument("--imgsz", type=int, default=320, help="320 keeps the whole model on the Edge TPU")
    parser.add_argument("--calib-data", type=Path, default=None, help="dataset yaml for int8 calibration")
    parser.add_argument("--calib-fraction", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)

    formats = list(FORMATS) if "all" in args.format else args.format
    export(
        args.weights or default_weights(args.name),
        formats,
        args.imgsz,
        args.calib_data or PRESETS[args.name][1],
        args.calib_fraction,
        args.out,
        args.name,
    )


if __name__ == "__main__":
    main()
