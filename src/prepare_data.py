"""
Convert COCO 2017 into a YOLO dataset: person-only (default) or all 80 COCO classes (--classes all).

Output layout (Ultralytics finds labels by swapping /images/ for /labels/ in each image path):

    <dataset root>/
        images/train -> symlink to COCO train images
        images/val   -> symlink to COCO val images (or train images if val2017 is missing)
        labels/train/<stem>.txt
        labels/val/<stem>.txt
        train.txt, val.txt   (image lists, so only selected images are used)

Crowd boxes are skipped. A share of images without any target object is added as
background so the model learns not to fire on empty scenes (fewer false triggers).
"""

import argparse
import json
import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.progress import track

from src.constants import (
    ANNOTATIONS_PATH,
    DATASET_COCO80_YAML,
    DATASET_YAML,
    IMG,
    VAL_ANNOTATIONS_PATH,
    VAL_IMG,
    YOLO_COCO80_ROOT,
    YOLO_DATASET_ROOT,
)

console = Console()

CLASS_MODES = ("person", "all")


@dataclass
class SplitPlan:
    """Images chosen for one split: file name -> YOLO label lines (empty list = background)."""

    labels: dict[str, list[str]] = field(default_factory=dict)

    @property
    def num_positive(self) -> int:
        return sum(1 for lines in self.labels.values() if lines)

    @property
    def num_background(self) -> int:
        return sum(1 for lines in self.labels.values() if not lines)

    @property
    def num_boxes(self) -> int:
        return sum(len(lines) for lines in self.labels.values())


def coco_bbox_to_yolo(bbox: list[float], img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """COCO [x, y, w, h] in pixels -> YOLO normalized (cx, cy, w, h), clipped to the image.

    Returns None for boxes that are empty after clipping.
    """
    x1 = min(max(bbox[0], 0.0), img_w)
    y1 = min(max(bbox[1], 0.0), img_h)
    x2 = min(max(bbox[0] + bbox[2], 0.0), img_w)
    y2 = min(max(bbox[1] + bbox[3], 0.0), img_h)
    w, h = x2 - x1, y2 - y1
    if w <= 1 or h <= 1:
        return None
    return (x1 + w / 2) / img_w, (y1 + h / 2) / img_h, w / img_w, h / img_h


def build_class_map(coco: dict, mode: str) -> tuple[dict[int, int], list[str]]:
    """COCO category id -> contiguous YOLO class index, plus the class names in index order.

    COCO ids run 1..90 with gaps; YOLO needs 0..N-1.
    """
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    if mode == "person":
        categories = [c for c in categories if c["name"] == "person"]
        if not categories:
            raise ValueError("'person' category not found in annotations")
    return {c["id"]: i for i, c in enumerate(categories)}, [c["name"] for c in categories]


def plan_images(coco: dict, class_map: dict[int, int], background_ratio: float, seed: int) -> SplitPlan:
    """Pick every image with a usable target box plus a sampled set of images without any target object."""
    images = {img["id"]: img for img in coco["images"]}

    has_any_target: set[int] = set()
    lines_by_image: dict[int, list[str]] = {}
    for ann in coco["annotations"]:
        cls = class_map.get(ann["category_id"])
        if cls is None:
            continue
        img_id = ann["image_id"]
        has_any_target.add(img_id)
        if ann.get("iscrowd", 0):
            continue
        img = images.get(img_id)
        if img is None:
            continue
        box = coco_bbox_to_yolo(ann["bbox"], img["width"], img["height"])
        if box is None:
            continue
        lines_by_image.setdefault(img_id, []).append(f"{cls} " + " ".join(f"{v:.6f}" for v in box))

    plan = SplitPlan()
    for img_id, lines in lines_by_image.items():
        plan.labels[images[img_id]["file_name"]] = lines

    # Images whose only targets are crowd regions still contain them, so never use them as background.
    background_pool = sorted(img["file_name"] for img_id, img in images.items() if img_id not in has_any_target)
    num_background = min(len(background_pool), int(len(lines_by_image) * background_ratio))
    for name in random.Random(seed).sample(background_pool, num_background):
        plan.labels[name] = []
    return plan


def split_off_val(plan: SplitPlan, val_fraction: float, seed: int) -> tuple[SplitPlan, SplitPlan]:
    names = sorted(plan.labels)
    random.Random(seed).shuffle(names)
    num_val = int(len(names) * val_fraction)
    val_names = set(names[:num_val])
    train, val = SplitPlan(), SplitPlan()
    for name, lines in plan.labels.items():
        (val if name in val_names else train).labels[name] = lines
    return train, val


def link_directory(link: Path, target: Path) -> None:
    """Directory symlink, falling back to an NTFS junction on Windows without symlink rights."""
    if link.is_symlink() or link.exists():
        if link.resolve() == target.resolve():
            return
        if link.is_symlink() or not any(link.iterdir()):
            link.unlink() if link.is_symlink() else link.rmdir()
        else:
            raise FileExistsError(f"{link} exists and is not a link to {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def write_split(plan: SplitPlan, split: str, image_dir: Path, out_root: Path) -> None:
    labels_dir = out_root / "labels" / split
    if labels_dir.exists():
        shutil.rmtree(labels_dir)
    labels_dir.mkdir(parents=True)
    labels_dir.with_suffix(".cache").unlink(missing_ok=True)

    link_directory(out_root / "images" / split, image_dir)

    for name, lines in track(sorted(plan.labels.items()), description=f"Writing {split} labels..."):
        if lines:
            (labels_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")

    list_file = out_root / f"{split}.txt"
    list_file.write_text("".join(f"./images/{split}/{name}\n" for name in sorted(plan.labels)))
    console.print(
        f"[green]{split}: {plan.num_positive} images with objects ({plan.num_boxes} boxes), "
        f"{plan.num_background} background images[/green]"
    )


def write_dataset_yaml(out_root: Path, yaml_path: Path, names: list[str]) -> None:
    yaml_path.write_text(
        f"# Generated by src/prepare_data.py - {len(names)}-class YOLO dataset for Chakshu\n"
        f"path: {out_root.as_posix()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(names))
    )
    console.print(f"[green]Wrote {yaml_path}[/green]")


def load_coco(path: Path) -> dict:
    console.print(f"[blue]Loading annotations from {path}...[/blue]")
    with open(path) as f:
        return json.load(f)


def prepare(
    mode: str = "person",
    out_root: Path | None = None,
    background_ratio: float = 0.1,
    val_fraction: float = 0.05,
    seed: int = 0,
    yaml_path: Path | None = None,
) -> None:
    out_root = out_root or (YOLO_DATASET_ROOT if mode == "person" else YOLO_COCO80_ROOT)
    yaml_path = yaml_path or (DATASET_YAML if mode == "person" else DATASET_COCO80_YAML)
    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(f"COCO train annotations not found: {ANNOTATIONS_PATH} (set CHAKSHU_DATA_ROOT)")

    train_coco = load_coco(ANNOTATIONS_PATH)
    class_map, names = build_class_map(train_coco, mode)
    console.print(f"[blue]Classes ({len(names)}): {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}[/blue]")
    train_plan = plan_images(train_coco, class_map, background_ratio, seed)
    del train_coco

    if VAL_ANNOTATIONS_PATH.exists() and VAL_IMG.exists():
        val_plan = plan_images(load_coco(VAL_ANNOTATIONS_PATH), class_map, background_ratio, seed)
        val_image_dir = VAL_IMG
    else:
        console.print(
            f"[yellow]val2017 not found at {VAL_IMG}; holding out {val_fraction:.0%} of train2017 for validation[/yellow]"
        )
        train_plan, val_plan = split_off_val(train_plan, val_fraction, seed)
        val_image_dir = IMG

    write_split(train_plan, "train", IMG, out_root)
    write_split(val_plan, "val", val_image_dir, out_root)
    write_dataset_yaml(out_root, yaml_path, names)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a YOLO dataset from COCO 2017")
    parser.add_argument("--classes", choices=CLASS_MODES, default="person", help="person only, or all 80 COCO classes")
    parser.add_argument("--out", type=Path, default=None, help="output dataset root")
    parser.add_argument("--background-ratio", type=float, default=0.1, help="object-free images per positive image")
    parser.add_argument("--val-fraction", type=float, default=0.05, help="held-out share if val2017 is missing")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    prepare(args.classes, args.out, args.background_ratio, args.val_fraction, args.seed)


if __name__ == "__main__":
    main()
