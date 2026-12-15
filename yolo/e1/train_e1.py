"""
YOLOv8s E1 Training Pipeline (Frozen E0 + Global Image-Level Head).
===================================================================

Mirrors yolo/train_e0.py constants and pre-flight dataset audit exactly,
adding only --lambda-g (default 0.1) and passing trainer=E1DetectionTrainer.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import ultralytics
import yaml
from ultralytics import YOLO

from e1_global_head import E1DetectionTrainer

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("YOLOv8s-E1-Train")

# -----------------------------------------------------------------------------
# EXPLICIT HYPERPARAMETERS (IDENTICAL TO FROZEN E0)
# -----------------------------------------------------------------------------
MODEL_ARCH: str = "yolov8s.yaml"
PRETRAINED: bool = False

IMGSZ: int = 512
BATCH_SIZE: int = 4
NBS: int = 64
WORKERS: int = 2
DEVICE: int = 0
DETERMINISTIC: bool = True
AMP: bool = True
CACHE: bool = False
RECT: bool = False
MULTI_SCALE: float = 0.0

OPTIMIZER: str = "AdamW"
LR0: float = 0.001667
LRF: float = 0.01
MOMENTUM: float = 0.9
WEIGHT_DECAY: float = 0.0005
WARMUP_EPOCHS: float = 3.0
WARMUP_MOMENTUM: float = 0.8
WARMUP_BIAS_LR: float = 0.0
COS_LR: bool = False

CLOSE_MOSAIC: int = 10
SAVE_PERIOD: int = -1
VAL: bool = True
PLOTS: bool = True
SAVE: bool = True
FREEZE: Optional[int] = None
SINGLE_CLS: bool = False
FRACTION: float = 1.0
EXIST_OK: bool = False

BOX_GAIN: float = 7.5
CLS_GAIN: float = 0.5
DFL_GAIN: float = 1.5

HSV_H: float = 0.015
HSV_S: float = 0.7
HSV_V: float = 0.4
DEGREES: float = 0.0
TRANSLATE: float = 0.1
SCALE: float = 0.5
SHEAR: float = 0.0
PERSPECTIVE: float = 0.0
FLIPUD: float = 0.0
FLIPLR: float = 0.5
BGR: float = 0.0
MOSAIC: float = 1.0
MIXUP: float = 0.0
CUTMIX: float = 0.0
COPY_PASTE: float = 0.0
COPY_PASTE_MODE: str = "flip"
AUTO_AUGMENT: str = "randaugment"
ERASING: float = 0.4

CLASS_NAMES: Dict[int, str] = {
    0: "ActiveTuberculosis",
    1: "ObsoletePulmonaryTuberculosis",
}

EXPECTED_DATASET_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {"images": 3219, "labels": 3219, "healthy_empty": 2660, "active_boxes": 657, "obsolete_boxes": 180, "total_boxes": 837},
    "val": {"images": 690, "labels": 690, "healthy_empty": 570, "active_boxes": 172, "obsolete_boxes": 23, "total_boxes": 195},
    "test": {"images": 690, "labels": 690, "healthy_empty": 570, "active_boxes": 143, "obsolete_boxes": 36, "total_boxes": 179},
}


def run_dataset_preflight_check(dataset_dir: Path) -> Dict[str, Dict[str, Any]]:
    audit_stats: Dict[str, Dict[str, Any]] = {}
    split_images: Dict[str, set] = {}

    for split in ["train", "val", "test"]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_files = sorted(list(img_dir.glob("*.png")))
        lbl_files = sorted(list(lbl_dir.glob("*.txt")))
        split_images[split] = {f.name for f in img_files}

        act_boxes = obs_boxes = empty_lbls = invalid_boxes = 0
        for img_f in img_files:
            lbl_f = lbl_dir / f"{img_f.stem}.txt"
            if not lbl_f.is_file():
                raise FileNotFoundError(f"Missing label file: {lbl_f}")
            content = lbl_f.read_text(encoding="utf-8").strip()
            if not content:
                empty_lbls += 1
                continue
            for line in content.splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    invalid_boxes += 1
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                if cls_id == 0:
                    act_boxes += 1
                elif cls_id == 1:
                    obs_boxes += 1
                else:
                    invalid_boxes += 1
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    invalid_boxes += 1

        audit_stats[split] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "healthy_empty": empty_lbls,
            "active_boxes": act_boxes,
            "obsolete_boxes": obs_boxes,
            "total_boxes": act_boxes + obs_boxes,
            "invalid_boxes": invalid_boxes,
        }

    for s, exp in EXPECTED_DATASET_COUNTS.items():
        act = audit_stats[s]
        for k, v in exp.items():
            if act[k] != v:
                raise ValueError(f"Dataset mismatch in '{s}' for '{k}': expected {v}, got {act[k]}")

    if (split_images["train"] & split_images["val"]) or (split_images["train"] & split_images["test"]) or (split_images["val"] & split_images["test"]):
        raise ValueError("Split overlap detected!")
    for s in ["train", "val", "test"]:
        if any("tb1199" in name for name in split_images[s]):
            raise ValueError(f"tb1199 found in {s} split!")

    print("[DATASET AUDIT PASSED] 3,219 / 690 / 690 images and 837 / 195 / 179 boxes verified.")
    return audit_stats


def verify_args_against_e0(train_kwargs: Dict[str, Any], e0_args_path: Path, is_smoke_epochs: bool) -> None:
    """Aborts if any resolved training argument differs from frozen E0 args.yaml (except allowed keys)."""
    if not e0_args_path.is_file():
        raise FileNotFoundError(f"Frozen E0 args.yaml not found: {e0_args_path}")

    e0_args = yaml.safe_load(e0_args_path.read_text(encoding="utf-8"))
    allowed_diff = {"name", "project", "trainer", "save_dir"}
    if is_smoke_epochs:
        allowed_diff.update({"epochs", "patience"})

    diffs = []
    for k, v in train_kwargs.items():
        if k in allowed_diff or k == "lambda_g":
            continue
        if k in e0_args:
            e0_v = e0_args[k]
            # Handle string '0' vs int 0 for device
            if k == "device" and str(v) == str(e0_v):
                continue
            if v != e0_v:
                diffs.append((k, v, e0_v))

    if diffs:
        raise ValueError(f"E1 config diverges from frozen E0 args.yaml: {diffs}")
    print("[E0 PARITY CHECK PASSED] All training arguments match frozen E0 args.yaml exactly.")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8s E1 Training (Frozen E0 + Global Image-Level Head).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, required=True, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--lambda-g", type=float, default=0.1, help="Weight of global head BCE loss.")
    parser.add_argument("--name", type=str, default=None, help="Run name (default: e1_yolov8s_{epochs}ep_seed{seed}).")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted E1 training from weights/last.pt.")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    script_dir = Path(__file__).resolve().parent
    yolo_dir = script_dir.parent
    dataset_dir = yolo_dir / "dataset"
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    project_dir = yolo_dir / "runs"
    e0_args_path = project_dir / "e0_yolov8s_150ep_seed42" / "args.yaml"

    run_name = args.name if args.name else f"e1_yolov8s_{args.epochs}ep_seed{args.seed}"
    run_output_dir = project_dir / run_name
    audit_stats = run_dataset_preflight_check(dataset_dir)

    if args.resume:
        last_pt = run_output_dir / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume: {last_pt} not found.")
        print(f"[Resume Mode] Resuming E1 from {last_pt}")
        model = YOLO(str(last_pt))
        start_time = time.time()
        model.train(trainer=E1DetectionTrainer, resume=True, lambda_g=args.lambda_g)
        elapsed = time.time() - start_time
    else:
        if run_output_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_output_dir}")

        train_kwargs: Dict[str, Any] = {
            "data": str(dataset_yaml_path.resolve()),
            "epochs": args.epochs,
            "patience": args.epochs,
            "batch": BATCH_SIZE,
            "imgsz": IMGSZ,
            "device": DEVICE,
            "workers": WORKERS,
            "project": str(project_dir.resolve()),
            "name": run_name,
            "pretrained": PRETRAINED,
            "exist_ok": EXIST_OK,
            "seed": args.seed,
            "deterministic": DETERMINISTIC,
            "amp": AMP,
            "optimizer": OPTIMIZER,
            "lr0": LR0,
            "lrf": LRF,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_momentum": WARMUP_MOMENTUM,
            "warmup_bias_lr": WARMUP_BIAS_LR,
            "cos_lr": COS_LR,
            "nbs": NBS,
            "close_mosaic": CLOSE_MOSAIC,
            "freeze": FREEZE,
            "single_cls": SINGLE_CLS,
            "fraction": FRACTION,
            "rect": RECT,
            "cache": CACHE,
            "multi_scale": MULTI_SCALE,
            "val": VAL,
            "plots": PLOTS,
            "save": SAVE,
            "save_period": SAVE_PERIOD,
            "box": BOX_GAIN,
            "cls": CLS_GAIN,
            "dfl": DFL_GAIN,
            "hsv_h": HSV_H,
            "hsv_s": HSV_S,
            "hsv_v": HSV_V,
            "degrees": DEGREES,
            "translate": TRANSLATE,
            "scale": SCALE,
            "shear": SHEAR,
            "perspective": PERSPECTIVE,
            "flipud": FLIPUD,
            "fliplr": FLIPLR,
            "bgr": BGR,
            "mosaic": MOSAIC,
            "mixup": MIXUP,
            "cutmix": CUTMIX,
            "copy_paste": COPY_PASTE,
            "copy_paste_mode": COPY_PASTE_MODE,
            "auto_augment": AUTO_AUGMENT,
            "erasing": ERASING,
            "verbose": True,
        }

        verify_args_against_e0(train_kwargs, e0_args_path, is_smoke_epochs=(args.epochs != 150))

        model = YOLO(MODEL_ARCH)
        start_time = time.time()
        model.train(trainer=E1DetectionTrainer, lambda_g=args.lambda_g, **train_kwargs)
        elapsed = time.time() - start_time

    # Save experiment metadata
    meta = {
        "experiment_name": run_name,
        "lambda_g": args.lambda_g,
        "epochs": args.epochs,
        "seed": args.seed,
        "duration_seconds": round(elapsed, 2),
        "audit_statistics": audit_stats,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": sys.version,
    }
    (run_output_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[E1 COMPLETE] {run_name} finished in {elapsed:.1f}s ({elapsed/60:.2f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
