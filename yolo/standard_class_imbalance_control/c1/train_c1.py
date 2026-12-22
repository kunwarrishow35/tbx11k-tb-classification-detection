"""
YOLOv8s C1 Training Entrypoint (E1 + Class-Balanced Generalized Focal Loss).
===========================================================================

Mirrors E0/E1 hyperparameters, scratch initialization (yolov8s.yaml,
pretrained=False, fork_rng global_head), and lambda_G=0.1.
Computes effective-number class weights strictly from training labels
(never touches test labels or test images).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ultralytics
from ultralytics import YOLO

YOLO_C1_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C1_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_C1_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c1_loss import C1DetectionTrainer, compute_effective_number_weights, count_train_boxes  # noqa: E402
from train_e1 import (  # noqa: E402
    AMP,
    AUTO_AUGMENT,
    BATCH_SIZE,
    BGR,
    BOX_GAIN,
    CACHE,
    CLOSE_MOSAIC,
    CLS_GAIN,
    COPY_PASTE,
    COPY_PASTE_MODE,
    COS_LR,
    CUTMIX,
    DEGREES,
    DETERMINISTIC,
    DEVICE,
    DFL_GAIN,
    ERASING,
    EXIST_OK,
    FLIPLR,
    FLIPUD,
    FRACTION,
    FREEZE,
    HSV_H,
    HSV_S,
    HSV_V,
    IMGSZ,
    LR0,
    LRF,
    MIXUP,
    MODEL_ARCH,
    MOMENTUM,
    MOSAIC,
    MULTI_SCALE,
    NBS,
    OPTIMIZER,
    PERSPECTIVE,
    PLOTS,
    PRETRAINED,
    RECT,
    SAVE,
    SAVE_PERIOD,
    SCALE,
    SHEAR,
    SINGLE_CLS,
    TRANSLATE,
    VAL,
    WARMUP_BIAS_LR,
    WARMUP_EPOCHS,
    WARMUP_MOMENTUM,
    WEIGHT_DECAY,
    WORKERS,
    verify_args_against_e0,
)

VERIFIED_E1_LAMBDA_G: float = 0.1

EXPECTED_TRAIN_VAL_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {"images": 3219, "labels": 3219, "healthy_empty": 2660, "active_boxes": 657, "obsolete_boxes": 180, "total_boxes": 837},
    "val": {"images": 690, "labels": 690, "healthy_empty": 570, "active_boxes": 172, "obsolete_boxes": 23, "total_boxes": 195},
}


def run_train_val_preflight_check(dataset_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Audit train and val splits ONLY (never accesses test images or test labels)."""
    audit_stats: Dict[str, Dict[str, Any]] = {}
    split_images: Dict[str, set] = {}

    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_files = sorted(img_dir.glob("*.png"))
        lbl_files = sorted(lbl_dir.glob("*.txt"))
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

    for s, exp in EXPECTED_TRAIN_VAL_COUNTS.items():
        act = audit_stats[s]
        for k, v in exp.items():
            if act[k] != v:
                raise ValueError(f"Dataset mismatch in '{s}' for '{k}': expected {v}, got {act[k]}")
    if split_images["train"] & split_images["val"]:
        raise ValueError("Train/val split overlap detected!")
    for s in ("train", "val"):
        if any("tb1199" in name for name in split_images[s]):
            raise ValueError(f"tb1199 found in {s} split!")

    print("[TRAIN/VAL AUDIT PASSED] 3,219 / 690 images and 837 / 195 boxes verified (test split untouched).")
    return audit_stats


def format_num_tag(val: float) -> str:
    return f"{val:g}".replace(".", "p")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8s C1 Training (E1 + Class-Balanced Generalized Focal Loss).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=150, help="Configured epoch schedule.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--lambda-g", type=float, default=VERIFIED_E1_LAMBDA_G, help="E1 global BCE weight (must be 0.1).")
    parser.add_argument("--beta", type=float, default=0.999, help="Effective-number class balance beta.")
    parser.add_argument("--gamma", type=float, default=2.0, help="Generalized focal exponent.")
    parser.add_argument("--name", type=str, default=None, help="Run name.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted C1 training from weights/last.pt.")
    parser.add_argument("--stop-after-epochs", type=int, default=None, help="Early stop for smoke tests only.")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable effective-number weights (parity test).")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if abs(args.lambda_g - VERIFIED_E1_LAMBDA_G) > 1e-12:
        raise ValueError(f"--lambda-g must match verified E1 value {VERIFIED_E1_LAMBDA_G}, got {args.lambda_g}.")
    if args.gamma < 0.0:
        raise ValueError(f"--gamma must be >= 0, got {args.gamma}.")
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        raise ValueError(f"--stop-after-epochs must be >= 1, got {args.stop_after_epochs}.")

    dataset_dir = YOLO_DIR / "dataset"
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    project_dir = YOLO_C1_DIR / "runs"
    e0_args_path = YOLO_DIR / "runs" / "e0_yolov8s_150ep_seed42" / "args.yaml"

    b_tag = format_num_tag(args.beta)
    g_tag = format_num_tag(args.gamma)
    run_name = args.name if args.name else f"c1_yolov8s_{args.epochs}ep_seed{args.seed}_cbfocal_b{b_tag}_g{g_tag}"
    run_output_dir = project_dir / run_name

    audit_stats = run_train_val_preflight_check(dataset_dir)
    train_counts = count_train_boxes(dataset_dir / "labels" / "train", num_classes=2)
    raw_weights, norm_weights = compute_effective_number_weights(train_counts, beta=args.beta)
    cw_list = None if args.no_class_weights else [norm_weights[0], norm_weights[1]]
    print(f"[TRAIN BOX COUNTS] n_k={train_counts}")
    print(f"[CLASS WEIGHTS] beta={args.beta}, raw={raw_weights}, norm={norm_weights}, applied={'NONE' if args.no_class_weights else cw_list}")

    if args.resume:
        last_pt = run_output_dir / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume: {last_pt} not found.")
        print(f"[Resume Mode] Resuming C1 from {last_pt}")
        model = YOLO(str(last_pt))
        start_time = time.time()
        model.train(
            trainer=C1DetectionTrainer,
            resume=True,
            lambda_g=args.lambda_g,
            beta=args.beta,
            gamma=args.gamma,
            no_class_weights=args.no_class_weights,
            cb_weights_list=cw_list,
            stop_after_epochs=args.stop_after_epochs,
        )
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
        model.train(
            trainer=C1DetectionTrainer,
            lambda_g=args.lambda_g,
            beta=args.beta,
            gamma=args.gamma,
            no_class_weights=args.no_class_weights,
            cb_weights_list=cw_list,
            stop_after_epochs=args.stop_after_epochs,
            **train_kwargs,
        )
        elapsed = time.time() - start_time

    meta = {
        "experiment_name": run_name,
        "lambda_g": args.lambda_g,
        "beta": args.beta,
        "gamma": args.gamma,
        "no_class_weights": args.no_class_weights,
        "train_box_counts": train_counts,
        "raw_effective_weights": raw_weights,
        "normalized_class_weights": norm_weights,
        "applied_class_weights": cw_list,
        "epochs": args.epochs,
        "seed": args.seed,
        "stop_after_epochs": args.stop_after_epochs,
        "duration_seconds": round(elapsed, 2),
        "audit_statistics_train_val_only": audit_stats,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": sys.version,
    }
    (run_output_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[C1 COMPLETE] {run_name} finished in {elapsed:.1f}s ({elapsed/60:.2f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
