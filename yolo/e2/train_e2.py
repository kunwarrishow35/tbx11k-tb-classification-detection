"""
YOLOv8s E2 Training Entrypoint (E1 + Top-K Noisy-OR + Bernoulli JS Consistency).
===============================================================================

Mirrors E0/E1 hyperparameters, initialization (yolov8s.yaml from scratch,
pretrained=False, fork_rng global_head), and dataset pre-flight audit.
Adds --lambda-e (required), --k (default 5), --ramp-epochs (default 15),
and --stop-after-epochs (for disposable smoke tests only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import ultralytics
from ultralytics import YOLO

YOLO_E2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_E2_DIR.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_E2_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e2_consistency import E2DetectionTrainer  # noqa: E402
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
    run_dataset_preflight_check,
    verify_args_against_e0,
)

VERIFIED_E1_LAMBDA_G: float = 0.1


def format_lambda_e_tag(val: float) -> str:
    if abs(val - round(val, 2)) < 1e-9:
        return f"{val:.2f}".replace(".", "p")
    return f"{val:g}".replace(".", "p")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8s E2 Training (E1 + Top-K Noisy-OR + Bernoulli JS Consistency).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=150, help="Configured epoch schedule (default: 150).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--lambda-g", type=float, default=VERIFIED_E1_LAMBDA_G, help="E1 global BCE weight (must match 0.1).")
    parser.add_argument("--lambda-e", type=float, required=True, help="Final E2 consistency weight (e.g. 0.01, 0.05, 0.10).")
    parser.add_argument("--k", type=int, default=5, help="Top-K anchors for Noisy-OR (from D1: 5).")
    parser.add_argument("--ramp-epochs", type=float, default=15.0, help="Linear consistency ramp epochs (default: 15).")
    parser.add_argument("--name", type=str, default=None, help="Run name (default: e2_yolov8s_{epochs}ep_seed{seed}_le{tag}).")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted E2 training from weights/last.pt.")
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        default=None,
        help="Optional early stop after N epochs for disposable smoke tests (keeps 150-epoch schedule intact).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if abs(args.lambda_g - VERIFIED_E1_LAMBDA_G) > 1e-12:
        raise ValueError(f"--lambda-g must match verified E1 value {VERIFIED_E1_LAMBDA_G}, got {args.lambda_g}.")
    if args.lambda_e < 0.0:
        raise ValueError(f"--lambda-e must be >= 0, got {args.lambda_e}.")
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        raise ValueError(f"--stop-after-epochs must be >= 1, got {args.stop_after_epochs}.")

    dataset_dir = YOLO_DIR / "dataset"
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    project_dir = YOLO_DIR / "runs"
    e0_args_path = project_dir / "e0_yolov8s_150ep_seed42" / "args.yaml"

    le_tag = format_lambda_e_tag(args.lambda_e)
    run_name = args.name if args.name else f"e2_yolov8s_{args.epochs}ep_seed{args.seed}_le{le_tag}"
    run_output_dir = project_dir / run_name
    audit_stats = run_dataset_preflight_check(dataset_dir)

    if args.resume:
        last_pt = run_output_dir / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume: {last_pt} not found.")
        print(f"[Resume Mode] Resuming E2 from {last_pt}")
        model = YOLO(str(last_pt))
        start_time = time.time()
        model.train(
            trainer=E2DetectionTrainer,
            resume=True,
            lambda_g=args.lambda_g,
            lambda_e=args.lambda_e,
            k=args.k,
            ramp_epochs=args.ramp_epochs,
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
            trainer=E2DetectionTrainer,
            lambda_g=args.lambda_g,
            lambda_e=args.lambda_e,
            k=args.k,
            ramp_epochs=args.ramp_epochs,
            stop_after_epochs=args.stop_after_epochs,
            **train_kwargs,
        )
        elapsed = time.time() - start_time

    meta = {
        "experiment_name": run_name,
        "lambda_g": args.lambda_g,
        "lambda_e": args.lambda_e,
        "k": args.k,
        "ramp_epochs": args.ramp_epochs,
        "stop_after_epochs": args.stop_after_epochs,
        "epochs": args.epochs,
        "seed": args.seed,
        "duration_seconds": round(elapsed, 2),
        "audit_statistics": audit_stats,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": sys.version,
    }
    (run_output_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[E2 COMPLETE] {run_name} finished in {elapsed:.1f}s ({elapsed/60:.2f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
