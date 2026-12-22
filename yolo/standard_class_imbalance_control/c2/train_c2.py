"""
YOLOv8s C2 Training Entrypoint (E1 + EQLv2-Style Gradient Balancing).
=====================================================================

Independent experiment based strictly on E1 (does NOT use C1 CB-Focal,
E2 Noisy-OR consistency, or PDAR).

Mirrors E0/E1 hyperparameters, scratch initialization (yolov8s.yaml,
pretrained=False, fork_rng global_head), target_scores_sum normalization,
hyp.cls=0.5, and lambda_G=0.1.

Strictly train+val preflight audit ONLY (never accesses test images/labels).
Runs are saved under:
    yolo/standard_class_imbalance_control/c2/runs/<run_name>/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import ultralytics
from ultralytics import YOLO

YOLO_C2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C2_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_C2_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c2_loss import (  # noqa: E402
    C2DetectionTrainer,
    DEFAULT_EQLV2_ALPHA,
    DEFAULT_EQLV2_EPS,
    DEFAULT_EQLV2_GAMMA,
    DEFAULT_EQLV2_INIT_RATIO,
    DEFAULT_EQLV2_MU,
)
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
FULL_SCHEDULE_EPOCHS: int = 150

EXPECTED_TRAIN_VAL_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {
        "images": 3219,
        "labels": 3219,
        "healthy_empty": 2660,
        "active_boxes": 657,
        "obsolete_boxes": 180,
        "total_boxes": 837,
    },
    "val": {
        "images": 690,
        "labels": 690,
        "healthy_empty": 570,
        "active_boxes": 172,
        "obsolete_boxes": 23,
        "total_boxes": 195,
    },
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
        if act["invalid_boxes"] != 0:
            raise ValueError(f"Invalid boxes detected in '{s}': {act['invalid_boxes']}")

    if split_images["train"] & split_images["val"]:
        raise ValueError("Train/val split overlap detected!")
    for s in ("train", "val"):
        if any("tb1199" in name for name in split_images[s]):
            raise ValueError(f"tb1199 found in {s} split!")

    print("[TRAIN/VAL AUDIT PASSED] 3,219 / 690 images and 837 / 195 boxes verified (test split NOT accessed).")
    return audit_stats


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8s C2 Training (E1 + EQLv2-Style Gradient Balancing).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=FULL_SCHEDULE_EPOCHS, help="Configured schedule epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--lambda-g", type=float, default=VERIFIED_E1_LAMBDA_G, help="E1 global head BCE weight.")
    parser.add_argument("--eqlv2-gamma", type=float, default=DEFAULT_EQLV2_GAMMA, help="EQLv2 mapping slope gamma.")
    parser.add_argument("--eqlv2-mu", type=float, default=DEFAULT_EQLV2_MU, help="EQLv2 target ratio threshold mu.")
    parser.add_argument("--eqlv2-alpha", type=float, default=DEFAULT_EQLV2_ALPHA, help="EQLv2 positive-weight scale alpha.")
    parser.add_argument("--eqlv2-init-ratio", type=float, default=DEFAULT_EQLV2_INIT_RATIO, help="Initial pos/neg gradient ratio.")
    parser.add_argument("--eqlv2-eps", type=float, default=DEFAULT_EQLV2_EPS, help="Epsilon for gradient ratio denominator.")
    parser.add_argument(
        "--disable-balancing",
        action="store_true",
        help="Disable EQLv2 gradient balancing for exact E1 parity regression Test A.",
    )
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        default=None,
        help="Execution-only stop after N epochs while preserving configured schedule (e.g. 150).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Run name (default: c2_yolov8s_{epochs}ep_seed{seed}_eqlv2_g12_m0p8_a4).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume interrupted C2 training from weights/last.pt.")
    return parser.parse_args()


def _fmt_float(val: float) -> str:
    return f"{val:g}".replace(".", "p")


def build_train_kwargs(
    dataset_yaml_path: Path,
    project_dir: Path,
    run_name: str,
    epochs: int,
    seed: int,
) -> Dict[str, Any]:
    """Build exact E0/E1-matched Ultralytics training kwargs."""
    return {
        "data": str(dataset_yaml_path.resolve()),
        "epochs": epochs,
        "patience": epochs,
        "batch": BATCH_SIZE,
        "imgsz": IMGSZ,
        "device": DEVICE,
        "workers": WORKERS,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "pretrained": PRETRAINED,
        "exist_ok": EXIST_OK,
        "seed": seed,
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


def main() -> int:
    args = parse_arguments()
    dataset_dir = YOLO_DIR / "dataset"
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    project_dir = YOLO_C2_DIR / "runs"
    e0_args_path = YOLO_DIR / "runs" / "e0_yolov8s_150ep_seed42" / "args.yaml"

    balance_enabled = not args.disable_balancing
    default_name = (
        f"c2_yolov8s_{args.epochs}ep_seed{args.seed}_eqlv2"
        f"_g{_fmt_float(args.eqlv2_gamma)}_m{_fmt_float(args.eqlv2_mu)}_a{_fmt_float(args.eqlv2_alpha)}"
    )
    run_name = args.name if args.name else default_name
    run_output_dir = project_dir / run_name

    # Strict train+val only audit (never touches test split)
    audit_stats = run_train_val_preflight_check(dataset_dir)

    print(
        f"[C2 Config] run={run_name} | balance_enabled={balance_enabled} | "
        f"gamma={args.eqlv2_gamma}, mu={args.eqlv2_mu}, alpha={args.eqlv2_alpha}, "
        f"init_ratio={args.eqlv2_init_ratio}, eps={args.eqlv2_eps} | "
        f"lambda_g={args.lambda_g} | epochs={args.epochs} | stop_after_epochs={args.stop_after_epochs}"
    )

    if args.resume:
        last_pt = run_output_dir / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume: {last_pt} not found.")
        print(f"[Resume Mode] Resuming C2 from {last_pt}")
        model = YOLO(str(last_pt))
        start_time = time.time()
        model.train(
            trainer=C2DetectionTrainer,
            resume=True,
            lambda_g=args.lambda_g,
            balance_enabled=balance_enabled,
            eqlv2_gamma=args.eqlv2_gamma,
            eqlv2_mu=args.eqlv2_mu,
            eqlv2_alpha=args.eqlv2_alpha,
            eqlv2_init_ratio=args.eqlv2_init_ratio,
            eqlv2_eps=args.eqlv2_eps,
            stop_after_epochs=args.stop_after_epochs,
        )
        elapsed = time.time() - start_time
    else:
        if run_output_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_output_dir}")

        train_kwargs = build_train_kwargs(
            dataset_yaml_path=dataset_yaml_path,
            project_dir=project_dir,
            run_name=run_name,
            epochs=args.epochs,
            seed=args.seed,
        )
        verify_args_against_e0(train_kwargs, e0_args_path, is_smoke_epochs=(args.epochs != FULL_SCHEDULE_EPOCHS))

        # Fresh scratch initialization strictly identical to E1
        model = YOLO(MODEL_ARCH)
        start_time = time.time()
        model.train(
            trainer=C2DetectionTrainer,
            lambda_g=args.lambda_g,
            balance_enabled=balance_enabled,
            eqlv2_gamma=args.eqlv2_gamma,
            eqlv2_mu=args.eqlv2_mu,
            eqlv2_alpha=args.eqlv2_alpha,
            eqlv2_init_ratio=args.eqlv2_init_ratio,
            eqlv2_eps=args.eqlv2_eps,
            stop_after_epochs=args.stop_after_epochs,
            **train_kwargs,
        )
        elapsed = time.time() - start_time

    meta: Dict[str, Any] = {
        "experiment": "C2_EQLv2_Gradient_Balancing",
        "experiment_name": run_name,
        "base_formulation": "E1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "balance_enabled": balance_enabled,
        "eqlv2_gamma": args.eqlv2_gamma,
        "eqlv2_mu": args.eqlv2_mu,
        "eqlv2_alpha": args.eqlv2_alpha,
        "eqlv2_init_ratio": args.eqlv2_init_ratio,
        "eqlv2_eps": args.eqlv2_eps,
        "lambda_g": args.lambda_g,
        "epochs_configured": args.epochs,
        "stop_after_epochs": args.stop_after_epochs,
        "seed": args.seed,
        "resumed": bool(args.resume),
        "duration_seconds": round(elapsed, 2),
        "test_split_accessed": False,
        "audit_statistics_train_val_only": audit_stats,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": sys.version,
    }
    state_path = run_output_dir / "c2_eqlv2_state.json"
    if state_path.is_file():
        meta["final_eqlv2_state"] = json.loads(state_path.read_text(encoding="utf-8"))
    (run_output_dir / "experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[C2 COMPLETE] {run_name} finished in {elapsed:.1f}s ({elapsed / 60:.2f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
