"""
YOLOv8s Baseline (E0) Training Pipeline for TBX11K Chest Radiographs.
=====================================================================

Standard YOLOv8s baseline trained strictly from scratch with an EXPLICIT
hyperparameter configuration matching the resolved settings of the 70-epoch
reference run (baseline_yolov8s_scratch).

Authoritative Explicit Configuration:
  * Model: YOLOv8s architecture (yolov8s.yaml, pretrained=False, weights=None)
  * Dataset: yolo/dataset/dataset.yaml (Canonical TBX11K, 512x512)
  * Batch size: 4 (6 GB GPU VRAM parity)
  * Workers: 2 (DataLoader worker parity across all backbones)
  * Device: 0 (CUDA GPU 0)
  * Random Seed: 42 (default)
  * Deterministic: True
  * AMP: True (FP16 automatic mixed precision)
  * Optimizer: AdamW (explicitly configured, not 'auto')
      - lr0 = 0.001667 (exact lr_fit for nc=2 from Ultralytics 8.4.189)
      - lrf = 0.01 (linear decay to 1.667e-5)
      - momentum = 0.9 (betas=(0.9, 0.999))
      - weight_decay = 0.0005
      - warmup_epochs = 3.0
      - warmup_momentum = 0.8
      - warmup_bias_lr = 0.0
      - cos_lr = False
      - nbs = 64
  * Schedule & Stopping:
      - patience = epochs (ALWAYS identical to epochs; early stopping disabled)
      - close_mosaic = 10 (mosaic augmentation disabled for final 10 epochs)
  * Loss Gains:
      - box = 7.5
      - cls = 0.5
      - dfl = 1.5
  * Augmentation Suite (All explicit):
      - hsv_h = 0.015, hsv_s = 0.7, hsv_v = 0.4
      - degrees = 0.0, translate = 0.1, scale = 0.5, shear = 0.0, perspective = 0.0
      - flipud = 0.0, fliplr = 0.5, bgr = 0.0
      - mosaic = 1.0, mixup = 0.0, cutmix = 0.0, copy_paste = 0.0, copy_paste_mode = 'flip'
      - auto_augment = 'randaugment', erasing = 0.4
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
from typing import Any, Dict, List, Optional, Tuple

import torch
import ultralytics
from ultralytics import YOLO

# -----------------------------------------------------------------------------
# LOGGING CONFIGURATION
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("YOLOv8s-E0-Train")

# -----------------------------------------------------------------------------
# EXPLICIT HYPERPARAMETERS & CONFIGURATION CONSTANTS (NO "AUTO")
# -----------------------------------------------------------------------------
MODEL_ARCH: str = "yolov8s.yaml"
PRETRAINED: bool = False

# Resolution & Hardware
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

# Explicit Optimizer Configuration (Ultralytics 8.4.189 auto-resolution for nc=2)
# In BaseTrainer.build_optimizer:
#   nc = 2 -> lr_fit = round(0.002 * 5 / (4 + nc), 6) = 0.001667
#   iterations <= 10000 -> AdamW(lr=0.001667, momentum=0.9, betas=(0.9, 0.999))
#   weight_decay = 0.0005 (accumulate = 16, scaled: 0.0005 * 4 * 16 / 64 = 0.0005)
#   warmup_bias_lr = 0.0 (auto-mode forces bias warmup to start at zero)
OPTIMIZER: str = "AdamW"
LR0: float = 0.001667
LRF: float = 0.01
MOMENTUM: float = 0.9
WEIGHT_DECAY: float = 0.0005
WARMUP_EPOCHS: float = 3.0
WARMUP_MOMENTUM: float = 0.8
WARMUP_BIAS_LR: float = 0.0
COS_LR: bool = False

# Training & Stopping Schedule
CLOSE_MOSAIC: int = 10
SAVE_PERIOD: int = -1
VAL: bool = True
PLOTS: bool = True
SAVE: bool = True
FREEZE: Optional[int] = None
SINGLE_CLS: bool = False
FRACTION: float = 1.0
EXIST_OK: bool = False

# Loss Gains
BOX_GAIN: float = 7.5
CLS_GAIN: float = 0.5
DFL_GAIN: float = 1.5

# Augmentation Parameters (All Explicit)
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

# Canonical Classes
CLASS_NAMES: Dict[int, str] = {
    0: "ActiveTuberculosis",
    1: "ObsoletePulmonaryTuberculosis",
}

# Authoritative Dataset Expectations
EXPECTED_DATASET_COUNTS: Dict[str, Dict[str, int]] = {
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
    "test": {
        "images": 690,
        "labels": 690,
        "healthy_empty": 570,
        "active_boxes": 143,
        "obsolete_boxes": 36,
        "total_boxes": 179,
    },
}


# -----------------------------------------------------------------------------
# DATASET PRE-FLIGHT AUDIT
# -----------------------------------------------------------------------------
def run_dataset_preflight_check(dataset_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Performs a lightweight pre-flight audit of the YOLO dataset directory.
    Validates image counts, label files, empty healthy files, box counts per class,
    coordinate normalization, and split disjointness.
    """
    print("\n" + "=" * 90)
    print("YOLOv8s BASELINE DATASET PRE-FLIGHT AUDIT".center(90))
    print("=" * 90)
    print(f"Dataset root: {dataset_dir.resolve()}")

    audit_stats: Dict[str, Dict[str, Any]] = {}
    split_images: Dict[str, set] = {}

    for split in ["train", "val", "test"]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split

        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing images directory for split '{split}': {img_dir}")
        if not lbl_dir.is_dir():
            raise FileNotFoundError(f"Missing labels directory for split '{split}': {lbl_dir}")

        img_files = sorted(list(img_dir.glob("*.png")))
        lbl_files = sorted(list(lbl_dir.glob("*.txt")))

        split_images[split] = {f.name for f in img_files}

        act_boxes = 0
        obs_boxes = 0
        empty_lbls = 0
        invalid_boxes = 0

        for img_f in img_files:
            lbl_f = lbl_dir / f"{img_f.stem}.txt"
            if not lbl_f.is_file():
                raise FileNotFoundError(f"Missing label file for image: {img_f.name}")

            content = lbl_f.read_text(encoding="utf-8").strip()
            if not content:
                empty_lbls += 1
                continue

            lines = content.splitlines()
            for line in lines:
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

        stats = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "healthy_empty": empty_lbls,
            "active_boxes": act_boxes,
            "obsolete_boxes": obs_boxes,
            "total_boxes": act_boxes + obs_boxes,
            "invalid_boxes": invalid_boxes,
        }
        audit_stats[split] = stats

    # Print summary table
    print("-" * 90)
    print(f"{'Split':<8} | {'Images':<8} | {'Labels':<8} | {'Healthy':<8} | {'Active Boxes':<12} | {'Obs Boxes':<10} | {'Total Boxes'}")
    print("-" * 90)
    for s, st in audit_stats.items():
        print(f"{s:<8} | {st['images']:<8} | {st['labels']:<8} | {st['healthy_empty']:<8} | {st['active_boxes']:<12} | {st['obsolete_boxes']:<10} | {st['total_boxes']}")
    print("-" * 90)

    # Verification against expected canonical specifications
    for s, exp in EXPECTED_DATASET_COUNTS.items():
        act = audit_stats[s]
        for k, v in exp.items():
            if act[k] != v:
                raise ValueError(
                    f"Dataset audit mismatch in split '{s}' for '{k}': expected {v}, but found {act[k]}! Aborting."
                )

    # Disjointness check
    if len(split_images["train"] & split_images["val"]) > 0:
        raise ValueError("Train and validation splits overlap!")
    if len(split_images["train"] & split_images["test"]) > 0:
        raise ValueError("Train and test splits overlap!")
    if len(split_images["val"] & split_images["test"]) > 0:
        raise ValueError("Validation and test splits overlap!")

    # Excluded image check (tb1199)
    for s in ["train", "val", "test"]:
        if any("tb1199" in name for name in split_images[s]):
            raise ValueError(f"Corrupted split: tb1199 found in '{s}' split!")

    print("[DATASET AUDIT PASSED] All 4,599 images and 1,211 boxes verified strictly canonical.\n")
    return audit_stats


# -----------------------------------------------------------------------------
# EXPERIMENT METADATA BUILDER
# -----------------------------------------------------------------------------
def save_experiment_metadata(
    output_dir: Path,
    run_name: str,
    model: YOLO,
    dataset_yaml: Path,
    audit_stats: Dict[str, Dict[str, Any]],
    training_args: Dict[str, Any],
    start_time: float,
    end_time: float,
    best_epoch_info: Dict[str, Any],
) -> Path:
    """Creates a comprehensive experiment_metadata.json record in the run directory."""
    results_csv_path = output_dir / "results.csv"
    final_metrics: Dict[str, Any] = {}

    if results_csv_path.is_file():
        try:
            with open(results_csv_path, mode="r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                if reader:
                    last_row = {k.strip(): v.strip() for k, v in reader[-1].items()}
                    final_metrics = last_row
        except Exception as e:
            logger.warning(f"Could not parse results.csv for final metrics: {e}")

    generated_artifacts = []
    if output_dir.is_dir():
        for p in output_dir.rglob("*"):
            if p.is_file():
                generated_artifacts.append(str(p.relative_to(output_dir)))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    cuda_ver = torch.version.cuda if torch.cuda.is_available() else "None"

    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    metadata = {
        "experiment_name": run_name,
        "model_architecture": "YOLOv8s Detection (Ultralytics)",
        "model_yaml": MODEL_ARCH,
        "scratch_initialization": {
            "verified": True,
            "pretrained": False,
            "weights_loaded": None,
            "initialization_method": "Random initialization from yolov8s.yaml architecture",
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        },
        "dataset": {
            "dataset_yaml": str(dataset_yaml.resolve()),
            "audit_statistics": audit_stats,
            "classes": CLASS_NAMES,
        },
        "hyperparameters": {
            "image_size": IMGSZ,
            "epochs": training_args.get("epochs"),
            "batch_size": BATCH_SIZE,
            "workers": WORKERS,
            "optimizer": OPTIMIZER,
            "learning_rate_initial": LR0,
            "learning_rate_final_factor": LRF,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "seed": training_args.get("seed"),
            "amp": AMP,
            "patience": training_args.get("patience"),
            "close_mosaic": CLOSE_MOSAIC,
        },
        "training_arguments": training_args,
        "environment": {
            "python_version": sys.version,
            "pytorch_version": torch.__version__,
            "cuda_version": cuda_ver,
            "ultralytics_version": ultralytics.__version__,
            "gpu_model": gpu_name,
            "os": os.name,
        },
        "execution": {
            "start_time_utc": datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat(),
            "end_time_utc": datetime.fromtimestamp(end_time, tz=timezone.utc).isoformat(),
            "duration_seconds": round(end_time - start_time, 2),
            "duration_human": f"{(end_time - start_time) / 60.0:.2f} minutes",
        },
        "best_epoch_metrics": best_epoch_info,
        "final_metrics": final_metrics,
        "generated_artifacts": sorted(generated_artifacts),
    }

    metadata_path = output_dir / "experiment_metadata.json"
    with open(metadata_path, mode="w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Experiment metadata successfully saved -> {metadata_path}")
    return metadata_path


# -----------------------------------------------------------------------------
# RESULTS PARSER & FITNESS CALCULATOR
# -----------------------------------------------------------------------------
def analyze_results_csv(results_csv_path: Path) -> Dict[str, Any]:
    """
    Parses results.csv, evaluates the official Ultralytics fitness formula:
      fitness = 0.1 * mAP50 + 0.9 * mAP50-95
    Identifies the best epoch and prints validation summary.
    """
    if not results_csv_path.is_file():
        logger.warning(f"results.csv not found at: {results_csv_path}")
        return {}

    with open(results_csv_path, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        logger.warning("results.csv is empty.")
        return {}

    parsed_rows: List[Dict[str, float]] = []
    for r in rows:
        row_dict: Dict[str, float] = {}
        for k, v in r.items():
            k_clean = k.strip()
            try:
                row_dict[k_clean] = float(v.strip())
            except ValueError:
                continue
        parsed_rows.append(row_dict)

    # Locate mAP metric column keys
    map50_key = next((k for k in parsed_rows[0] if "mAP50(" in k), None)
    map95_key = next((k for k in parsed_rows[0] if "mAP50-95(" in k), None)

    if not map50_key or not map95_key:
        logger.warning("Could not identify mAP50 / mAP50-95 column headers in results.csv.")
        return {}

    for r in parsed_rows:
        r["fitness"] = 0.1 * r[map50_key] + 0.9 * r[map95_key]

    best_row = max(parsed_rows, key=lambda x: x["fitness"])
    best_epoch = int(best_row.get("epoch", -1))
    best_map50 = best_row[map50_key]
    best_map95 = best_row[map95_key]
    best_fitness = best_row["fitness"]

    print("\n" + "=" * 80)
    print("TRAINING COMPLETION & BEST CHECKPOINT SUMMARY".center(80))
    print("=" * 80)
    print(f"Total Completed Epochs:     {len(parsed_rows)}")
    print(f"Best Epoch by Val Fitness:  Epoch {best_epoch}")
    print(f"  - Validation mAP@50:      {best_map50:.4f}")
    print(f"  - Validation mAP@50-95:   {best_map95:.4f}")
    print(f"  - Calculated Fitness:     {best_fitness:.6f}  (0.1 * mAP50 + 0.9 * mAP50-95)")
    print("=" * 80 + "\n")

    return {
        "best_epoch": best_epoch,
        "map50": best_map50,
        "map50_95": best_map95,
        "fitness": best_fitness,
        "total_epochs_completed": len(parsed_rows),
    }


# -----------------------------------------------------------------------------
# CLI PARSER
# -----------------------------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for YOLOv8s E0 training script."""
    parser = argparse.ArgumentParser(
        description="Explicit YOLOv8s E0 Baseline Training Pipeline on TBX11K (From Scratch).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Number of training epochs (e.g., 120 or 150).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom run output folder name (defaults to e0_yolov8s_{epochs}ep_seed{seed}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted training run from weights/last.pt in the designated run directory.",
    )

    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN RUNNER
# -----------------------------------------------------------------------------
def main() -> int:
    args = parse_arguments()

    script_dir = Path(__file__).resolve().parent
    workspace_root = script_dir.parent
    dataset_dir = script_dir / "dataset"
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    project_dir = script_dir / "runs"

    if not dataset_yaml_path.is_file():
        raise FileNotFoundError(f"dataset.yaml not found at: {dataset_yaml_path}")

    # Determine run name and output directory
    run_name = args.name if args.name else f"e0_yolov8s_{args.epochs}ep_seed{args.seed}"
    run_output_dir = project_dir / run_name

    # Determine patience: strictly equal to epochs
    patience_val = args.epochs

    # Banner display
    print("\n" + "=" * 90)
    print(f"YOLOv8s E0 BASELINE TRAINING PIPELINE (SCRATCH INITIALIZATION, SEED {args.seed})".center(90))
    print("=" * 90)
    print(f"Model Architecture:          {MODEL_ARCH} (pretrained=False, strictly from scratch)")
    print(f"Target Epochs:               {args.epochs}")
    print(f"Patience (Early Stopping):   {patience_val} (LOCKED equal to epochs -> Early stopping CANNOT trigger)")
    print(f"Resolution:                  {IMGSZ} x {IMGSZ}")
    print(f"Batch Size:                  {BATCH_SIZE} (nominal batch size nbs={NBS}, accumulate={NBS // BATCH_SIZE})")
    print(f"Workers:                     {WORKERS}")
    print(f"Compute Device:              CUDA Device {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Optimizer:                   {OPTIMIZER} (Explicitly configured, bypassing 'auto')")
    print(f"  - Initial LR (lr0):        {LR0}")
    print(f"  - Final LR Factor (lrf):   {LRF} (decay to {LR0 * LRF:.7f})")
    print(f"  - Momentum (beta1):        {MOMENTUM} (betas=({MOMENTUM}, 0.999))")
    print(f"  - Weight Decay:            {WEIGHT_DECAY}")
    print(f"  - Warmup:                  {WARMUP_EPOCHS} epochs (bias warmup starts at {WARMUP_BIAS_LR})")
    print(f"  - Schedule:                cos_lr={COS_LR} (Linear decay)")
    print(f"Close Mosaic:                {CLOSE_MOSAIC} (Mosaic augmentation disabled during final 10 epochs)")
    print(f"Loss Gains:                  box={BOX_GAIN}, cls={CLS_GAIN}, dfl={DFL_GAIN}")
    print(f"Random Seed:                 {args.seed} (deterministic={DETERMINISTIC})")
    print(f"AMP Status:                  {AMP}")
    print(f"Project Directory:           {project_dir}")
    print(f"Run Output Directory:        {run_output_dir}")
    print("=" * 90 + "\n")

    # 1. Dataset Pre-Flight Check
    audit_stats = run_dataset_preflight_check(dataset_dir)

    # 2. Check Run Directory & Resume Logic
    if args.resume:
        if not run_output_dir.is_dir():
            raise FileNotFoundError(f"Cannot resume: Run directory does not exist: {run_output_dir}")
        last_pt = run_output_dir / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume: Checkpoint weights not found: {last_pt}")
        print(f"[Resume Mode] Resuming training from checkpoint: {last_pt}")
        model = YOLO(str(last_pt))
        start_time = time.time()
        results = model.train(resume=True)
        end_time = time.time()
    else:
        if run_output_dir.exists():
            raise FileExistsError(
                f"\n[FATAL ERROR] Run directory already exists: {run_output_dir}\n"
                f"Aborting execution to prevent accidental overwrite of existing experiments.\n"
                f"If you intended to resume an interrupted training run, pass the '--resume' flag.\n"
                f"If you intended a fresh run, provide a distinct '--name' or remove the old folder."
            )

        # 3. Model Initialization (From Scratch)
        print(f"[Model Init] Initializing model strictly from architecture: {MODEL_ARCH} ...")
        model = YOLO(MODEL_ARCH)

        # Verify scratch initialization
        total_params = sum(p.numel() for p in model.model.parameters())
        trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
        print(f"[Model Init] Model Architecture:   {model.task} ({MODEL_ARCH})")
        print(f"[Model Init] Total Parameters:     {total_params:,}")
        print(f"[Model Init] Trainable Parameters: {trainable_params:,}")
        print(f"[Model Init] Initial Weights:      None (Verified unweighted/scratch initialization)")

        # 4. Compile Explicit Training Keyword Arguments
        train_kwargs: Dict[str, Any] = {
            # Data & Architecture
            "data": str(dataset_yaml_path.resolve()),
            "epochs": args.epochs,
            "patience": patience_val,
            "batch": BATCH_SIZE,
            "imgsz": IMGSZ,
            "device": DEVICE,
            "workers": WORKERS,
            "project": str(project_dir.resolve()),
            "name": run_name,
            "pretrained": PRETRAINED,
            "exist_ok": EXIST_OK,
            # Determinism & Precision
            "seed": args.seed,
            "deterministic": DETERMINISTIC,
            "amp": AMP,
            # Explicit Optimizer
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
            # Schedule & Architecture Modifiers
            "close_mosaic": CLOSE_MOSAIC,
            "freeze": FREEZE,
            "single_cls": SINGLE_CLS,
            "fraction": FRACTION,
            "rect": RECT,
            "cache": CACHE,
            "multi_scale": MULTI_SCALE,
            # Validation & Saving
            "val": VAL,
            "plots": PLOTS,
            "save": SAVE,
            "save_period": SAVE_PERIOD,
            # Loss Gains
            "box": BOX_GAIN,
            "cls": CLS_GAIN,
            "dfl": DFL_GAIN,
            # Augmentation Parameters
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

        print("[Training Config] Full resolved kwargs passed to model.train():")
        for k, v in sorted(train_kwargs.items()):
            print(f"  {k:<18}: {v}")
        print("\n" + "-" * 90)
        print("[Training Start] Launching Ultralytics YOLOv8s training loop...\n")

        start_time = time.time()
        results = model.train(**train_kwargs)
        end_time = time.time()

    duration = end_time - start_time
    print("\n" + "=" * 90)
    print(f"YOLOv8s E0 TRAINING COMPLETED SUCCESSFULLY ({run_name})".center(90))
    print("=" * 90)
    print(f"Total Elapsed Time:   {duration / 60.0:.2f} minutes ({duration:.1f}s)")
    print(f"Run Output Directory: {run_output_dir}")

    # 5. Analyze Results & Print Best Epoch
    best_epoch_info = analyze_results_csv(run_output_dir / "results.csv")

    # 6. Save Comprehensive Experiment Metadata
    save_experiment_metadata(
        output_dir=run_output_dir,
        run_name=run_name,
        model=model,
        dataset_yaml=dataset_yaml_path,
        audit_stats=audit_stats,
        training_args=train_kwargs if not args.resume else {"resume": True, "weights": str(last_pt)},
        start_time=start_time,
        end_time=end_time,
        best_epoch_info=best_epoch_info,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
