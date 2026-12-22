"""
Unified Validation-Only Evaluation: E1 vs C1 vs C2 (YOLOv8s + Global Head).
===========================================================================

Evaluates the three completed, frozen validation-selected `best.pt` checkpoints:
  - E1: Primary joint baseline (YOLOv8s scratch + global head)
  - C1: E1 + Class-Balanced Generalized Focal Loss (beta=0.999, gamma=2.0)
  - C2: E1 + EQLv2-style positive/negative gradient balancing (gamma=12, mu=0.8, alpha=4)

Uses ONE single deterministic FP32 validation pass per model over the exact same
canonical 690-image TBX11K validation split (NEVER accesses the test split),
capturing in the same pass:
  1. Threshold-independent detection metrics from Ultralytics DetectionValidator
     (conf=0.001, iou=0.70, max_det=300, imgsz=512, batch=4, half=False):
       Overall P, R, mAP50, mAP50-95
       ActiveTuberculosis P, R, AP50, AP50-95
       ObsoletePulmonaryTuberculosis P, R, AP50, AP50-95
  2. Global image-level head probabilities (p_A, p_O) via the frozen E1 Detect
     pre-hook (`capture_neck_features_pre_hook`) + `model.global_head`:
       Active ROC-AUC, PR-AUC (average_precision_score), supplementary F1@0.5
       Obsolete ROC-AUC, PR-AUC (average_precision_score), supplementary F1@0.5
       Macro PR-AUC = (Active PR-AUC + Obsolete PR-AUC) / 2
       Macro ROC-AUC = (Active ROC-AUC + Obsolete ROC-AUC) / 2

Outputs are written exclusively under:
  yolo/standard_class_imbalance_control/unified_evaluation/
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import ultralytics
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from ultralytics import YOLO

EVAL_DIR = Path(__file__).resolve().parent
YOLO_DIR = EVAL_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
RESULTS_DIR = EVAL_DIR / "results"
LOGS_DIR = EVAL_DIR / "logs"

for p in (str(YOLO_E1_DIR), str(YOLO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, str(p))

from e1_global_head import E1DetectionValidator, capture_neck_features_pre_hook  # noqa: E402

DATASET_DIR = YOLO_DIR / "dataset"
VAL_IMG_DIR = DATASET_DIR / "images" / "val"
VAL_LBL_DIR = DATASET_DIR / "labels" / "val"

CLASS_NAMES: Dict[int, str] = {
    0: "ActiveTuberculosis",
    1: "ObsoletePulmonaryTuberculosis",
}

EXPECTED_VAL_IMAGES = 690
EXPECTED_ACTIVE_BOXES = 172
EXPECTED_OBSOLETE_BOXES = 23
EXPECTED_TOTAL_BOXES = 195
EXPECTED_ACTIVE_POS_IMGS = 108
EXPECTED_OBSOLETE_POS_IMGS = 17
EXPECTED_HEALTHY_IMGS = 570

# Shared frozen evaluation protocol settings (identical for E1, C1, C2)
EVAL_IMGSZ = 512
EVAL_BATCH = 4
EVAL_CONF = 0.001
EVAL_IOU = 0.70
EVAL_MAX_DET = 300
EVAL_HALF = False  # Strict FP32 for reproducibility & D1 parity
EVAL_DEVICE = "0" if torch.cuda.is_available() else "cpu"
SUPP_THRESHOLD = 0.50

MODELS_SPEC: List[Dict[str, Any]] = [
    {
        "model": "E1",
        "description": "Primary joint baseline (YOLOv8s scratch + global head, lambda_G=0.1)",
        "run_dir": YOLO_DIR / "runs" / "e1_yolov8s_150ep_seed42",
        "checkpoint": YOLO_DIR / "runs" / "e1_yolov8s_150ep_seed42" / "weights" / "best.pt",
    },
    {
        "model": "C1",
        "description": "E1 + Class-Balanced Generalized Focal Loss (beta=0.999, gamma=2.0, lambda_G=0.1)",
        "run_dir": YOLO_DIR / "standard_class_imbalance_control" / "c1" / "runs" / "c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2",
        "checkpoint": YOLO_DIR / "standard_class_imbalance_control" / "c1" / "runs" / "c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2" / "weights" / "best.pt",
    },
    {
        "model": "C2",
        "description": "E1 + EQLv2-style gradient balancing (gamma=12.0, mu=0.8, alpha=4.0, lambda_G=0.1)",
        "run_dir": YOLO_DIR / "standard_class_imbalance_control" / "c2" / "runs" / "c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4",
        "checkpoint": YOLO_DIR / "standard_class_imbalance_control" / "c2" / "runs" / "c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4" / "weights" / "best.pt",
    },
]


class DualLogger:
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._fh = open(log_path, "w", encoding="utf-8")

    def log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_class_names(raw_names: Any) -> Dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v).strip() for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {i: str(v).strip() for i, v in enumerate(raw_names)}
    raise RuntimeError(f"Unsupported model.names type: {type(raw_names)}")


def load_val_ground_truth() -> Tuple[List[str], Dict[str, Dict[str, int]]]:
    """Load canonical validation-split ground truth directly from labels/val/ ONLY."""
    img_files = sorted(VAL_IMG_DIR.glob("*.png"))
    img_names = [p.name for p in img_files]
    assert len(img_names) == EXPECTED_VAL_IMAGES, f"Expected {EXPECTED_VAL_IMAGES} val images, got {len(img_names)}"
    assert not any("tb1199" in n for n in img_names), "tb1199 unexpectedly present in val split!"

    gt: Dict[str, Dict[str, int]] = {}
    act_boxes = obs_boxes = healthy_cnt = act_pos = obs_pos = mixed_cnt = 0

    for img_f in img_files:
        lbl_f = VAL_LBL_DIR / f"{img_f.stem}.txt"
        if not lbl_f.is_file():
            raise FileNotFoundError(f"Missing validation label file: {lbl_f}")
        content = lbl_f.read_text(encoding="utf-8").strip()
        has_a = 0
        has_o = 0
        a_cnt = 0
        o_cnt = 0
        if content:
            for line in content.splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    raise ValueError(f"Malformed label line in {lbl_f}: {line!r}")
                cid = int(float(parts[0]))
                if cid == 0:
                    has_a = 1
                    a_cnt += 1
                    act_boxes += 1
                elif cid == 1:
                    has_o = 1
                    o_cnt += 1
                    obs_boxes += 1
                else:
                    raise ValueError(f"Unexpected class id {cid} in {lbl_f}")
        if has_a == 0 and has_o == 0:
            healthy_cnt += 1
        if has_a:
            act_pos += 1
        if has_o:
            obs_pos += 1
        if has_a and has_o:
            mixed_cnt += 1
        gt[img_f.name] = {"target_A": has_a, "target_O": has_o, "boxes_A": a_cnt, "boxes_O": o_cnt}

    assert act_boxes == EXPECTED_ACTIVE_BOXES, f"Active boxes mismatch: {act_boxes}"
    assert obs_boxes == EXPECTED_OBSOLETE_BOXES, f"Obsolete boxes mismatch: {obs_boxes}"
    assert act_boxes + obs_boxes == EXPECTED_TOTAL_BOXES, f"Total boxes mismatch: {act_boxes + obs_boxes}"
    assert act_pos == EXPECTED_ACTIVE_POS_IMGS, f"Active+ imgs mismatch: {act_pos}"
    assert obs_pos == EXPECTED_OBSOLETE_POS_IMGS, f"Obsolete+ imgs mismatch: {obs_pos}"
    assert healthy_cnt == EXPECTED_HEALTHY_IMGS, f"Healthy imgs mismatch: {healthy_cnt}"

    return img_names, gt


def inspect_run_metadata(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Read and verify checkpoint manifest details before evaluation."""
    ckpt: Path = spec["checkpoint"]
    run_dir: Path = spec["run_dir"]
    if not ckpt.is_file():
        raise FileNotFoundError(f"{spec['model']} checkpoint missing: {ckpt}")

    args_yaml_path = run_dir / "args.yaml"
    results_csv_path = run_dir / "results.csv"
    meta_json_path = run_dir / "experiment_metadata.json"
    if not args_yaml_path.is_file() or not results_csv_path.is_file():
        raise FileNotFoundError(f"{spec['model']} missing args.yaml or results.csv in {run_dir}")

    args_cfg = yaml.safe_load(args_yaml_path.read_text(encoding="utf-8"))
    with open(results_csv_path, "r", encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if len(rows) != 150:
        raise ValueError(f"{spec['model']} expected 150 epochs in results.csv, found {len(rows)}")

    best_row = max(
        rows,
        key=lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]),
    )
    best_fitness = 0.1 * float(best_row["metrics/mAP50(B)"]) + 0.9 * float(best_row["metrics/mAP50-95(B)"])
    exp_meta = json.loads(meta_json_path.read_text(encoding="utf-8")) if meta_json_path.is_file() else {}

    # Inspect raw checkpoint dict metadata (without modifying)
    ckpt_obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    model_obj = ckpt_obj.get("ema") or ckpt_obj.get("model")
    if model_obj is None:
        raise ValueError(f"{spec['model']} checkpoint has neither 'ema' nor 'model' key.")
    has_gh = hasattr(model_obj, "global_head")
    if not has_gh:
        raise ValueError(f"{spec['model']} checkpoint missing 'global_head'!")
    param_count = int(sum(p.numel() for p in model_obj.parameters()))
    gh_param_count = int(sum(p.numel() for p in model_obj.global_head.parameters()))
    names = normalize_class_names(model_obj.names)
    if names != CLASS_NAMES:
        raise ValueError(f"{spec['model']} class names mismatch: {names} vs {CLASS_NAMES}")

    return {
        "model": spec["model"],
        "description": spec["description"],
        "run_dir": str(run_dir),
        "checkpoint_path": str(ckpt),
        "checkpoint_type": "best.pt",
        "checkpoint_size_bytes": int(ckpt.stat().st_size),
        "sha256_before": sha256_file(ckpt),
        "architecture": str(args_cfg.get("model")),
        "pretrained": bool(args_cfg.get("pretrained")),
        "total_parameters": param_count,
        "global_head_parameters": gh_param_count,
        "global_head_type": repr(model_obj.global_head),
        "class_names": names,
        "epochs": int(args_cfg.get("epochs")),
        "patience": int(args_cfg.get("patience")),
        "batch": int(args_cfg.get("batch")),
        "imgsz": int(args_cfg.get("imgsz")),
        "seed": int(args_cfg.get("seed")),
        "deterministic": bool(args_cfg.get("deterministic")),
        "amp": bool(args_cfg.get("amp")),
        "optimizer": str(args_cfg.get("optimizer")),
        "lr0": float(args_cfg.get("lr0")),
        "lrf": float(args_cfg.get("lrf")),
        "momentum": float(args_cfg.get("momentum")),
        "weight_decay": float(args_cfg.get("weight_decay")),
        "close_mosaic": int(args_cfg.get("close_mosaic")),
        "box_gain": float(args_cfg.get("box")),
        "cls_gain": float(args_cfg.get("cls")),
        "dfl_gain": float(args_cfg.get("dfl")),
        "lambda_g": float(exp_meta.get("lambda_g", 0.1)),
        "checkpoint_selection_rule": "fitness = 0.1 * mAP50 + 0.9 * mAP50-95 (validation split)",
        "best_epoch_from_results_csv": int(best_row["epoch"]),
        "best_epoch_fitness_results_csv": round(best_fitness, 6),
        "ckpt_recorded_epoch": ckpt_obj.get("epoch"),
        "ckpt_recorded_best_fitness": float(ckpt_obj.get("best_fitness")) if ckpt_obj.get("best_fitness") is not None else None,
        "metadata_ultralytics_version": exp_meta.get("ultralytics_version"),
        "metadata_pytorch_version": exp_meta.get("pytorch_version"),
        "metadata_duration_seconds": exp_meta.get("duration_seconds"),
        "checkpoint_saved_date": ckpt_obj.get("date"),
    }


class UnifiedValEvaluator(E1DetectionValidator):
    """
    Single deterministic FP32 validation pass capturing BOTH:
      1) Standard Ultralytics detection metrics (threshold-independent AP50, AP50-95, P, R)
      2) Global-head image-level probabilities (p_A, p_O) via Detect forward pre-hook
    """

    def init_metrics(self, model):
        super().init_metrics(model)
        inner = getattr(model, "model", model)
        self._e1_val_model = inner
        self._e1_records = []
        if not hasattr(inner, "global_head"):
            raise RuntimeError("Loaded checkpoint does not contain 'global_head'.")
        inner.float()
        if not inner.model[-1]._forward_pre_hooks:
            inner.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)

    def finalize_metrics(self, *args, **kwargs) -> None:
        # Never write side-effect CSVs into Ultralytics save_dir
        self._e1_is_final_val = False
        super().finalize_metrics(*args, **kwargs)


def run_single_model_eval(
    spec: Dict[str, Any],
    val_only_yaml: Path,
    img_names: List[str],
    gt_map: Dict[str, Dict[str, int]],
    logger: DualLogger,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model_name = spec["model"]
    ckpt_path = spec["checkpoint"]
    logger.log(f"--- Evaluating {model_name}: {ckpt_path} ---")

    # Ensure deterministic evaluation state per model
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    with tempfile.TemporaryDirectory() as tmp_out:
        validator = UnifiedValEvaluator(
            save_dir=Path(tmp_out),
            args=dict(
                model=str(ckpt_path),
                data=str(val_only_yaml),
                split="val",
                imgsz=EVAL_IMGSZ,
                batch=EVAL_BATCH,
                conf=EVAL_CONF,
                iou=EVAL_IOU,
                max_det=EVAL_MAX_DET,
                half=EVAL_HALF,
                device=EVAL_DEVICE,
                workers=0,
                plots=False,
                save=False,
                save_json=False,
                save_txt=False,
                verbose=False,
            ),
        )
        validator(model=str(ckpt_path))

    # 1. Extract threshold-independent detection metrics verifying ap_class_index explicitly
    bm = validator.metrics.box
    ap_cls_idx = [int(c) for c in bm.ap_class_index]
    assert ap_cls_idx == [0, 1], f"{model_name}: unexpected ap_class_index={ap_cls_idx}"

    det_row: Dict[str, Any] = {
        "model": model_name,
        "num_val_images": len(img_names),
        "num_val_instances": EXPECTED_TOTAL_BOXES,
        "conf": EVAL_CONF,
        "iou": EVAL_IOU,
        "max_det": EVAL_MAX_DET,
        "half_fp16": EVAL_HALF,
        "overall_precision": float(bm.mp),
        "overall_recall": float(bm.mr),
        "overall_mAP50": float(bm.map50),
        "overall_mAP50_95": float(bm.map),
        "active_precision": float(bm.p[0]),
        "active_recall": float(bm.r[0]),
        "active_AP50": float(bm.ap50[0]),
        "active_AP50_95": float(bm.ap[0]),
        "obsolete_precision": float(bm.p[1]),
        "obsolete_recall": float(bm.r[1]),
        "obsolete_AP50": float(bm.ap50[1]),
        "obsolete_AP50_95": float(bm.ap[1]),
        "fitness_0p1_0p9": float(0.1 * bm.map50 + 0.9 * bm.map),
    }

    # Verify sanity: overall mAP == mean of per-class AP
    assert abs(det_row["overall_mAP50"] - 0.5 * (det_row["active_AP50"] + det_row["obsolete_AP50"])) < 1e-6
    assert abs(det_row["overall_mAP50_95"] - 0.5 * (det_row["active_AP50_95"] + det_row["obsolete_AP50_95"])) < 1e-6

    # 2. Extract global-head probabilities & verify 100% alignment with val ground truth
    records = validator._e1_records
    assert len(records) == len(img_names), f"{model_name}: expected {len(img_names)} global records, got {len(records)}"
    rec_by_name = {r["image"]: r for r in records}
    assert set(rec_by_name.keys()) == set(img_names), f"{model_name}: image set mismatch between validator and labels/val!"

    y_a = np.zeros(len(img_names), dtype=np.int32)
    y_o = np.zeros(len(img_names), dtype=np.int32)
    p_a = np.zeros(len(img_names), dtype=np.float64)
    p_o = np.zeros(len(img_names), dtype=np.float64)

    for i, name in enumerate(img_names):
        rec = rec_by_name[name]
        gt = gt_map[name]
        assert rec["target_A"] == gt["target_A"], f"{model_name}: target_A mismatch on {name}"
        assert rec["target_O"] == gt["target_O"], f"{model_name}: target_O mismatch on {name}"
        y_a[i] = gt["target_A"]
        y_o[i] = gt["target_O"]
        p_a[i] = float(rec["p_A"])
        p_o[i] = float(rec["p_O"])

    assert np.all(np.isfinite(p_a)) and np.all((p_a >= 0.0) & (p_a <= 1.0))
    assert np.all(np.isfinite(p_o)) and np.all((p_o >= 0.0) & (p_o <= 1.0))

    act_roc = float(roc_auc_score(y_a, p_a))
    act_ap = float(average_precision_score(y_a, p_a))
    obs_roc = float(roc_auc_score(y_o, p_o))
    obs_ap = float(average_precision_score(y_o, p_o))
    macro_ap = float(0.5 * (act_ap + obs_ap))
    macro_roc = float(0.5 * (act_roc + obs_roc))
    act_f1_05 = float(f1_score(y_a, (p_a >= SUPP_THRESHOLD).astype(np.int32), zero_division=0))
    obs_f1_05 = float(f1_score(y_o, (p_o >= SUPP_THRESHOLD).astype(np.int32), zero_division=0))

    cls_row: Dict[str, Any] = {
        "model": model_name,
        "num_val_images": len(img_names),
        "active_pos_images": int(y_a.sum()),
        "active_neg_images": int((y_a == 0).sum()),
        "obsolete_pos_images": int(y_o.sum()),
        "obsolete_neg_images": int((y_o == 0).sum()),
        "active_ROC_AUC": act_roc,
        "active_PR_AUC_AP": act_ap,
        "obsolete_ROC_AUC": obs_roc,
        "obsolete_PR_AUC_AP": obs_ap,
        "macro_ROC_AUC": macro_roc,
        "macro_PR_AUC_AP": macro_ap,
        "active_mean_prob": float(p_a.mean()),
        "obsolete_mean_prob": float(p_o.mean()),
        "supp_active_F1_at_0p5": act_f1_05,
        "supp_obsolete_F1_at_0p5": obs_f1_05,
    }

    logger.log(
        f"[{model_name} Detection] P={det_row['overall_precision']:.4f} R={det_row['overall_recall']:.4f} "
        f"mAP50={det_row['overall_mAP50']:.4f} mAP50-95={det_row['overall_mAP50_95']:.4f} | "
        f"Active AP50={det_row['active_AP50']:.4f} AP50-95={det_row['active_AP50_95']:.4f} | "
        f"Obsolete AP50={det_row['obsolete_AP50']:.4f} AP50-95={det_row['obsolete_AP50_95']:.4f}"
    )
    logger.log(
        f"[{model_name} Global Head] Active ROC-AUC={act_roc:.4f} PR-AUC(AP)={act_ap:.4f} (F1@0.5={act_f1_05:.4f}) | "
        f"Obsolete ROC-AUC={obs_roc:.4f} PR-AUC(AP)={obs_ap:.4f} (F1@0.5={obs_f1_05:.4f}) | "
        f"Macro PR-AUC(AP)={macro_ap:.4f}"
    )
    return det_row, cls_row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = {}
            for k, v in r.items():
                out[k] = f"{v:.6f}" if isinstance(v, float) else v
            writer.writerow(out)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = DualLogger(LOGS_DIR / "evaluation_log.txt")

    try:
        logger.log("======================================================================")
        logger.log("UNIFIED VALIDATION EVALUATION: E1 vs C1 vs C2 (VALIDATION SPLIT ONLY)")
        logger.log("======================================================================")
        logger.log(f"Environment: ultralytics={ultralytics.__version__}, torch={torch.__version__}, python={sys.version.split()[0]}, device={EVAL_DEVICE}")
        logger.log(f"Shared protocol: imgsz={EVAL_IMGSZ}, batch={EVAL_BATCH}, conf={EVAL_CONF}, iou={EVAL_IOU}, max_det={EVAL_MAX_DET}, half={EVAL_HALF}")
        logger.log("Test split policy: STRICTLY UNTOUCHED (val-only temporary YAML created without 'test' key).")

        # Phase 1: Checkpoint manifest verification (before hashes)
        manifest_entries: List[Dict[str, Any]] = []
        for spec in MODELS_SPEC:
            entry = inspect_run_metadata(spec)
            manifest_entries.append(entry)
            logger.log(
                f"[Manifest] {entry['model']} best.pt | params={entry['total_parameters']:,} (global_head={entry['global_head_parameters']:,}) | "
                f"best_ep_csv={entry['best_epoch_from_results_csv']} (fit={entry['best_epoch_fitness_results_csv']:.6f}) | "
                f"sha256={entry['sha256_before']}"
            )

        # Confirm all three runs share identical non-imbalance training settings
        ref = manifest_entries[0]
        shared_keys = ["architecture", "pretrained", "epochs", "patience", "batch", "imgsz", "seed",
                       "deterministic", "amp", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
                       "close_mosaic", "box_gain", "cls_gain", "dfl_gain", "lambda_g"]
        for entry in manifest_entries[1:]:
            for k in shared_keys:
                if entry[k] != ref[k]:
                    raise ValueError(f"Training setting mismatch between E1 and {entry['model']} on '{k}': {ref[k]} vs {entry[k]}")
        logger.log("[Protocol Check] All 19 non-imbalance training settings match across E1, C1, and C2.")

        # Phase 2: Load and assert canonical val ground truth
        img_names, gt_map = load_val_ground_truth()
        mixed_count = sum(1 for v in gt_map.values() if v["target_A"] == 1 and v["target_O"] == 1)
        act_only = sum(1 for v in gt_map.values() if v["target_A"] == 1 and v["target_O"] == 0)
        obs_only = sum(1 for v in gt_map.values() if v["target_A"] == 0 and v["target_O"] == 1)
        healthy = sum(1 for v in gt_map.values() if v["target_A"] == 0 and v["target_O"] == 0)
        logger.log(
            f"[Val GT Verified] images={len(img_names)} | healthy={healthy}, active_only={act_only}, "
            f"obsolete_only={obs_only}, mixed={mixed_count} | active_pos={act_only + mixed_count}, "
            f"obsolete_pos={obs_only + mixed_count} | boxes: Active={EXPECTED_ACTIVE_BOXES}, Obsolete={EXPECTED_OBSOLETE_BOXES}, Total={EXPECTED_TOTAL_BOXES}"
        )

        # Build temporary val-only YAML (NO 'test' key anywhere!)
        with tempfile.TemporaryDirectory() as td:
            val_only_yaml = Path(td) / "dataset_val_only.yaml"
            val_cfg = {
                "path": str(DATASET_DIR.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "ActiveTuberculosis", 1: "ObsoletePulmonaryTuberculosis"},
            }
            val_only_yaml.write_text(yaml.safe_dump(val_cfg, sort_keys=False), encoding="utf-8")

            det_rows: List[Dict[str, Any]] = []
            cls_rows: List[Dict[str, Any]] = []
            for spec in MODELS_SPEC:
                det_r, cls_r = run_single_model_eval(spec, val_only_yaml, img_names, gt_map, logger)
                det_rows.append(det_r)
                cls_rows.append(cls_r)

        # Sanity check E1 global head ROC-AUC vs previously verified D1 FP32 run
        e1_cls = cls_rows[0]
        if abs(e1_cls["active_ROC_AUC"] - 0.9904) > 2e-3 or abs(e1_cls["obsolete_ROC_AUC"] - 0.9303) > 2e-3:
            logger.log(
                f"[WARNING] E1 global ROC-AUC differs from D1 reference (0.9904 / 0.9303): "
                f"{e1_cls['active_ROC_AUC']:.4f} / {e1_cls['obsolete_ROC_AUC']:.4f}"
            )
        else:
            logger.log(
                f"[Sanity PASS] E1 global ROC-AUC matches D1 reference (0.9904 / 0.9303): "
                f"{e1_cls['active_ROC_AUC']:.4f} / {e1_cls['obsolete_ROC_AUC']:.4f}"
            )

        # Build per_class_comparison.csv (with explicit deltas vs E1 and C2-C1)
        det_by_m = {r["model"]: r for r in det_rows}
        cls_by_m = {r["model"]: r for r in cls_rows}
        e1_d, c1_d, c2_d = det_by_m["E1"], det_by_m["C1"], det_by_m["C2"]
        e1_c, c1_c, c2_c = cls_by_m["E1"], cls_by_m["C1"], cls_by_m["C2"]

        comp_specs = [
            ("Overall", "mAP50-95", "detection_primary", e1_d["overall_mAP50_95"], c1_d["overall_mAP50_95"], c2_d["overall_mAP50_95"]),
            ("Overall", "mAP50", "detection_secondary", e1_d["overall_mAP50"], c1_d["overall_mAP50"], c2_d["overall_mAP50"]),
            ("Overall", "Precision", "detection_op_point", e1_d["overall_precision"], c1_d["overall_precision"], c2_d["overall_precision"]),
            ("Overall", "Recall", "detection_op_point", e1_d["overall_recall"], c1_d["overall_recall"], c2_d["overall_recall"]),
            ("Active", "AP50-95", "detection_safety", e1_d["active_AP50_95"], c1_d["active_AP50_95"], c2_d["active_AP50_95"]),
            ("Active", "AP50", "detection_secondary", e1_d["active_AP50"], c1_d["active_AP50"], c2_d["active_AP50"]),
            ("Active", "Precision", "detection_op_point", e1_d["active_precision"], c1_d["active_precision"], c2_d["active_precision"]),
            ("Active", "Recall", "detection_op_point", e1_d["active_recall"], c1_d["active_recall"], c2_d["active_recall"]),
            ("Obsolete", "AP50-95", "detection_critical_secondary", e1_d["obsolete_AP50_95"], c1_d["obsolete_AP50_95"], c2_d["obsolete_AP50_95"]),
            ("Obsolete", "AP50", "detection_critical_secondary", e1_d["obsolete_AP50"], c1_d["obsolete_AP50"], c2_d["obsolete_AP50"]),
            ("Obsolete", "Precision", "detection_op_point", e1_d["obsolete_precision"], c1_d["obsolete_precision"], c2_d["obsolete_precision"]),
            ("Obsolete", "Recall", "detection_op_point", e1_d["obsolete_recall"], c1_d["obsolete_recall"], c2_d["obsolete_recall"]),
            ("Global_Macro", "PR-AUC (AP)", "global_supporting", e1_c["macro_PR_AUC_AP"], c1_c["macro_PR_AUC_AP"], c2_c["macro_PR_AUC_AP"]),
            ("Global_Macro", "ROC-AUC", "global_supporting", e1_c["macro_ROC_AUC"], c1_c["macro_ROC_AUC"], c2_c["macro_ROC_AUC"]),
            ("Global_Active", "PR-AUC (AP)", "global_supporting", e1_c["active_PR_AUC_AP"], c1_c["active_PR_AUC_AP"], c2_c["active_PR_AUC_AP"]),
            ("Global_Active", "ROC-AUC", "global_supporting", e1_c["active_ROC_AUC"], c1_c["active_ROC_AUC"], c2_c["active_ROC_AUC"]),
            ("Global_Obsolete", "PR-AUC (AP)", "global_supporting", e1_c["obsolete_PR_AUC_AP"], c1_c["obsolete_PR_AUC_AP"], c2_c["obsolete_PR_AUC_AP"]),
            ("Global_Obsolete", "ROC-AUC", "global_supporting", e1_c["obsolete_ROC_AUC"], c1_c["obsolete_ROC_AUC"], c2_c["obsolete_ROC_AUC"]),
            ("Global_Active", "F1@0.5 (supp.)", "supplementary_threshold", e1_c["supp_active_F1_at_0p5"], c1_c["supp_active_F1_at_0p5"], c2_c["supp_active_F1_at_0p5"]),
            ("Global_Obsolete", "F1@0.5 (supp.)", "supplementary_threshold", e1_c["supp_obsolete_F1_at_0p5"], c1_c["supp_obsolete_F1_at_0p5"], c2_c["supp_obsolete_F1_at_0p5"]),
        ]
        per_class_rows = [
            {
                "scope": scope,
                "metric": metric,
                "role": role,
                "E1": v_e1,
                "C1": v_c1,
                "C2": v_c2,
                "C1_minus_E1": v_c1 - v_e1,
                "C2_minus_E1": v_c2 - v_e1,
                "C2_minus_C1": v_c2 - v_c1,
            }
            for scope, metric, role, v_e1, v_c1, v_c2 in comp_specs
        ]

        # Build unified_metrics.csv (one row per model combining key detection + global metrics)
        unified_rows: List[Dict[str, Any]] = []
        for m in ("E1", "C1", "C2"):
            d = det_by_m[m]
            c = cls_by_m[m]
            unified_rows.append({
                "model": m,
                "overall_precision": d["overall_precision"],
                "overall_recall": d["overall_recall"],
                "overall_mAP50": d["overall_mAP50"],
                "overall_mAP50_95": d["overall_mAP50_95"],
                "active_precision": d["active_precision"],
                "active_recall": d["active_recall"],
                "active_AP50": d["active_AP50"],
                "active_AP50_95": d["active_AP50_95"],
                "obsolete_precision": d["obsolete_precision"],
                "obsolete_recall": d["obsolete_recall"],
                "obsolete_AP50": d["obsolete_AP50"],
                "obsolete_AP50_95": d["obsolete_AP50_95"],
                "global_active_ROC_AUC": c["active_ROC_AUC"],
                "global_active_PR_AUC_AP": c["active_PR_AUC_AP"],
                "global_obsolete_ROC_AUC": c["obsolete_ROC_AUC"],
                "global_obsolete_PR_AUC_AP": c["obsolete_PR_AUC_AP"],
                "global_macro_ROC_AUC": c["macro_ROC_AUC"],
                "global_macro_PR_AUC_AP": c["macro_PR_AUC_AP"],
                "supp_global_active_F1_0p5": c["supp_active_F1_at_0p5"],
                "supp_global_obsolete_F1_0p5": c["supp_obsolete_F1_at_0p5"],
            })

        # Phase 6: After-evaluation SHA-256 verification
        all_hashes_ok = True
        for entry in manifest_entries:
            after_sha = sha256_file(Path(entry["checkpoint_path"]))
            entry["sha256_after"] = after_sha
            entry["sha256_unchanged"] = (after_sha == entry["sha256_before"])
            if not entry["sha256_unchanged"]:
                all_hashes_ok = False
                logger.log(f"[INTEGRITY FAIL] {entry['model']} checkpoint hash changed!")
            else:
                logger.log(f"[Integrity PASS] {entry['model']} checkpoint SHA-256 unchanged.")
        if not all_hashes_ok:
            raise RuntimeError("One or more checkpoint SHA-256 hashes changed during evaluation!")

        manifest_payload = {
            "evaluation_utc": datetime.now(timezone.utc).isoformat(),
            "split": "val",
            "test_split_accessed": False,
            "eds_used_for_selection": False,
            "protocol": {
                "imgsz": EVAL_IMGSZ,
                "batch": EVAL_BATCH,
                "conf": EVAL_CONF,
                "iou": EVAL_IOU,
                "max_det": EVAL_MAX_DET,
                "half_fp16": EVAL_HALF,
                "device": EVAL_DEVICE,
                "supplementary_global_threshold": SUPP_THRESHOLD,
            },
            "validation_dataset_counts": {
                "total_images": len(img_names),
                "healthy_images": healthy,
                "active_only_images": act_only,
                "obsolete_only_images": obs_only,
                "mixed_images": mixed_count,
                "active_positive_images": act_only + mixed_count,
                "active_negative_images": len(img_names) - (act_only + mixed_count),
                "obsolete_positive_images": obs_only + mixed_count,
                "obsolete_negative_images": len(img_names) - (obs_only + mixed_count),
                "active_boxes": EXPECTED_ACTIVE_BOXES,
                "obsolete_boxes": EXPECTED_OBSOLETE_BOXES,
                "total_boxes": EXPECTED_TOTAL_BOXES,
            },
            "environment": {
                "ultralytics_version": ultralytics.__version__,
                "pytorch_version": torch.__version__,
                "python_version": sys.version,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            "models": manifest_entries,
        }

        write_csv(RESULTS_DIR / "detection_metrics.csv", det_rows)
        write_csv(RESULTS_DIR / "global_classification_metrics.csv", cls_rows)
        write_csv(RESULTS_DIR / "per_class_comparison.csv", per_class_rows)
        write_csv(RESULTS_DIR / "unified_metrics.csv", unified_rows)
        (RESULTS_DIR / "checkpoint_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )

        logger.log("Saved all CSV and JSON result files under results/.")
        logger.log("UNIFIED VALIDATION EVALUATION COMPLETED SUCCESSFULLY.")
        return 0
    except Exception:
        logger.log("ERROR during unified evaluation:\n" + traceback.format_exc())
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
