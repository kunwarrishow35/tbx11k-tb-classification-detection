"""
E2 Final Validation Consolidation Script (Validation Split Only, NO Training).
===========================================================================

Evaluates the exact best.pt checkpoints of E2-A (0.01), E2-B (0.05), and
E2-C (0.10) on the canonical TBX11K VALIDATION split (690 images, 195 boxes)
and compares against the frozen E1 baseline outputs.

Also audits each run's val_global_head_predictions.csv (final epoch 150)
against its best.pt checkpoint. Never accesses the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from ultralytics import YOLO

YOLO_E2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_E2_DIR.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_E2_DIR), str(YOLO_E1_DIR), str(YOLO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diag_d1_noisyor import (  # noqa: E402
    EXPECTED_ACTIVE_POS,
    EXPECTED_OBSOLETE_POS,
    EXPECTED_VAL_IMAGES,
    D1RawScoreValidator,
    compute_eds,
    compute_ranking_metrics,
    verify_model_class_mapping,
)
from test import (  # noqa: E402
    extract_model_predictions,
    load_ground_truth,
    match_detections_for_image,
    run_threshold_optimization_sweep,
)


def compute_csv_metrics(csv_path: Path) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    y_a = df["target_A"].to_numpy(dtype=np.int32)
    y_o = df["target_O"].to_numpy(dtype=np.int32)
    p_a = df["p_A"].to_numpy(dtype=np.float64)
    p_o = df["p_O"].to_numpy(dtype=np.float64)
    m = compute_ranking_metrics(y_a, y_o, p_a, p_o)
    m["active_f1_at_0p5"] = float(f1_score(y_a, (p_a >= 0.5).astype(int), zero_division=0))
    m["obsolete_f1_at_0p5"] = float(f1_score(y_o, (p_o >= 0.5).astype(int), zero_division=0))
    m["num_rows"] = int(len(df))
    return m


def get_best_epoch_info(results_csv: Path) -> Dict[str, Any]:
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    fit = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    idx = int(fit.idxmax())
    return {
        "total_epochs": int(df["epoch"].iloc[-1]),
        "best_epoch": int(df.loc[idx, "epoch"]),
        "best_fitness": float(fit.loc[idx]),
        "duration_seconds": float(df["time"].iloc[-1]),
    }


def evaluate_e2_best_checkpoint(
    label: str,
    lambda_e: float,
    run_dir: Path,
    data_yaml: Path,
    val_img_dir: Path,
    val_lbl_dir: Path,
    out_dir: Path,
    imgsz: int = 512,
    batch_size: int = 4,
    device: str = "0",
) -> Dict[str, Any]:
    weights_path = run_dir / "weights" / "best.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing best.pt for {label}: {weights_path}")

    val_img_files = sorted(val_img_dir.glob("*.png"))
    val_img_names = [p.name for p in val_img_files]
    if len(val_img_names) != EXPECTED_VAL_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_VAL_IMAGES} val images, found {len(val_img_names)}.")
    val_gt = load_ground_truth(val_lbl_dir, val_img_names)

    yolo_model = YOLO(str(weights_path))
    verify_model_class_mapping(yolo_model.names)

    # 1. Single FP32 pass capturing detection mAP, global_head (p_A, p_O), and raw pre-NMS Noisy-OR (q_A_k5, q_O_k5)
    validator = D1RawScoreValidator(
        args=dict(
            model=str(weights_path),
            data=str(data_yaml),
            split="val",
            imgsz=imgsz,
            batch=batch_size,
            conf=0.001,
            iou=0.70,
            device=device,
            half=False,
            plots=False,
            save=False,
            verbose=False,
        )
    )
    val_stats = validator(model=str(weights_path))
    bm = validator.metrics.box
    det_map = {
        "map50": float(bm.map50),
        "map50_95": float(bm.map),
        "active_map50": float(bm.ap50[0]),
        "active_map50_95": float(bm.maps[0]),
        "obsolete_map50": float(bm.ap50[1]),
        "obsolete_map50_95": float(bm.maps[1]),
        "ultralytics_op_p": float(bm.mp),
        "ultralytics_op_r": float(bm.mr),
    }

    records = validator._d1_anchor_records
    rec_by_name = {r["image"]: r for r in records}
    if set(rec_by_name.keys()) != set(val_img_names):
        raise RuntimeError(f"Validation image mismatch for {label}.")

    aligned = [rec_by_name[n] for n in val_img_names]
    y_a = np.array([r["target_A"] for r in aligned], dtype=np.int32)
    y_o = np.array([r["target_O"] for r in aligned], dtype=np.int32)
    if int(y_a.sum()) != EXPECTED_ACTIVE_POS or int(y_o.sum()) != EXPECTED_OBSOLETE_POS:
        raise RuntimeError(f"Unexpected positive counts for {label}: A={y_a.sum()}, O={y_o.sum()}.")

    p_a = np.array([r["p_A"] for r in aligned], dtype=np.float64)
    p_o = np.array([r["p_O"] for r in aligned], dtype=np.float64)
    q_a_k5 = np.array([r["q_A_k5"] for r in aligned], dtype=np.float64)
    q_o_k5 = np.array([r["q_O_k5"] for r in aligned], dtype=np.float64)

    global_m = compute_ranking_metrics(y_a, y_o, p_a, p_o)
    global_m["active_f1_at_0p5"] = float(f1_score(y_a, (p_a >= 0.5).astype(int), zero_division=0))
    global_m["obsolete_f1_at_0p5"] = float(f1_score(y_o, (p_o >= 0.5).astype(int), zero_division=0))
    eds_k5 = compute_eds(p_a, p_o, q_a_k5, q_o_k5)

    # Save per-image CSV from best.pt
    slug = label.lower().replace("-", "_")
    pd.DataFrame(aligned).to_csv(out_dir / f"{slug}_per_image_val.csv", index=False)

    # 2. Box-level operating point tau via val sweep [0.01, 0.95] (same protocol as eval_e1.py)
    pred_map = extract_model_predictions(
        model=yolo_model,
        image_dir=val_img_dir,
        image_names=val_img_names,
        imgsz=imgsz,
        batch_size=batch_size,
        device=device,
        min_conf=0.001,
        nms_iou=0.70,
    )
    tau, best_rec, _ = run_threshold_optimization_sweep(
        gt_map=val_gt, pred_map=pred_map, iou_thresh=0.50, thresh_start=0.01, thresh_end=0.95, thresh_step=0.01
    )
    tot_tp = {0: 0, 1: 0}
    tot_fp = {0: 0, 1: 0}
    tot_fn = {0: 0, 1: 0}
    for fname, gts in val_gt.items():
        fpreds = [p for p in pred_map.get(fname, []) if p.conf >= tau]
        tp, fp, fn, _ = match_detections_for_image(gts, fpreds, iou_thresh=0.50)
        for c in (0, 1):
            tot_tp[c] += tp[c]
            tot_fp[c] += fp[c]
            tot_fn[c] += fn[c]

    box_op = {
        "tau": float(tau),
        "Active": {
            "precision": float(best_rec["active_precision"]),
            "recall": float(best_rec["active_recall"]),
            "f1": float(best_rec["active_f1"]),
            "tp": int(tot_tp[0]), "fp": int(tot_fp[0]), "fn": int(tot_fn[0]),
        },
        "Obsolete": {
            "precision": float(best_rec["obsolete_precision"]),
            "recall": float(best_rec["obsolete_recall"]),
            "f1": float(best_rec["obsolete_f1"]),
            "tp": int(tot_tp[1]), "fp": int(tot_fp[1]), "fn": int(tot_fn[1]),
        },
        "macro": {
            "precision": float(best_rec["macro_precision"]),
            "recall": float(best_rec["macro_recall"]),
            "f1": float(best_rec["macro_f1"]),
        },
    }

    ep_info = get_best_epoch_info(run_dir / "results.csv")
    final_ep_csv_m = compute_csv_metrics(run_dir / "val_global_head_predictions.csv")

    return {
        "model": label,
        "lambda_e": lambda_e,
        "weights": str(weights_path),
        "run_info": ep_info,
        "detection_map": det_map,
        "box_operating_point": box_op,
        "global_head_best_pt": global_m,
        "global_head_epoch150_csv": final_ep_csv_m,
        "eds_k5": eds_k5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E2 Final Validation Consolidation (val split only).")
    parser.add_argument("--split", type=str, default="val", help="Must be 'val'.")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if args.split.strip().lower() != "val":
        raise ValueError(f"REFUSED: eval_e2_val.py is validation-only (got --split '{args.split}').")

    out_dir = YOLO_E2_DIR / "val_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = YOLO_DIR / "dataset" / "dataset.yaml"
    val_img_dir = YOLO_DIR / "dataset" / "images" / "val"
    val_lbl_dir = YOLO_DIR / "dataset" / "labels" / "val"

    # Load frozen E1 baseline from existing saved validation outputs (no re-inference)
    e1_val_sum = json.loads((YOLO_E1_DIR / "eval_outputs" / "e1_val" / "val_summary.json").read_text(encoding="utf-8"))
    e1_d1_sum = json.loads((YOLO_E1_DIR / "d1_outputs" / "d1_summary.json").read_text(encoding="utf-8"))
    e1_df = pd.read_csv(YOLO_E1_DIR / "d1_outputs" / "d1_per_image_val.csv")
    e1_ya = e1_df["target_A"].to_numpy(dtype=np.int32)
    e1_yo = e1_df["target_O"].to_numpy(dtype=np.int32)
    e1_pa = e1_df["p_A"].to_numpy(dtype=np.float64)
    e1_po = e1_df["p_O"].to_numpy(dtype=np.float64)
    e1_run_dir = YOLO_DIR / "runs" / "e1_yolov8s_150ep_seed42"

    e1_entry = {
        "model": "E1",
        "lambda_e": 0.0,
        "weights": e1_val_sum["weights"],
        "run_info": get_best_epoch_info(e1_run_dir / "results.csv"),
        "detection_map": e1_val_sum["detection_map"],
        "box_operating_point": e1_val_sum["box_operating_point"],
        "global_head_best_pt": {
            **e1_d1_sum["global_head_metrics"],
            "active_f1_at_0p5": float(f1_score(e1_ya, (e1_pa >= 0.5).astype(int), zero_division=0)),
            "obsolete_f1_at_0p5": float(f1_score(e1_yo, (e1_po >= 0.5).astype(int), zero_division=0)),
        },
        "global_head_epoch150_csv": compute_csv_metrics(e1_run_dir / "val_global_head_predictions.csv"),
        "eds_k5": {
            "eds": e1_d1_sum["noisy_or_by_k"]["5"]["eds"],
            "eds_active": e1_d1_sum["noisy_or_by_k"]["5"]["eds_active"],
            "eds_obsolete": e1_d1_sum["noisy_or_by_k"]["5"]["eds_obsolete"],
        },
    }

    configs = [
        ("E2-A", 0.01, YOLO_DIR / "runs" / "e2_yolov8s_150ep_seed42_le0p01"),
        ("E2-B", 0.05, YOLO_DIR / "runs" / "e2_yolov8s_150ep_seed42_le0p05"),
        ("E2-C", 0.10, YOLO_DIR / "runs" / "e2_yolov8s_150ep_seed42_le0p10"),
    ]
    all_models = [e1_entry]
    for label, le, rdir in configs:
        all_models.append(
            evaluate_e2_best_checkpoint(
                label, le, rdir, data_yaml, val_img_dir, val_lbl_dir, out_dir,
                imgsz=args.imgsz, batch_size=args.batch_size, device=args.device,
            )
        )

    (out_dir / "e2_val_summary.json").write_text(json.dumps(all_models, indent=2), encoding="utf-8")

    # Build flat comparison CSV
    comp_rows = []
    for m in all_models:
        dm = m["detection_map"]
        bo = m["box_operating_point"]
        gh = m["global_head_best_pt"]
        eds = m["eds_k5"]
        ri = m["run_info"]
        comp_rows.append({
            "model": m["model"],
            "lambda_e": m["lambda_e"],
            "best_epoch": ri["best_epoch"],
            "duration_min": round(ri["duration_seconds"] / 60.0, 2),
            "map50": dm["map50"],
            "map50_95": dm["map50_95"],
            "active_ap50": dm["active_map50"],
            "active_ap50_95": dm["active_map50_95"],
            "obsolete_ap50": dm["obsolete_map50"],
            "obsolete_ap50_95": dm["obsolete_map50_95"],
            "ultralytics_op_p": dm["ultralytics_op_p"],
            "ultralytics_op_r": dm["ultralytics_op_r"],
            "box_tau": bo["tau"],
            "box_macro_p": bo["macro"]["precision"],
            "box_macro_r": bo["macro"]["recall"],
            "box_macro_f1": bo["macro"]["f1"],
            "box_obsolete_tp": bo["Obsolete"]["tp"],
            "global_active_ap": gh["active_ap"],
            "global_obsolete_ap": gh["obsolete_ap"],
            "global_macro_ap": gh["macro_ap"],
            "global_active_roc_auc": gh["active_roc_auc"],
            "global_obsolete_roc_auc": gh["obsolete_roc_auc"],
            "global_active_f1_0p5": gh["active_f1_at_0p5"],
            "global_obsolete_f1_0p5": gh["obsolete_f1_at_0p5"],
            "eds_k5": eds["eds"],
            "eds_active_k5": eds["eds_active"],
            "eds_obsolete_k5": eds["eds_obsolete"],
        })
    pd.DataFrame(comp_rows).to_csv(out_dir / "e2_val_comparison_table.csv", index=False)

    # Build epoch-150 CSV vs best.pt comparison CSV
    ep_rows = []
    for m in all_models:
        b = m["global_head_best_pt"]
        f = m["global_head_epoch150_csv"]
        ep_rows.append({
            "model": m["model"],
            "best_epoch": m["run_info"]["best_epoch"],
            "best_pt_active_ap": b["active_ap"],
            "ep150_csv_active_ap": f["active_ap"],
            "best_pt_obsolete_ap": b["obsolete_ap"],
            "ep150_csv_obsolete_ap": f["obsolete_ap"],
            "best_pt_macro_ap": b["macro_ap"],
            "ep150_csv_macro_ap": f["macro_ap"],
            "best_pt_active_roc": b["active_roc_auc"],
            "ep150_csv_active_roc": f["active_roc_auc"],
            "best_pt_obsolete_roc": b["obsolete_roc_auc"],
            "ep150_csv_obsolete_roc": f["obsolete_roc_auc"],
        })
    pd.DataFrame(ep_rows).to_csv(out_dir / "e2_val_epoch150_vs_bestpt.csv", index=False)
    print(f"Saved E2 validation consolidation to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
