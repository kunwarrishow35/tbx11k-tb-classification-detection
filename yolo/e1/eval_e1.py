"""
Validation-Only Evaluation & Comparison Script for E0 vs. E1 (YOLOv8s).
======================================================================

Evaluates E0 (baseline) and E1 (baseline + global image-level head) on the
canonical TBX11K VALIDATION split ONLY (690 images, 195 boxes) using the exact
same code path for detection and derived image-level metrics, plus global-head
evaluation for E1.

Refuses to run on the test split to prevent test-set leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from ultralytics import YOLO

# Add yolo/ and yolo/e1/ to sys.path to reuse yolo/test.py and e1_global_head.py
SCRIPT_DIR = Path(__file__).resolve().parent
YOLO_DIR = SCRIPT_DIR.parent
if str(YOLO_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from e1_global_head import E1DetectionValidator, capture_neck_features_pre_hook  # noqa: E402
from test import (  # noqa: E402
    CLASS_NAMES,
    extract_model_predictions,
    load_ground_truth,
    match_detections_for_image,
    run_threshold_optimization_sweep,
)


def eval_binary_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    used_fallback: bool = False,
) -> Dict[str, Any]:
    """Compute binary classification metrics at a given threshold."""
    y_pred = (y_score >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except Exception:
        roc_auc = None
    try:
        pr_auc = float(average_precision_score(y_true, y_score))
    except Exception:
        pr_auc = None

    return {
        "threshold": float(threshold),
        "used_fallback_tau": used_fallback,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": p,
        "recall": r,
        "f1": f1,
        "specificity": spec,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def tune_binary_threshold_max_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fallback_tau: float,
    start: float = 0.01,
    end: float = 0.95,
    step: float = 0.01,
) -> Tuple[float, Dict[str, Any]]:
    """
    Sweeps tau in [0.01, 0.95] step 0.01 maximizing F1 (strictly-greater tie-break).
    Falls back to `fallback_tau` if F1 is 0.0 at every threshold.
    """
    thresholds = np.arange(start, end + 1e-5, step)
    best_f1 = -1.0
    best_tau = fallback_tau
    any_nonzero = False

    for t in thresholds:
        t_val = float(np.round(t, 4))
        y_pred = (y_score >= t_val).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > 0.0:
            any_nonzero = True
        if f1 > best_f1:
            best_f1 = f1
            best_tau = t_val

    used_fallback = False
    if not any_nonzero:
        best_tau = float(fallback_tau)
        used_fallback = True

    return best_tau, eval_binary_at_threshold(y_true, y_score, best_tau, used_fallback=used_fallback)


def evaluate_image_scores(
    image_names: List[str],
    y_act: np.ndarray,
    y_obs: np.ndarray,
    s_act: np.ndarray,
    s_obs: np.ndarray,
    fallback_tau: float,
    frozen_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    y_any = np.maximum(y_act, y_obs)
    s_any = np.maximum(s_act, s_obs)

    if frozen_thresholds is not None:
        tau_a = float(frozen_thresholds["Active"])
        tau_o = float(frozen_thresholds["Obsolete"])
        tau_any = float(frozen_thresholds["AnyTB"])
        m_a = eval_binary_at_threshold(y_act, s_act, tau_a)
        m_o = eval_binary_at_threshold(y_obs, s_obs, tau_o)
        m_any = eval_binary_at_threshold(y_any, s_any, tau_any)
    else:
        tau_a, m_a = tune_binary_threshold_max_f1(y_act, s_act, fallback_tau=fallback_tau)
        tau_o, m_o = tune_binary_threshold_max_f1(y_obs, s_obs, fallback_tau=fallback_tau)
        tau_any, m_any = tune_binary_threshold_max_f1(y_any, s_any, fallback_tau=fallback_tau)

    return {
        "Active": m_a,
        "Obsolete": m_o,
        "AnyTB": m_any,
        "thresholds": {"Active": tau_a, "Obsolete": tau_o, "AnyTB": tau_any},
    }


class _EvalOnlyGlobalHeadValidator(E1DetectionValidator):
    """Runs stock DetectionValidator preprocessing + captures global_head probabilities on val."""

    def init_metrics(self, model):
        super().init_metrics(model)
        # AutoBackend wraps PyTorch DetectionModel as model.model in standalone val()
        inner = getattr(model, "model", model)
        self._e1_val_model = inner
        self._e1_records = []
        if hasattr(inner, "global_head"):
            inner.global_head.float()
            if not inner.model[-1]._forward_pre_hooks:
                inner.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)

    def finalize_metrics(self, *args, **kwargs) -> None:
        # Skip writing val_global_head_predictions.csv into Ultralytics save_dir; we save explicitly
        self._e1_is_final_val = False
        super().finalize_metrics(*args, **kwargs)


def evaluate_single_model(
    model_label: str,
    weights_path: Path,
    data_yaml: Path,
    img_dir: Path,
    lbl_dir: Path,
    out_dir: Path,
    split: str = "val",
    frozen_summary: Optional[Dict[str, Any]] = None,
    imgsz: int = 512,
    batch_size: int = 4,
    device: str = "0",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_files = sorted(img_dir.glob("*.png"))
    img_names = [p.name for p in img_files]
    gt_map = load_ground_truth(lbl_dir, img_names)

    # 1. Stock Ultralytics val (conf=0.001) on target split
    yolo_model = YOLO(str(weights_path))
    val_res = yolo_model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch_size,
        conf=0.001,
        iou=0.70,
        device=device,
        plots=False,
        save=False,
        verbose=False,
    )
    bm = val_res.box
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

    # 2. Box-level operating point tau (tuned on val ONLY; frozen on test)
    pred_map = extract_model_predictions(
        model=yolo_model,
        image_dir=img_dir,
        image_names=img_names,
        imgsz=imgsz,
        batch_size=batch_size,
        device=device,
        min_conf=0.001,
        nms_iou=0.70,
    )
    if split == "val":
        tau, _, _ = run_threshold_optimization_sweep(
            gt_map=gt_map, pred_map=pred_map, iou_thresh=0.50, thresh_start=0.01, thresh_end=0.95, thresh_step=0.01
        )
    else:
        if frozen_summary is None:
            raise ValueError(f"frozen_summary is required for split='{split}'")
        tau = float(frozen_summary["box_operating_point"]["tau"])

    tot_tp = {0: 0, 1: 0}
    tot_fp = {0: 0, 1: 0}
    tot_fn = {0: 0, 1: 0}
    for fname, gts in gt_map.items():
        fpreds = [p for p in pred_map.get(fname, []) if p.conf >= tau]
        tp, fp, fn, _ = match_detections_for_image(gts, fpreds, iou_thresh=0.50)
        for c in (0, 1):
            tot_tp[c] += tp[c]
            tot_fp[c] += fp[c]
            tot_fn[c] += fn[c]

    def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return p, r, f1

    act_p, act_r, act_f1 = prf(tot_tp[0], tot_fp[0], tot_fn[0])
    obs_p, obs_r, obs_f1 = prf(tot_tp[1], tot_fp[1], tot_fn[1])
    box_op = {
        "tau": float(tau),
        "Active": {
            "precision": act_p,
            "recall": act_r,
            "f1": act_f1,
            "tp": int(tot_tp[0]),
            "fp": int(tot_fp[0]),
            "fn": int(tot_fn[0]),
        },
        "Obsolete": {
            "precision": obs_p,
            "recall": obs_r,
            "f1": obs_f1,
            "tp": int(tot_tp[1]),
            "fp": int(tot_fp[1]),
            "fn": int(tot_fn[1]),
        },
        "macro": {
            "precision": float((act_p + obs_p) / 2.0),
            "recall": float((act_r + obs_r) / 2.0),
            "f1": float((act_f1 + obs_f1) / 2.0),
        },
    }

    # 3. Derived image-level scores from detections
    y_act = np.array([1 if any(g.class_id == 0 for g in gt_map[n]) else 0 for n in img_names], dtype=np.int32)
    y_obs = np.array([1 if any(g.class_id == 1 for g in gt_map[n]) else 0 for n in img_names], dtype=np.int32)
    s_act = np.array(
        [max([p.conf for p in pred_map[n] if p.class_id == 0], default=0.0) for n in img_names],
        dtype=np.float32,
    )
    s_obs = np.array(
        [max([p.conf for p in pred_map[n] if p.class_id == 1], default=0.0) for n in img_names],
        dtype=np.float32,
    )
    frozen_derived_th = frozen_summary["image_level_derived"]["thresholds"] if frozen_summary is not None else None
    derived_img = evaluate_image_scores(
        img_names, y_act, y_obs, s_act, s_obs, fallback_tau=tau, frozen_thresholds=frozen_derived_th
    )

    # 4. E1 ONLY: global head via _EvalOnlyGlobalHeadValidator
    global_head_img: Optional[Dict[str, Any]] = None
    p_a_arr: Optional[np.ndarray] = None
    p_o_arr: Optional[np.ndarray] = None

    if hasattr(yolo_model.model, "global_head"):
        validator = _EvalOnlyGlobalHeadValidator(
            args=dict(
                model=str(weights_path),
                data=str(data_yaml),
                split=split,
                imgsz=imgsz,
                batch=batch_size,
                conf=0.001,
                iou=0.70,
                device=device,
                plots=False,
                save=False,
                verbose=False,
            )
        )
        validator(model=str(weights_path))
        rec_by_name = {r["image"]: r for r in validator._e1_records}
        p_a_arr = np.array([rec_by_name[n]["p_A"] for n in img_names], dtype=np.float32)
        p_o_arr = np.array([rec_by_name[n]["p_O"] for n in img_names], dtype=np.float32)
        frozen_head_th = frozen_summary["image_level_global_head"]["thresholds"] if frozen_summary is not None else None
        global_head_img = evaluate_image_scores(
            img_names, y_act, y_obs, p_a_arr, p_o_arr, fallback_tau=tau, frozen_thresholds=frozen_head_th
        )

    # 5. Save per-image CSV and JSON summary
    per_img_csv = out_dir / f"per_image_{split}_predictions.csv"
    with open(per_img_csv, "w", newline="", encoding="utf-8") as f:
        fields = ["image", "target_A", "target_O", "det_max_A", "det_max_O"]
        if p_a_arr is not None:
            fields += ["head_p_A", "head_p_O"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, n in enumerate(img_names):
            row = {
                "image": n,
                "target_A": int(y_act[idx]),
                "target_O": int(y_obs[idx]),
                "det_max_A": float(s_act[idx]),
                "det_max_O": float(s_obs[idx]),
            }
            if p_a_arr is not None and p_o_arr is not None:
                row["head_p_A"] = float(p_a_arr[idx])
                row["head_p_O"] = float(p_o_arr[idx])
            writer.writerow(row)

    summary = {
        "model": model_label,
        "weights": str(weights_path),
        "split": split,
        "num_images": len(img_names),
        "detection_map": det_map,
        "box_operating_point": box_op,
        "image_level_derived": derived_img,
        "image_level_global_head": global_head_img,
    }
    (out_dir / f"{split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_comparison_outputs(e0: Dict[str, Any], e1: Dict[str, Any], eval_root: Path, split: str = "val") -> None:
    def fmt(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "N/A"

    def diff(a: Optional[float], b: Optional[float]) -> str:
        if a is None or b is None:
            return "N/A"
        return f"{a - b:+.4f}"

    rows = []
    # Detection mAP rows (compare E1 vs E0; E1 global head column = "—")
    for label, key in [
        ("Det mAP@50 (Overall)", "map50"),
        ("Det mAP@50-95 (Overall)", "map50_95"),
        ("Det AP@50 (Active)", "active_map50"),
        ("Det AP@50-95 (Active)", "active_map50_95"),
        ("Det AP@50 (Obsolete)", "obsolete_map50"),
        ("Det AP@50-95 (Obsolete)", "obsolete_map50_95"),
    ]:
        v0 = e0["detection_map"][key]
        v1 = e1["detection_map"][key]
        rows.append([label, fmt(v0), fmt(v1), "—", diff(v1, v0)])

    # Box-level P/R/F1 at tau
    for cls_key, cls_lbl in [("Active", "Active"), ("Obsolete", "Obsolete"), ("macro", "Macro")]:
        for m_key, m_lbl in [("precision", "P"), ("recall", "R"), ("f1", "F1")]:
            v0 = e0["box_operating_point"][cls_key][m_key]
            v1 = e1["box_operating_point"][cls_key][m_key]
            rows.append([f"Box {cls_lbl} {m_lbl} @ tau", fmt(v0), fmt(v1), "—", diff(v1, v0)])

    # Image-level metrics (E1 head minus E0 derived in last col)
    for cls_key, cls_lbl in [("Active", "Active"), ("Obsolete", "Obsolete"), ("AnyTB", "Any-TB")]:
        for m_key, m_lbl in [
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC"),
            ("precision", "P"),
            ("recall", "R"),
            ("f1", "F1"),
            ("specificity", "Spec"),
        ]:
            v0 = e0["image_level_derived"][cls_key][m_key]
            v1_box = e1["image_level_derived"][cls_key][m_key]
            v1_head = e1["image_level_global_head"][cls_key][m_key]
            rows.append([f"Image {cls_lbl} {m_lbl}", fmt(v0), fmt(v1_box), fmt(v1_head), diff(v1_head, v0)])

    csv_path = eval_root / f"comparison_{split}.csv"
    headers = ["Metric", "E0 (derived from boxes)", "E1 (derived from boxes)", "E1 (global head)", "Delta (E1 head - E0 derived / E1 - E0 det)"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    t0 = e0["box_operating_point"]["tau"]
    t1 = e1["box_operating_point"]["tau"]
    th_e0 = e0["image_level_derived"]["thresholds"]
    th_e1_b = e1["image_level_derived"]["thresholds"]
    th_e1_h = e1["image_level_global_head"]["thresholds"]

    if split == "val":
        caption = "**Validation split only, seed 42, single run; E0 = 150-epoch baseline, E1 = E0 + global head (lambda_G = 0.1).**"
    else:
        caption = "**Test split (single evaluation using frozen validation thresholds), seed 42, single run; E0 = 150-epoch baseline, E1 = E0 + global head (lambda_G = 0.1).**"

    md_lines = [
        caption,
        "",
        "| Metric | E0 (derived from boxes) | E1 (derived from boxes) | E1 (global head) | E1 head minus E0 derived (or E1 - E0 det) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")

    md_lines.extend([
        "",
        f"*Footnote — Box-level tau:* E0 = `{t0:.2f}`, E1 = `{t1:.2f}`. "
        f"*Image-level thresholds (Active / Obsolete / Any-TB):* "
        f"E0 derived = `{th_e0['Active']:.2f} / {th_e0['Obsolete']:.2f} / {th_e0['AnyTB']:.2f}`; "
        f"E1 derived = `{th_e1_b['Active']:.2f} / {th_e1_b['Obsolete']:.2f} / {th_e1_b['AnyTB']:.2f}`; "
        f"E1 global head = `{th_e1_h['Active']:.2f} / {th_e1_h['Obsolete']:.2f} / {th_e1_h['AnyTB']:.2f}`.",
    ])
    (eval_root / f"comparison_{split}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _load_frozen_val_summaries(frozen_paths: List[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if len(frozen_paths) == 1:
        p = Path(frozen_paths[0])
        if p.is_dir():
            p0 = p / "e0_val" / "val_summary.json"
            p1 = p / "e1_val" / "val_summary.json"
        else:
            raise ValueError("Provide 2 val_summary.json paths (E0 then E1) or 1 eval_outputs directory.")
    elif len(frozen_paths) == 2:
        p0, p1 = Path(frozen_paths[0]), Path(frozen_paths[1])
    else:
        raise ValueError(f"Expected 2 val_summary.json paths (or 1 directory), got {len(frozen_paths)}.")

    for p in (p0, p1):
        if not p.is_file():
            raise FileNotFoundError(f"Frozen validation summary not found: {p}")

    s0 = json.loads(p0.read_text(encoding="utf-8"))
    s1 = json.loads(p1.read_text(encoding="utf-8"))
    if s0.get("split") != "val" or s1.get("split") != "val":
        raise ValueError("Both --frozen-from-val summaries must have split == 'val'.")
    if s0.get("model") != "E0" or s1.get("model") != "E1":
        raise ValueError("Expected first frozen summary for E0 and second for E1.")
    return s0, s1


def main() -> int:
    parser = argparse.ArgumentParser(description="E0 vs E1 evaluation (val tuning, or test with frozen val thresholds).")
    parser.add_argument("--split", type=str, default="val", help="Split: 'val' or 'test' (test requires --frozen-from-val).")
    parser.add_argument(
        "--frozen-from-val",
        nargs="+",
        default=None,
        help="Required for --split test: paths to E0 and E1 val_summary.json (or eval_outputs directory).",
    )
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    split = args.split.strip().lower()
    if split not in {"val", "test"}:
        raise ValueError(f"Unsupported --split '{args.split}'. Expected 'val' or 'test'.")

    e0_frozen: Optional[Dict[str, Any]] = None
    e1_frozen: Optional[Dict[str, Any]] = None
    if split == "test":
        if not args.frozen_from_val:
            raise ValueError(
                "REFUSED: --split test is allowed ONLY when --frozen-from-val is given (pointing to val_summary.json files)."
            )
        e0_frozen, e1_frozen = _load_frozen_val_summaries(args.frozen_from_val)

    data_yaml = YOLO_DIR / "dataset" / "dataset.yaml"
    img_dir = YOLO_DIR / "dataset" / "images" / split
    lbl_dir = YOLO_DIR / "dataset" / "labels" / split
    eval_root = SCRIPT_DIR / "eval_outputs"

    e0_weights = YOLO_DIR / "runs" / "e0_yolov8s_150ep_seed42" / "weights" / "best.pt"
    e1_weights = YOLO_DIR / "runs" / "e1_yolov8s_150ep_seed42" / "weights" / "best.pt"

    e0_sum = evaluate_single_model(
        "E0", e0_weights, data_yaml, img_dir, lbl_dir, eval_root / f"e0_{split}",
        split=split, frozen_summary=e0_frozen, imgsz=args.imgsz, batch_size=args.batch_size, device=args.device,
    )
    e1_sum = evaluate_single_model(
        "E1", e1_weights, data_yaml, img_dir, lbl_dir, eval_root / f"e1_{split}",
        split=split, frozen_summary=e1_frozen, imgsz=args.imgsz, batch_size=args.batch_size, device=args.device,
    )

    build_comparison_outputs(e0_sum, e1_sum, eval_root, split=split)
    print((eval_root / f"comparison_{split}.md").read_text(encoding="utf-8"))

    if split == "test":
        log_path = eval_root / "TEST_EVAL_LOG.md"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        t0 = e0_sum["box_operating_point"]["tau"]
        t1 = e1_sum["box_operating_point"]["tau"]
        th0 = e0_sum["image_level_derived"]["thresholds"]
        th1_d = e1_sum["image_level_derived"]["thresholds"]
        th1_h = e1_sum["image_level_global_head"]["thresholds"]
        entry = (
            f"- **{ts}** | split=`test` | models=`E0 (e0_yolov8s_150ep_seed42/weights/best.pt)`, "
            f"`E1 (e1_yolov8s_150ep_seed42/weights/best.pt)` | frozen_box_tau: E0=`{t0:.2f}`, E1=`{t1:.2f}` | "
            f"frozen_img_thresholds (A/O/AnyTB): E0_derived=`{th0['Active']:.2f}/{th0['Obsolete']:.2f}/{th0['AnyTB']:.2f}`, "
            f"E1_derived=`{th1_d['Active']:.2f}/{th1_d['Obsolete']:.2f}/{th1_d['AnyTB']:.2f}`, "
            f"E1_head=`{th1_h['Active']:.2f}/{th1_h['Obsolete']:.2f}/{th1_h['AnyTB']:.2f}`\n"
        )
        if not log_path.exists():
            log_path.write_text("# Test Evaluation Audit Log\n\n" + entry, encoding="utf-8")
        else:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(entry)

    return 0


if __name__ == "__main__":
    sys.exit(main())
