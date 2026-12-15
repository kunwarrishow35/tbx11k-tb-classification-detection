"""
D1: Noisy-OR Diagnostic on Frozen E1 (Validation Split Only, NO Training).
==========================================================================

Evaluates whether the raw pre-NMS, pre-threshold anchor-level class scores
from the frozen E1 YOLOv8s checkpoint contain useful image-level evidence when
aggregated with top-K Noisy-OR for K in {1, 3, 5}, and selects K using
validation macro Average Precision (AP) with Obsolete AP as tie-breaker.

Strictly validation-only: refuses to run on any split other than 'val'.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
YOLO_DIR = SCRIPT_DIR.parent
if str(YOLO_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from e1_global_head import E1DetectionValidator, capture_neck_features_pre_hook, recover_image_targets  # noqa: E402
from test import load_ground_truth  # noqa: E402

K_VALUES: Tuple[int, ...] = (1, 3, 5)
EXPECTED_VAL_IMAGES = 690
EXPECTED_ACTIVE_POS = 108
EXPECTED_OBSOLETE_POS = 17
EXPECTED_NUM_ANCHORS = 5376
EPS_CLIP = 1e-7
EXPECTED_GLOBAL_ACTIVE_ROC_AUC = 0.9904
EXPECTED_GLOBAL_OBSOLETE_ROC_AUC = 0.9303
GLOBAL_ROC_AUC_TOL = 1e-3


def verify_model_class_mapping(raw_names: Any) -> Dict[int, str]:
    """Normalize model.names (dict or sequence) and assert Active=0, Obsolete=1."""
    if isinstance(raw_names, dict):
        norm = {int(k): str(v).strip() for k, v in raw_names.items()}
    elif isinstance(raw_names, (list, tuple)):
        norm = {i: str(v).strip() for i, v in enumerate(raw_names)}
    else:
        raise RuntimeError(f"Unsupported model.names type: {type(raw_names)}.")

    if len(norm) != 2:
        raise RuntimeError(f"Expected 2 classes, got {len(norm)}: {norm}.")
    if norm.get(0) != "ActiveTuberculosis" or norm.get(1) != "ObsoletePulmonaryTuberculosis":
        raise RuntimeError(
            f"Class mapping mismatch: expected {{0: 'ActiveTuberculosis', 1: 'ObsoletePulmonaryTuberculosis'}}, got {norm}."
        )
    return norm


def compute_noisy_or_topk(scores_1d: np.ndarray, k_values: Tuple[int, ...] = K_VALUES) -> Dict[int, float]:
    """
    Compute top-K Noisy-OR image score q_k = 1 - prod_{i in TopK(k)} (1 - s_ik)
    in float64 log-space for numerical stability.
    """
    if scores_1d.ndim != 1:
        raise ValueError(f"Expected 1D anchor-level score vector, got shape {scores_1d.shape}.")
    if not np.all(np.isfinite(scores_1d)):
        raise ValueError("Non-finite anchor-level score encountered.")
    s_min, s_max = float(scores_1d.min()), float(scores_1d.max())
    if s_min < 0.0 or s_max > 1.0:
        raise ValueError(f"Anchor-level score out of [0, 1] range: min={s_min}, max={s_max}.")

    sorted_desc = np.sort(scores_1d.astype(np.float64))[::-1]
    out: Dict[int, float] = {}
    for k in k_values:
        if len(sorted_desc) < k:
            raise ValueError(f"Expected at least {k} anchor-level scores, got {len(sorted_desc)}.")
        topk = np.clip(sorted_desc[:k], 0.0, 1.0 - EPS_CLIP)
        q_k = float(1.0 - np.exp(np.sum(np.log1p(-topk))))
        out[k] = float(np.clip(q_k, 0.0, 1.0))
    return out


class D1RawScoreValidator(E1DetectionValidator):
    """
    Reuses E1DetectionValidator preprocessing and Detect pre-hook to capture:
      1) global_head probabilities (p_A, p_O)
      2) raw pre-threshold, pre-NMS anchor-level class scores (B, 2, 5376)
    in a single deterministic FP32 validation pass.
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__(dataloader=dataloader, save_dir=save_dir, args=args, _callbacks=_callbacks)
        self._d1_batch_raw_scores: torch.Tensor | None = None
        self._d1_anchor_records: List[Dict[str, Any]] = []
        self._d1_num_anchors: int | None = None

    def init_metrics(self, model):
        super().init_metrics(model)
        inner = getattr(model, "model", model)
        self._e1_val_model = inner
        self._e1_records = []
        self._d1_anchor_records = []
        self._d1_batch_raw_scores = None

        if not hasattr(inner, "global_head"):
            raise RuntimeError("Loaded checkpoint does not contain 'global_head'.")
        inner.float()
        if not inner.model[-1]._forward_pre_hooks:
            inner.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)

    def postprocess(self, preds):
        if self._d1_batch_raw_scores is not None:
            raise RuntimeError("Raw-score cache was not cleared from the previous batch.")
        raw_tensor = preds[0] if isinstance(preds, (list, tuple)) else preds
        if not isinstance(raw_tensor, torch.Tensor) or raw_tensor.ndim != 3:
            raise RuntimeError(f"Unexpected raw Detect output shape/type: {type(raw_tensor)}.")
        if raw_tensor.shape[1] != 6:
            raise RuntimeError(f"Expected 6 channels (4 box + 2 classes), got shape {tuple(raw_tensor.shape)}.")
        if raw_tensor.shape[2] != EXPECTED_NUM_ANCHORS:
            raise RuntimeError(
                f"Expected {EXPECTED_NUM_ANCHORS} anchors for 512x512, got {raw_tensor.shape[2]}."
            )
        if raw_tensor.dtype != torch.float32:
            raise RuntimeError(f"FP32 inference required for D1, got dtype {raw_tensor.dtype}.")

        self._d1_num_anchors = int(raw_tensor.shape[2])
        self._d1_batch_raw_scores = raw_tensor[:, 4:, :].detach().cpu()
        return super().postprocess(preds)

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        if self._d1_batch_raw_scores is None:
            raise RuntimeError("postprocess() did not capture raw anchor-level scores.")
        try:
            raw_np = self._d1_batch_raw_scores.numpy()
            prev_len = len(self._e1_records)
            super().update_metrics(preds, batch)
            new_records = self._e1_records[prev_len:]

            batch_size = int(batch["img"].shape[0])
            im_files = [Path(p).name for p in batch["im_file"]]
            batch_targets = recover_image_targets(batch, batch_size, batch["img"].device).cpu().numpy().astype(int)

            if len(new_records) != batch_size or raw_np.shape[0] != batch_size:
                raise RuntimeError(
                    f"Batch alignment mismatch: batch={batch_size}, global={len(new_records)}, raw={raw_np.shape[0]}."
                )

            for i, rec in enumerate(new_records):
                if rec["image"] != im_files[i]:
                    raise RuntimeError(f"Batch filename mismatch at index {i}: {rec['image']} vs {im_files[i]}.")
                if rec["target_A"] != int(batch_targets[i, 0]) or rec["target_O"] != int(batch_targets[i, 1]):
                    raise RuntimeError(f"Batch target mismatch on {rec['image']}.")

                q_act = compute_noisy_or_topk(raw_np[i, 0, :], K_VALUES)
                q_obs = compute_noisy_or_topk(raw_np[i, 1, :], K_VALUES)
                for idx_k in range(len(K_VALUES) - 1):
                    k_lo, k_hi = K_VALUES[idx_k], K_VALUES[idx_k + 1]
                    if q_act[k_lo] > q_act[k_hi] + 1e-12 or q_obs[k_lo] > q_obs[k_hi] + 1e-12:
                        raise RuntimeError(f"Noisy-OR monotonicity violated for image {rec['image']}.")
                self._d1_anchor_records.append({
                    "image": rec["image"],
                    "target_A": rec["target_A"],
                    "target_O": rec["target_O"],
                    "p_A": rec["p_A"],
                    "p_O": rec["p_O"],
                    "q_A_k1": q_act[1],
                    "q_A_k3": q_act[3],
                    "q_A_k5": q_act[5],
                    "q_O_k1": q_obs[1],
                    "q_O_k3": q_obs[3],
                    "q_O_k5": q_obs[5],
                })
        finally:
            self._d1_batch_raw_scores = None

    def finalize_metrics(self, *args, **kwargs) -> None:
        self._e1_is_final_val = False
        super().finalize_metrics(*args, **kwargs)


def compute_ranking_metrics(
    y_act: np.ndarray,
    y_obs: np.ndarray,
    score_act: np.ndarray,
    score_obs: np.ndarray,
) -> Dict[str, float]:
    act_roc = float(roc_auc_score(y_act, score_act))
    act_ap = float(average_precision_score(y_act, score_act))
    obs_roc = float(roc_auc_score(y_obs, score_obs))
    obs_ap = float(average_precision_score(y_obs, score_obs))
    macro_ap = float(0.5 * (act_ap + obs_ap))
    return {
        "active_roc_auc": act_roc,
        "active_ap": act_ap,
        "obsolete_roc_auc": obs_roc,
        "obsolete_ap": obs_ap,
        "macro_ap": macro_ap,
    }


def compute_eds(
    p_act: np.ndarray,
    p_obs: np.ndarray,
    q_act: np.ndarray,
    q_obs: np.ndarray,
) -> Dict[str, float]:
    diff_a = np.abs(p_act - q_act)
    diff_o = np.abs(p_obs - q_obs)
    eds_a = float(np.mean(diff_a))
    eds_o = float(np.mean(diff_o))
    eds = float((np.sum(diff_a) + np.sum(diff_o)) / (len(p_act) * 2))
    return {
        "eds": eds,
        "eds_active": eds_a,
        "eds_obsolete": eds_o,
    }


def summarize_array(arr: np.ndarray) -> Dict[str, float]:
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def select_best_k(k_metrics: Dict[int, Dict[str, float]]) -> Tuple[int, str]:
    """
    Select K in {1, 3, 5} by highest validation macro Average Precision;
    use Obsolete Average Precision as tie-breaker (and smaller K if still tied).
    """
    ranked = sorted(
        K_VALUES,
        key=lambda k: (k_metrics[k]["macro_ap"], k_metrics[k]["obsolete_ap"], -k),
        reverse=True,
    )
    best_k = ranked[0]
    runner_up = ranked[1]
    macro_diff = k_metrics[best_k]["macro_ap"] - k_metrics[runner_up]["macro_ap"]
    if abs(macro_diff) > 1e-12:
        reason = (
            f"Selected K={best_k} via highest validation Macro AP "
            f"({k_metrics[best_k]['macro_ap']:.6f} vs runner-up K={runner_up}: {k_metrics[runner_up]['macro_ap']:.6f})."
        )
    else:
        reason = (
            f"Selected K={best_k} via Obsolete AP tie-breaker "
            f"(Macro AP tied at {k_metrics[best_k]['macro_ap']:.6f}; "
            f"Obsolete AP={k_metrics[best_k]['obsolete_ap']:.6f} vs K={runner_up}: {k_metrics[runner_up]['obsolete_ap']:.6f})."
        )
    return best_k, reason


def plot_po_vs_qo(
    p_obs: np.ndarray,
    q_obs: np.ndarray,
    y_obs: np.ndarray,
    best_k: int,
    out_path: Path,
) -> None:
    pos_mask = y_obs == 1
    neg_mask = y_obs == 0

    fig, ax = plt.subplots(figsize=(7.0, 6.0), dpi=160)
    ax.scatter(
        p_obs[neg_mask],
        q_obs[neg_mask],
        s=18,
        alpha=0.45,
        color="#4C72B0",
        edgecolors="none",
        label=f"Obsolete Negative (n={int(neg_mask.sum())})",
    )
    ax.scatter(
        p_obs[pos_mask],
        q_obs[pos_mask],
        s=55,
        alpha=0.90,
        color="#D62728",
        marker="^",
        edgecolors="black",
        linewidths=0.6,
        label=f"Obsolete Positive (n={int(pos_mask.sum())})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="p_O = q_O")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("E1 Global Head Probability p_O")
    ax.set_ylabel(f"Raw Anchor Top-{best_k} Noisy-OR Score q_O (K={best_k})")
    ax.set_title(f"D1 Validation Inspection: p_O vs q_O (K={best_k}, n={len(y_obs)})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_d1_diagnostic(
    weights_path: Path,
    data_yaml: Path,
    val_img_dir: Path,
    val_lbl_dir: Path,
    out_dir: Path,
    imgsz: int = 512,
    batch_size: int = 4,
    device: str = "0",
) -> Dict[str, Any]:
    if not weights_path.is_file():
        raise FileNotFoundError(f"Frozen E1 checkpoint not found: {weights_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    val_img_files = sorted(val_img_dir.glob("*.png"))
    val_img_names = [p.name for p in val_img_files]
    if len(val_img_names) != EXPECTED_VAL_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_VAL_IMAGES} validation images, found {len(val_img_names)}.")

    val_gt = load_ground_truth(val_lbl_dir, val_img_names)
    yolo_model = YOLO(str(weights_path))
    verify_model_class_mapping(yolo_model.names)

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
    validator(model=str(weights_path))

    records = validator._d1_anchor_records
    if len(records) != len(val_img_names):
        raise RuntimeError(f"Record count mismatch: got {len(records)}, expected {len(val_img_names)}.")

    rec_by_name = {r["image"]: r for r in records}
    if set(rec_by_name.keys()) != set(val_img_names):
        raise RuntimeError("Validation image set mismatch between validator records and images/val.")

    # Align strictly to sorted val_img_names and verify targets against YOLO label files
    aligned: List[Dict[str, Any]] = []
    for name in val_img_names:
        rec = rec_by_name[name]
        gt_a = 1 if any(g.class_id == 0 for g in val_gt[name]) else 0
        gt_o = 1 if any(g.class_id == 1 for g in val_gt[name]) else 0
        if rec["target_A"] != gt_a or rec["target_O"] != gt_o:
            raise RuntimeError(
                f"Target mismatch on {name}: validator=({rec['target_A']},{rec['target_O']}) vs labels=({gt_a},{gt_o})."
            )
        aligned.append(rec)

    y_act = np.array([r["target_A"] for r in aligned], dtype=np.int32)
    y_obs = np.array([r["target_O"] for r in aligned], dtype=np.int32)
    if len(aligned) != EXPECTED_VAL_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_VAL_IMAGES} validation images, got {len(aligned)}.")
    if int(y_act.sum()) != EXPECTED_ACTIVE_POS:
        raise RuntimeError(f"Expected {EXPECTED_ACTIVE_POS} Active-positive val images, got {int(y_act.sum())}.")
    if int(y_obs.sum()) != EXPECTED_OBSOLETE_POS:
        raise RuntimeError(f"Expected {EXPECTED_OBSOLETE_POS} Obsolete-positive val images, got {int(y_obs.sum())}.")

    p_act = np.array([r["p_A"] for r in aligned], dtype=np.float64)
    p_obs = np.array([r["p_O"] for r in aligned], dtype=np.float64)

    global_metrics = compute_ranking_metrics(y_act, y_obs, p_act, p_obs)
    if abs(global_metrics["active_roc_auc"] - EXPECTED_GLOBAL_ACTIVE_ROC_AUC) > GLOBAL_ROC_AUC_TOL:
        raise RuntimeError(
            f"Global-head Active ROC-AUC mismatch: got {global_metrics['active_roc_auc']:.6f}, "
            f"expected {EXPECTED_GLOBAL_ACTIVE_ROC_AUC:.4f} +/- {GLOBAL_ROC_AUC_TOL}."
        )
    if abs(global_metrics["obsolete_roc_auc"] - EXPECTED_GLOBAL_OBSOLETE_ROC_AUC) > GLOBAL_ROC_AUC_TOL:
        raise RuntimeError(
            f"Global-head Obsolete ROC-AUC mismatch: got {global_metrics['obsolete_roc_auc']:.6f}, "
            f"expected {EXPECTED_GLOBAL_OBSOLETE_ROC_AUC:.4f} +/- {GLOBAL_ROC_AUC_TOL}."
        )
    k_results: Dict[int, Dict[str, float]] = {}
    for k in K_VALUES:
        q_act = np.array([r[f"q_A_k{k}"] for r in aligned], dtype=np.float64)
        q_obs = np.array([r[f"q_O_k{k}"] for r in aligned], dtype=np.float64)
        rank_m = compute_ranking_metrics(y_act, y_obs, q_act, q_obs)
        eds_m = compute_eds(p_act, p_obs, q_act, q_obs)
        k_results[k] = {**rank_m, **eds_m}

    best_k, selection_reason = select_best_k(k_results)

    q_obs_best = np.array([r[f"q_O_k{best_k}"] for r in aligned], dtype=np.float64)
    pos_mask = y_obs == 1
    neg_mask = y_obs == 0
    po_vs_qo_inspection = {
        "selected_k": best_k,
        "positive_images": {
            "p_O": summarize_array(p_obs[pos_mask]),
            "q_O": summarize_array(q_obs_best[pos_mask]),
            "abs_diff": summarize_array(np.abs(p_obs[pos_mask] - q_obs_best[pos_mask])),
        },
        "negative_images": {
            "p_O": summarize_array(p_obs[neg_mask]),
            "q_O": summarize_array(q_obs_best[neg_mask]),
            "abs_diff": summarize_array(np.abs(p_obs[neg_mask] - q_obs_best[neg_mask])),
        },
        "pearson_r_all": float(np.corrcoef(p_obs, q_obs_best)[0, 1]),
    }

    # 1. Save per-image CSV (690 rows)
    per_img_csv = out_dir / "d1_per_image_val.csv"
    with open(per_img_csv, "w", newline="", encoding="utf-8") as f:
        fields = [
            "image", "target_A", "target_O", "p_A", "p_O",
            "q_A_k1", "q_A_k3", "q_A_k5", "q_O_k1", "q_O_k3", "q_O_k5",
            "abs_diff_A_selected", "abs_diff_O_selected",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in aligned:
            row = dict(r)
            row["abs_diff_A_selected"] = abs(r["p_A"] - r[f"q_A_k{best_k}"])
            row["abs_diff_O_selected"] = abs(r["p_O"] - r[f"q_O_k{best_k}"])
            writer.writerow(row)

    # 2. Save metrics table CSV
    metrics_csv = out_dir / "d1_metrics_table.csv"
    table_headers = [
        "Method", "Active_ROC_AUC", "Active_AP", "Obsolete_ROC_AUC", "Obsolete_AP",
        "Macro_AP", "EDS", "EDS_Active", "EDS_Obsolete",
    ]
    table_rows = []
    for k in K_VALUES:
        m = k_results[k]
        table_rows.append([
            f"Noisy-OR K={k}",
            f"{m['active_roc_auc']:.6f}", f"{m['active_ap']:.6f}",
            f"{m['obsolete_roc_auc']:.6f}", f"{m['obsolete_ap']:.6f}",
            f"{m['macro_ap']:.6f}", f"{m['eds']:.6f}",
            f"{m['eds_active']:.6f}", f"{m['eds_obsolete']:.6f}",
        ])
    table_rows.append([
        "E1 Global Head",
        f"{global_metrics['active_roc_auc']:.6f}", f"{global_metrics['active_ap']:.6f}",
        f"{global_metrics['obsolete_roc_auc']:.6f}", f"{global_metrics['obsolete_ap']:.6f}",
        f"{global_metrics['macro_ap']:.6f}", "N/A", "N/A", "N/A",
    ])
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(table_headers)
        w.writerows(table_rows)

    # 3. Save K selection JSON
    k_selection = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(weights_path),
        "split": "val",
        "score_source": "raw_pre_nms_anchor_scores",
        "anchors_per_class": int(validator._d1_num_anchors or EXPECTED_NUM_ANCHORS),
        "selection_criterion": "highest validation Macro AP (tie-breaker: Obsolete AP)",
        "selected_k": int(best_k),
        "selection_reason": selection_reason,
        "candidates": {str(k): k_results[k] for k in K_VALUES},
    }
    (out_dir / "d1_k_selection.json").write_text(json.dumps(k_selection, indent=2), encoding="utf-8")

    # 4. Save full D1 summary JSON
    summary = {
        "timestamp": k_selection["timestamp"],
        "checkpoint": str(weights_path),
        "split": "val",
        "num_images": len(aligned),
        "num_active_positive": int(y_act.sum()),
        "num_obsolete_positive": int(y_obs.sum()),
        "precision_mode": "fp32",
        "score_source": "raw_pre_nms_anchor_scores",
        "anchors_per_class": int(validator._d1_num_anchors or EXPECTED_NUM_ANCHORS),
        "selected_k": int(best_k),
        "selection_reason": selection_reason,
        "global_head_metrics": global_metrics,
        "noisy_or_by_k": {str(k): k_results[k] for k in K_VALUES},
        "po_vs_qo_inspection": po_vs_qo_inspection,
    }
    (out_dir / "d1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Save scatter plot p_O vs q_O
    plot_po_vs_qo(p_obs, q_obs_best, y_obs, best_k, out_dir / "d1_po_vs_qo_scatter.png")

    # 6. Save markdown report
    md_lines = [
        "# D1 Diagnostic Report — Top-K Noisy-OR on Frozen E1 (Validation Only)",
        "",
        f"- **Checkpoint:** `{weights_path}`",
        f"- **Split:** `val` ({len(aligned)} images: {int(y_act.sum())} Active+, {int(y_obs.sum())} Obsolete+)",
        f"- **Score source:** Raw pre-threshold, pre-NMS anchor-level scores (`{EXPECTED_NUM_ANCHORS}` anchors/class, FP32)",
        f"- **Selected K:** `K = {best_k}` — {selection_reason}",
        "",
        "| Method | Active ROC-AUC | Active AP | Obsolete ROC-AUC | Obsolete AP | Macro AP | EDS | EDS (Active) | EDS (Obsolete) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in table_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    pos_p = po_vs_qo_inspection["positive_images"]["p_O"]
    pos_q = po_vs_qo_inspection["positive_images"]["q_O"]
    neg_p = po_vs_qo_inspection["negative_images"]["p_O"]
    neg_q = po_vs_qo_inspection["negative_images"]["q_O"]
    md_lines.extend([
        "",
        f"## p_O vs q_O Inspection (K = {best_k})",
        "",
        f"- **Obsolete-Positive (n={pos_p['n']}):** `p_O` mean={pos_p['mean']:.4f} (median={pos_p['median']:.4f}, range=[{pos_p['min']:.4f}, {pos_p['max']:.4f}]); "
        f"`q_O` mean={pos_q['mean']:.4f} (median={pos_q['median']:.4f}, range=[{pos_q['min']:.4f}, {pos_q['max']:.4f}]).",
        f"- **Obsolete-Negative (n={neg_p['n']}):** `p_O` mean={neg_p['mean']:.4f} (median={neg_p['median']:.4f}, range=[{neg_p['min']:.4f}, {neg_p['max']:.4f}]); "
        f"`q_O` mean={neg_q['mean']:.4f} (median={neg_q['median']:.4f}, range=[{neg_q['min']:.4f}, {neg_q['max']:.4f}]).",
        f"- **Pearson r(p_O, q_O):** `{po_vs_qo_inspection['pearson_r_all']:.4f}`",
    ])
    (out_dir / "d1_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="D1: Noisy-OR diagnostic on frozen E1 (validation split only).")
    parser.add_argument("--split", type=str, default="val", help="Must be 'val'. Test split is strictly forbidden.")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if args.split.strip().lower() != "val":
        raise ValueError(
            f"REFUSED: diag_d1_noisyor.py is validation-only (got --split '{args.split}'). Test split is forbidden."
        )

    data_yaml = YOLO_DIR / "dataset" / "dataset.yaml"
    val_img_dir = YOLO_DIR / "dataset" / "images" / "val"
    val_lbl_dir = YOLO_DIR / "dataset" / "labels" / "val"
    weights_path = YOLO_DIR / "runs" / "e1_yolov8s_150ep_seed42" / "weights" / "best.pt"
    out_dir = SCRIPT_DIR / "d1_outputs"

    summary = run_d1_diagnostic(
        weights_path=weights_path,
        data_yaml=data_yaml,
        val_img_dir=val_img_dir,
        val_lbl_dir=val_lbl_dir,
        out_dir=out_dir,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        device=args.device,
    )
    print((out_dir / "d1_report.md").read_text(encoding="utf-8"))
    print(f"Saved D1 outputs to: {out_dir}")
    print(f"Selected K = {summary['selected_k']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
