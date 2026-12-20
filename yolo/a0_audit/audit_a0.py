"""
A0: Active vs. Obsolete TB Lesion Audit (Training-Free, Inference-Free).
========================================================================

Conducts a reproducible geometric and split-level audit of ActiveTuberculosis (0)
and ObsoletePulmonaryTuberculosis (1) bounding-box annotations across the frozen
TBX11K train, val, and test splits under yolo/dataset/.

No models or checkpoints are loaded, no inference is performed, and no dataset
annotations or splits are modified.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

A0_DIR = Path(__file__).resolve().parent
YOLO_DIR = A0_DIR.parent
REPO_ROOT = YOLO_DIR.parent

DATASET_YAML = YOLO_DIR / "dataset" / "dataset.yaml"
SPLITS_DIR = REPO_ROOT / "data_prep" / "splits"
OUTPUTS_DIR = A0_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
OVERLAYS_DIR = OUTPUTS_DIR / "overlays"
REPORTS_DIR = A0_DIR / "reports"

SPLITS = ("train", "val", "test")
PHENOTYPE_MAP = {0: "ActiveTuberculosis", 1: "ObsoletePulmonaryTuberculosis"}
SHORT_LABEL = {0: "Active", 1: "Obsolete"}
GEOM_FEATURES = [
    "normalized_area",
    "w_norm",
    "h_norm",
    "aspect_ratio",
    "x_center_norm",
    "y_center_norm",
]


def load_dataset_config() -> Dict[str, Any]:
    cfg = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    norm_names = {int(k): str(v).strip() for k, v in names.items()}
    if norm_names != PHENOTYPE_MAP:
        raise RuntimeError(f"Unexpected class mapping in {DATASET_YAML}: {norm_names}")
    return cfg


def parse_split_annotations(split: str, dataset_root: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    split_csv_path = SPLITS_DIR / f"{split}.csv"

    img_files = sorted(img_dir.glob("*.png"))
    split_csv_df = pd.read_csv(split_csv_path)
    csv_by_name = {Path(str(r["image_path"])).name: r for _, r in split_csv_df.iterrows()}

    box_rows: List[Dict[str, Any]] = []
    act_pos_imgs = 0
    obs_pos_imgs = 0
    both_pos_imgs = 0
    healthy_imgs = 0
    act_valid_boxes = 0
    obs_valid_boxes = 0
    invalid_box_count = 0
    label_mismatches: List[Dict[str, Any]] = []
    missing_label_files: List[str] = []

    for img_path in img_files:
        img_name = img_path.name
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            missing_label_files.append(img_name)
            continue

        content = lbl_path.read_text(encoding="utf-8").strip()
        img_has_act = False
        img_has_obs = False

        if content:
            for line_idx, raw_line in enumerate(content.splitlines(), start=1):
                parts = raw_line.strip().split()
                if len(parts) != 5:
                    invalid_box_count += 1
                    box_rows.append({
                        "split": split,
                        "image": img_name,
                        "line_no": line_idx,
                        "class_id": -1,
                        "phenotype": "MALFORMED",
                        "image_width": img_w,
                        "image_height": img_h,
                        "x_center_norm": np.nan,
                        "y_center_norm": np.nan,
                        "w_norm": np.nan,
                        "h_norm": np.nan,
                        "box_width_px": np.nan,
                        "box_height_px": np.nan,
                        "normalized_area": np.nan,
                        "aspect_ratio": np.nan,
                        "size_category": "invalid",
                        "is_valid": False,
                        "status": f"malformed_token_count_{len(parts)}",
                    })
                    continue

                try:
                    cls_id = int(float(parts[0]))
                    xc, yc, wn, hn = map(float, parts[1:5])
                except ValueError:
                    invalid_box_count += 1
                    box_rows.append({
                        "split": split,
                        "image": img_name,
                        "line_no": line_idx,
                        "class_id": -1,
                        "phenotype": "MALFORMED",
                        "image_width": img_w,
                        "image_height": img_h,
                        "x_center_norm": np.nan,
                        "y_center_norm": np.nan,
                        "w_norm": np.nan,
                        "h_norm": np.nan,
                        "box_width_px": np.nan,
                        "box_height_px": np.nan,
                        "normalized_area": np.nan,
                        "aspect_ratio": np.nan,
                        "size_category": "invalid",
                        "is_valid": False,
                        "status": "non_numeric_values",
                    })
                    continue

                bw_px = wn * img_w
                bh_px = hn * img_h
                area_norm = (bw_px * bh_px) / float(img_w * img_h)

                reasons: List[str] = []
                if cls_id not in PHENOTYPE_MAP:
                    reasons.append(f"invalid_class_{cls_id}")
                if not np.isfinite([xc, yc, wn, hn]).all():
                    reasons.append("non_finite")
                if wn <= 0.0 or hn <= 0.0 or area_norm <= 0.0:
                    reasons.append("zero_or_negative_area")
                x1n, y1n = xc - wn / 2.0, yc - hn / 2.0
                x2n, y2n = xc + wn / 2.0, yc + hn / 2.0
                tol = 1e-6
                if x1n < -tol or y1n < -tol or x2n > 1.0 + tol or y2n > 1.0 + tol:
                    reasons.append("out_of_image_bounds")

                is_valid = len(reasons) == 0
                status = "valid" if is_valid else ";".join(reasons)
                ar = (bw_px / bh_px) if bh_px > 0.0 else np.nan

                if is_valid:
                    if cls_id == 0:
                        img_has_act = True
                        act_valid_boxes += 1
                    elif cls_id == 1:
                        img_has_obs = True
                        obs_valid_boxes += 1
                else:
                    invalid_box_count += 1

                box_rows.append({
                    "split": split,
                    "image": img_name,
                    "line_no": line_idx,
                    "class_id": cls_id,
                    "phenotype": PHENOTYPE_MAP.get(cls_id, f"UNKNOWN_{cls_id}"),
                    "image_width": img_w,
                    "image_height": img_h,
                    "x_center_norm": xc,
                    "y_center_norm": yc,
                    "w_norm": wn,
                    "h_norm": hn,
                    "box_width_px": bw_px,
                    "box_height_px": bh_px,
                    "normalized_area": area_norm,
                    "aspect_ratio": ar,
                    "size_category": "pending" if is_valid else "invalid",
                    "is_valid": is_valid,
                    "status": status,
                })

        if img_has_act:
            act_pos_imgs += 1
        if img_has_obs:
            obs_pos_imgs += 1
        if img_has_act and img_has_obs:
            both_pos_imgs += 1
        if not img_has_act and not img_has_obs:
            healthy_imgs += 1

        # Cross-check against data_prep/splits/{split}.csv image-level labels
        if img_name in csv_by_name:
            csv_row = csv_by_name[img_name]
            csv_a = int(csv_row["ActiveTuberculosis"])
            csv_o = int(csv_row["ObsoletePulmonaryTuberculosis"])
            if int(img_has_act) != csv_a or int(img_has_obs) != csv_o:
                label_mismatches.append({
                    "split": split,
                    "image": img_name,
                    "box_active": int(img_has_act),
                    "csv_active": csv_a,
                    "box_obsolete": int(img_has_obs),
                    "csv_obsolete": csv_o,
                })
        else:
            label_mismatches.append({"split": split, "image": img_name, "error": "missing_in_split_csv"})

    n_imgs = len(img_files)
    summary = {
        "split": split,
        "num_images": n_imgs,
        "healthy_empty_images": healthy_imgs,
        "active_positive_images": act_pos_imgs,
        "obsolete_positive_images": obs_pos_imgs,
        "both_classes_images": both_pos_imgs,
        "active_boxes": act_valid_boxes,
        "obsolete_boxes": obs_valid_boxes,
        "total_valid_boxes": act_valid_boxes + obs_valid_boxes,
        "invalid_or_malformed_boxes": invalid_box_count,
        "active_boxes_per_image_all": act_valid_boxes / n_imgs if n_imgs else 0.0,
        "obsolete_boxes_per_image_all": obs_valid_boxes / n_imgs if n_imgs else 0.0,
        "active_boxes_per_active_image": act_valid_boxes / act_pos_imgs if act_pos_imgs else 0.0,
        "obsolete_boxes_per_obsolete_image": obs_valid_boxes / obs_pos_imgs if obs_pos_imgs else 0.0,
        "missing_label_files": len(missing_label_files),
        "split_csv_label_mismatches": len(label_mismatches),
        "mismatch_details": label_mismatches,
    }
    return pd.DataFrame(box_rows), summary


def assign_size_category(area: float, b_small_med: float, b_med_large: float) -> str:
    if not np.isfinite(area):
        return "invalid"
    if area <= b_small_med:
        return "small"
    if area <= b_med_large:
        return "medium"
    return "large"


def compute_geometric_summaries(df_all: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    valid = df_all[df_all["is_valid"]].copy()
    for split_lbl in ["train", "val", "test", "all"]:
        sub_s = valid if split_lbl == "all" else valid[valid["split"] == split_lbl]
        for cls_id, phen in PHENOTYPE_MAP.items():
            sub_c = sub_s[sub_s["class_id"] == cls_id]
            for feat in GEOM_FEATURES:
                vals = sub_c[feat].to_numpy(dtype=np.float64)
                rows.append({
                    "split": split_lbl,
                    "class_id": cls_id,
                    "phenotype": phen,
                    "feature": feat,
                    "n_valid": int(len(vals)),
                    "mean": float(np.mean(vals)) if len(vals) else np.nan,
                    "median": float(np.median(vals)) if len(vals) else np.nan,
                    "q1": float(np.percentile(vals, 25)) if len(vals) else np.nan,
                    "q3": float(np.percentile(vals, 75)) if len(vals) else np.nan,
                    "min": float(np.min(vals)) if len(vals) else np.nan,
                    "max": float(np.max(vals)) if len(vals) else np.nan,
                })
    return pd.DataFrame(rows)


def compute_size_distribution(df_all: pd.DataFrame) -> pd.DataFrame:
    valid = df_all[df_all["is_valid"]].copy()
    rows: List[Dict[str, Any]] = []
    for split_lbl in ["train", "val", "test", "all"]:
        sub = valid if split_lbl == "all" else valid[valid["split"] == split_lbl]
        act = sub[sub["class_id"] == 0]
        obs = sub[sub["class_id"] == 1]
        n_act = len(act)
        n_obs = len(obs)
        for cat in ["small", "medium", "large"]:
            c_act = int((act["size_category"] == cat).sum())
            c_obs = int((obs["size_category"] == cat).sum())
            s_act = c_act / n_act if n_act else 0.0
            s_obs = c_obs / n_obs if n_obs else 0.0
            rows.append({
                "split": split_lbl,
                "size_category": cat,
                "active_count": c_act,
                "active_total": n_act,
                "active_share": s_act,
                "obsolete_count": c_obs,
                "obsolete_total": n_obs,
                "obsolete_share": s_obs,
                "share_diff_obsolete_minus_active": s_obs - s_act,
            })
    return pd.DataFrame(rows)


def generate_figures(df_all: pd.DataFrame, b1: float, b2: float) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    valid = df_all[df_all["is_valid"]].copy()

    # 1. Normalized area distributions (Train & Val) with pooled-train tercile lines
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    for ax, sp in zip(axes, ["train", "val"]):
        sub = valid[valid["split"] == sp]
        act_a = sub[sub["class_id"] == 0]["normalized_area"].to_numpy()
        obs_a = sub[sub["class_id"] == 1]["normalized_area"].to_numpy()
        bins = np.linspace(0.0, max(act_a.max(), obs_a.max()) * 1.05, 25)
        ax.hist(act_a, bins=bins, density=True, alpha=0.50, color="#D62728", label=f"Active (n={len(act_a)}, med={np.median(act_a):.4f})")
        ax.hist(obs_a, bins=bins, density=True, alpha=0.55, color="#1F77B4", label=f"Obsolete (n={len(obs_a)}, med={np.median(obs_a):.4f})")
        ax.axvline(b1, color="black", linestyle="--", linewidth=1.2, label=f"33.3% ({b1:.4f})")
        ax.axvline(b2, color="dimgray", linestyle="-.", linewidth=1.2, label=f"66.7% ({b2:.4f})")
        ax.set_title(f"{sp.capitalize()} Split — Normalized Lesion Area")
        ax.set_xlabel("Normalized Area r = (w*h) / (W*H)")
        ax.set_ylabel("Density")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle("Active vs. Obsolete TB Normalized Area Distributions (Train Tercile Boundaries)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_normalized_area_distributions.png")
    plt.close(fig)

    # 2. Multi-feature comparison boxplots on Train + Val
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), dpi=160)
    feat_titles = [
        ("normalized_area", "Normalized Area (r)"),
        ("w_norm", "Normalized Width"),
        ("h_norm", "Normalized Height"),
        ("aspect_ratio", "Aspect Ratio (w / h)"),
        ("x_center_norm", "Normalized Center X"),
        ("y_center_norm", "Normalized Center Y"),
    ]
    for ax, (feat, title) in zip(axes.ravel(), feat_titles):
        data = [
            valid[(valid["split"] == "train") & (valid["class_id"] == 0)][feat].to_numpy(),
            valid[(valid["split"] == "train") & (valid["class_id"] == 1)][feat].to_numpy(),
            valid[(valid["split"] == "val") & (valid["class_id"] == 0)][feat].to_numpy(),
            valid[(valid["split"] == "val") & (valid["class_id"] == 1)][feat].to_numpy(),
        ]
        bp = ax.boxplot(
            data,
            tick_labels=["Train\nActive", "Train\nObsolete", "Val\nActive", "Val\nObsolete"],
            patch_artist=True,
            showfliers=True,
        )
        colors = ["#F4A582", "#92C5DE", "#D6604D", "#4393C3"]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
    fig.suptitle("Active vs. Obsolete Geometric Feature Distributions (Train & Val)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_geometric_distributions.png")
    plt.close(fig)

    # 3. Size category share comparison across Train, Val, Test
    dist_df = compute_size_distribution(df_all)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=160, sharey=True)
    cats = ["small", "medium", "large"]
    x = np.arange(len(cats))
    width = 0.35
    for ax, sp in zip(axes, ["train", "val", "test"]):
        sub = dist_df[dist_df["split"] == sp].set_index("size_category").loc[cats]
        act_s = sub["active_share"].to_numpy() * 100.0
        obs_s = sub["obsolete_share"].to_numpy() * 100.0
        b_a = ax.bar(x - width / 2, act_s, width, color="#D62728", alpha=0.82, label="Active")
        b_o = ax.bar(x + width / 2, obs_s, width, color="#1F77B4", alpha=0.82, label="Obsolete")
        for bars in (b_a, b_o):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Small", "Medium", "Large"])
        ax.set_ylim(0, 85)
        ax.set_title(f"{sp.capitalize()} (Act={int(sub['active_total'].iloc[0])}, Obs={int(sub['obsolete_total'].iloc[0])})")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        if sp == "train":
            ax.set_ylabel("Share of Boxes (%)")
            ax.legend()
    fig.suptitle("Lesion Size Category Proportions Using Pooled Train Terciles")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_size_category_proportions.png")
    plt.close(fig)


def generate_overlays(df_all: pd.DataFrame, dataset_root: Path) -> pd.DataFrame:
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    train_valid = df_all[(df_all["split"] == "train") & (df_all["is_valid"])].copy()

    groups = [
        ("small_active", 0, "small"),
        ("large_active", 0, "large"),
        ("small_obsolete", 1, "small"),
        ("large_obsolete", 1, "large"),
    ]
    sel_rows: List[Dict[str, Any]] = []
    font = ImageFont.load_default()

    for group_name, cls_id, cat in groups:
        sub = train_valid[(train_valid["class_id"] == cls_id) & (train_valid["size_category"] == cat)].copy()
        med_area = float(np.median(sub["normalized_area"].to_numpy()))
        sub["dist_to_median"] = np.abs(sub["normalized_area"] - med_area)
        sub = sub.sort_values(["dist_to_median", "image", "line_no"], ascending=[True, True, True])
        chosen = sub.head(3)

        for rank, (_, row) in enumerate(chosen.iterrows(), start=1):
            img_name = str(row["image"])
            img_path = dataset_root / "images" / "train" / img_name
            with Image.open(img_path) as im:
                canvas = im.convert("RGB")
            draw = ImageDraw.Draw(canvas)

            # Draw all valid GT boxes on this image; highlight selected box with thicker border
            img_boxes = train_valid[train_valid["image"] == img_name]
            for _, b in img_boxes.iterrows():
                xc, yc, wn, hn = b["x_center_norm"], b["y_center_norm"], b["w_norm"], b["h_norm"]
                iw, ih = b["image_width"], b["image_height"]
                x1 = (xc - wn / 2.0) * iw
                y1 = (yc - hn / 2.0) * ih
                x2 = (xc + wn / 2.0) * iw
                y2 = (yc + hn / 2.0) * ih
                is_target = (int(b["line_no"]) == int(row["line_no"]))
                color = (255, 65, 54) if int(b["class_id"]) == 0 else (0, 200, 255)
                width = 4 if is_target else 2
                draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
                lbl = f"{SHORT_LABEL[int(b['class_id'])]} r={b['normalized_area']:.4f}"
                if is_target:
                    lbl = "* " + lbl
                ty = max(2, y1 - 14)
                draw.text((max(2, x1), ty), lbl, fill=color, font=font)

            out_name = f"{group_name}_rank{rank}_{Path(img_name).stem}.png"
            canvas.save(OVERLAYS_DIR / out_name)
            sel_rows.append({
                "group": group_name,
                "rank": rank,
                "group_median_area": med_area,
                "image": img_name,
                "line_no": int(row["line_no"]),
                "phenotype": str(row["phenotype"]),
                "size_category": str(row["size_category"]),
                "normalized_area": float(row["normalized_area"]),
                "dist_to_median": float(row["dist_to_median"]),
                "aspect_ratio": float(row["aspect_ratio"]),
                "overlay_file": out_name,
            })

    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(OVERLAYS_DIR / "overlay_selection.csv", index=False)
    return sel_df


def main() -> int:
    cfg = load_dataset_config()
    dataset_root = Path(cfg["path"])
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_dfs: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    for sp in SPLITS:
        sp_dir = OUTPUTS_DIR / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        df_sp, sum_sp = parse_split_annotations(sp, dataset_root)
        all_dfs.append(df_sp)
        summaries.append(sum_sp)

    df_all = pd.concat(all_dfs, ignore_index=True)

    # Compute pooled TRAIN tercile boundaries (33.3rd and 66.7th percentiles of valid normalized_area)
    train_valid_areas = df_all[(df_all["split"] == "train") & (df_all["is_valid"])]["normalized_area"].to_numpy(dtype=np.float64)
    b1 = float(np.percentile(train_valid_areas, 33.3))
    b2 = float(np.percentile(train_valid_areas, 66.7))

    df_all["size_category"] = [
        assign_size_category(a, b1, b2) if v else "invalid"
        for a, v in zip(df_all["normalized_area"], df_all["is_valid"])
    ]

    # Save per-split detailed CSVs and split-level summary CSVs
    for sp, sum_sp in zip(SPLITS, summaries):
        sp_dir = OUTPUTS_DIR / sp
        df_all[df_all["split"] == sp].to_csv(sp_dir / f"{sp}_boxes_detailed.csv", index=False)
        sum_clean = {k: v for k, v in sum_sp.items() if k != "mismatch_details"}
        pd.DataFrame([sum_clean]).to_csv(sp_dir / f"{sp}_split_summary.csv", index=False)

    pd.DataFrame([{k: v for k, v in s.items() if k != "mismatch_details"} for s in summaries]).to_csv(
        OUTPUTS_DIR / "all_splits_summary.csv", index=False
    )

    tercile_info = {
        "source_split": "train",
        "pooled_classes": ["ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"],
        "n_train_valid_boxes": int(len(train_valid_areas)),
        "p33_3_small_medium_boundary": b1,
        "p66_7_medium_large_boundary": b2,
        "rule": "small: r <= p33.3; medium: p33.3 < r <= p66.7; large: r > p66.7",
    }
    (OUTPUTS_DIR / "tercile_boundaries.json").write_text(json.dumps(tercile_info, indent=2), encoding="utf-8")

    geom_df = compute_geometric_summaries(df_all)
    geom_df.to_csv(OUTPUTS_DIR / "geometric_statistical_summaries.csv", index=False)

    size_df = compute_size_distribution(df_all)
    size_df.to_csv(OUTPUTS_DIR / "lesion_size_distribution.csv", index=False)

    generate_figures(df_all, b1, b2)
    overlay_df = generate_overlays(df_all, dataset_root)

    print("=== SPLIT SUMMARIES ===")
    for s in summaries:
        print(
            f"{s['split']}: imgs={s['num_images']}, act+={s['active_positive_images']}, "
            f"obs+={s['obsolete_positive_images']}, both={s['both_classes_images']}, "
            f"act_boxes={s['active_boxes']}, obs_boxes={s['obsolete_boxes']}, "
            f"total_valid={s['total_valid_boxes']}, invalid={s['invalid_or_malformed_boxes']}, "
            f"csv_mismatches={s['split_csv_label_mismatches']}"
        )
    print(f"Terciles (pooled train, n={len(train_valid_areas)}): 33.3%={b1:.6f}, 66.7%={b2:.6f}")
    print(f"Overlays generated: {len(overlay_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
