# E2 Final Validation Consolidation Report (Validation Split Only)

- **Scope:** Canonical TBX11K **validation split only** (`690` images: `108` Active+, `17` Obsolete+, `195` boxes: `172` Active, `23` Obsolete). **Test split untouched.**
- **Baseline:** Frozen E1 (`lambda_E = 0`, `yolo/runs/e1_yolov8s_150ep_seed42/weights/best.pt`, Epoch `148`) from [e1_val/val_summary.json](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/e1/eval_outputs/e1_val/val_summary.json) and [d1_summary.json](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/e1/d1_outputs/d1_summary.json).
- **E2 Checkpoints Evaluated (`weights/best.pt`):**
  - **E2-A (`lambda_E = 0.01`):** `yolo/runs/e2_yolov8s_150ep_seed42_le0p01/weights/best.pt` (Best Epoch `147`)
  - **E2-B (`lambda_E = 0.05`):** `yolo/runs/e2_yolov8s_150ep_seed42_le0p05/weights/best.pt` (Best Epoch `131`)
  - **E2-C (`lambda_E = 0.10`):** `yolo/runs/e2_yolov8s_150ep_seed42_le0p10/weights/best.pt` (Best Epoch `145`)
- **Machine-Readable Outputs:** [e2_val_summary.json](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/e2/val_comparison/e2_val_summary.json), [e2_val_comparison_table.csv](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/e2/val_comparison/e2_val_comparison_table.csv), [e2_val_epoch150_vs_bestpt.csv](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/e2/val_comparison/e2_val_epoch150_vs_bestpt.csv), and per-image CSVs (`e2_a_per_image_val.csv`, `e2_b_per_image_val.csv`, `e2_c_per_image_val.csv`).

---

## A. Prediction-File Audit (`val_global_head_predictions.csv` vs. `best.pt`)

In `E1DetectionValidator`, `val_global_head_predictions.csv` is written only when `trainer.epoch == trainer.epochs - 1` (**epoch 150, final epoch**), NOT at the best validation fitness epoch (`148`, `147`, `131`, `145`). Therefore, the saved CSVs are **not** interchangeable with `best.pt`:

| Model | Best Epoch | `best.pt` Macro AP | Epoch-150 CSV Macro AP | `best.pt` Obsolete AP | Epoch-150 CSV Obsolete AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E1** | 148 | 0.6080 | 0.5917 | 0.3049 | 0.2763 |
| **E2-A (0.01)** | 147 | 0.5575 | 0.5532 | 0.1866 | 0.1900 |
| **E2-B (0.05)** | 131 | 0.6044 | 0.5888 | 0.3101 | 0.2858 |
| **E2-C (0.10)** | 145 | 0.5560 | 0.5632 | 0.1955 | 0.2173 |

All metrics below were computed directly from each model's exact **`weights/best.pt`** checkpoint on the identical `690` validation images.

---

## B. Global Classification Head Metrics (`best.pt`, Validation)

*(PR-AUC is `average_precision_score` / Average Precision, distinct from ROC-AUC.)*

| Model | `lambda_E` | Active PR-AUC (AP) | Obsolete PR-AUC (AP) | Macro PR-AUC (AP) | Active ROC-AUC | Obsolete ROC-AUC | Active F1@0.5 | Obsolete F1@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | 0.00 | 0.9111 | 0.3049 | **0.6080** | 0.9904 | **0.9303** | 0.9156 | 0.1905 |
| **E2-A** | 0.01 | **0.9284** | 0.1866 | 0.5575 | 0.9906 | 0.9212 | 0.9298 | 0.2364 |
| **E2-B** | 0.05 | 0.8987 | **0.3101** | 0.6044 | 0.9894 | 0.9295 | 0.9196 | **0.2553** |
| **E2-C** | 0.10 | 0.9164 | 0.1955 | 0.5560 | **0.9911** | 0.9119 | **0.9333** | 0.2124 |

---

## C. Evidence Discrepancy Score (`EDS` at `K = 5`, Raw Pre-NMS FP32)

$$\text{EDS} = \frac{1}{N \times 2} \sum_{n=1}^{690} \sum_{k \in \{A, O\}} |p_{nk} - q_{nk}^{(5)}|$$

| Model | `lambda_E` | EDS (Overall) | EDS (Active) | EDS (Obsolete) |
| :--- | :---: | :---: | :---: | :---: |
| **E1** | 0.00 | 0.0374 | 0.0266 | 0.0482 |
| **E2-A** | 0.01 | 0.0481 | 0.0292 | 0.0671 |
| **E2-B** | 0.05 | **0.0323** | **0.0247** | **0.0398** |
| **E2-C** | 0.10 | 0.0497 | 0.0318 | 0.0676 |

---

## D. Detection Performance Comparison (`best.pt`, Validation)

| Model | `lambda_E` | mAP@50 | mAP@50–95 | Active AP@50 | Active AP@50–95 | Obsolete AP@50 | Obsolete AP@50–95 | Ultralytics Op P / R | Box Macro F1 @ `tau` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | 0.00 | 0.3948 | **0.1973** | 0.6667 | 0.3390 | **0.1230** | **0.0556** | 0.2907 / 0.4736 | 0.3385 (`tau=0.29`) |
| **E2-A** | 0.01 | **0.4007** | 0.1967 | **0.7004** | **0.3458** | 0.1011 | 0.0476 | 0.8835 / 0.3343 | **0.3571** (`tau=0.23`) |
| **E2-B** | 0.05 | 0.3766 | 0.1841 | 0.6564 | 0.3187 | 0.0969 | 0.0495 | 0.8045 / 0.3488 | 0.3252 (`tau=0.22`) |
| **E2-C** | 0.10 | 0.3781 | 0.1829 | 0.6497 | 0.3252 | 0.1065 | 0.0405 | 0.8404 / 0.3430 | 0.3446 (`tau=0.20`) |

*Note:* Discrete box-level Obsolete TP at the validation macro-F1 operating threshold `tau` remains `0` (`0/23`) across E1, E2-A, E2-B, and E2-C.

---

## E. Synthesis & Recommendation

1. **Does lower EDS correspond to better detection?** **No.** E2-B (`0.05`) achieved the lowest EDS (`0.0323` vs E1 `0.0374`) and preserved Global Macro AP (`0.6044`), yet its detection `mAP@50-95` dropped by `-0.0132` (`0.1841` vs `0.1973`) and `Obsolete AP@50` dropped (`0.0969` vs `0.1230`). Meanwhile, E2-A (`0.01`) preserved `mAP@50-95` (`0.1967`, `-0.0006`) and improved `mAP@50` (`0.4007`) and `Active AP@50` (`0.7004`) despite a higher EDS (`0.0481`).
2. **Does stronger `lambda_E` help or hurt?** Stronger `lambda_E` (`0.05`, `0.10`) **hurts detection** monotonically on `mAP@50-95` (`0.1973 -> 0.1967 -> 0.1841 -> 0.1829`) and `Obsolete AP@50-95` (`0.0556 -> 0.0476 -> 0.0495 -> 0.0405`), and none of the E2 runs improved `Obsolete AP@50` over E1 (`0.1230`).
3. **Limitations:** Only `17` Obsolete-positive validation images (`23` Obsolete boxes) and a single seed (`42`) are evaluated; as shown in the post-D1 bootstrap analysis, Obsolete AP has a 95% CI width of ~`0.38`, so single-seed swings between `0.187` and `0.310` on Global Obsolete AP are within small-sample variance.
4. **Recommendation (`TBX11K_Next_Steps_ToDo_Checklist.docx` Section C):**
   - Following Priority 1 (`mAP@50-95` must not materially deteriorate relative to E1) and the explicit rule *"If EDS decreases but detection AP and rare-class PR-AUC worsen, reduce `lambda_E` rather than proceeding to PDAR"*:
   - **Select and freeze `lambda_E = 0.01` (E2-A)** as the only E2 setting that preserves `mAP@50-95` (`0.1967` vs `0.1973`) and improves `Active AP@50` (`0.7004` vs `0.6667`) and `mAP@50` (`0.4007` vs `0.3948`).
   - **Caution before proceeding to PDAR:** Because even E2-A did not improve `Obsolete AP@50` (`0.1011` vs `0.1230`) or Global Obsolete AP (`0.1866` vs `0.3049`) on seed `42`, confirm multi-seed stability or review whether `lambda_E = 0.01` should be frozen as-is before starting C2/PDAR. **Do not access the test split.**
