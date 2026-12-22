# Unified Validation Evaluation Report: E1 vs C1 vs C2

**Evaluation Date (UTC):** `2026-12-21T05:13:14Z`  
**Split:** TBX11K Canonical **Validation Split Only** (690 images, 195 boxes; **test split untouched**)  
**Evaluator:** [evaluate_models.py](evaluate_models.py) (single deterministic FP32 pass per checkpoint)  
**Machine-Readable Outputs:** [detection_metrics.csv](results/detection_metrics.csv) · [global_classification_metrics.csv](results/global_classification_metrics.csv) · [per_class_comparison.csv](results/per_class_comparison.csv) · [unified_metrics.csv](results/unified_metrics.csv) · [checkpoint_manifest.json](results/checkpoint_manifest.json) · [evaluation_log.txt](logs/evaluation_log.txt)

---

## 1. Title and Evaluation Objective

This report presents a fair, unified, **validation-only** evaluation of three completed 150-epoch YOLOv8s (seed `42`, trained from scratch) experiments on the TBX11K chest X-ray dataset: **E1**, **C1**, and **C2**.

The evaluation objective is to compare both standard class-imbalance control methods (**C1** and **C2**) against the primary joint baseline (**E1**) under one identical evaluator, determine which standard imbalance control performs strongest (especially for rare **Obsolete Pulmonary Tuberculosis** localization), and verify whether either control achieves a net benefit without unacceptable Active TB or overall detection degradation.

**Evaluation-only guarantee:** No model was trained, fine-tuned, resumed, or modified, and the held-out test split was never accessed.

---

## 2. Research Context

All three models share the exact same YOLOv8s architecture (`11,138,168` total parameters), scratch initialization (`yolov8s.yaml`, `pretrained=False`), E1 global image-level classification head (`nn.Linear(896, 2)`, `1,794` parameters on concatenated `GAP(P3, P4, P5)`), optimizer, schedule, augmentation, dataset split, and checkpoint-selection rule. They differ **solely** in the detector classification loss:

- **E1 (Primary Joint Baseline):** Standard Ultralytics `v8DetectionLoss` (`BCEWithLogitsLoss`, `target_scores_sum` normalization, `hyp.cls=0.5`) plus the global Active/Obsolete head (`lambda_G=0.1`, 3-epoch ramp).
- **C1 (E1 + Class-Balanced Generalized Focal Loss):** Modifies only the detector classification BCE with effective-number class weights computed strictly from training boxes (`beta=0.999`, `n_Active=657`, `n_Obsolete=180`) and generalized focal weighting (`|y - p|^gamma`, `gamma=2.0`), keeping `target_scores_sum` normalization and `hyp.cls=0.5` unchanged.
- **C2 (E1 + EQLv2-Style Gradient Balancing):** Modifies only the detector classification BCE with Tan et al. (CVPR 2021) positive/negative gradient-ratio reweighting (`gamma=12.0`, `mu=0.8`, `alpha=4.0`, `init_ratio=100.0`, `eps=1e-10`), keeping `target_scores_sum` normalization and `hyp.cls=0.5` unchanged. No C1 CB-Focal loss, E2 consistency loss, Noisy-OR, or PDAR is present.

Comparing E1, C1, and C2 isolates whether established static/gradient class-imbalance controls alone resolve the severe Obsolete TB localization bottleneck before proceeding to the proposed **PDAR (E3)** method.

---

## 3. Mentor-Defined Evaluation Criteria

Authoritative roadmap: **`TBX11K_Journal_Publication_ToDo_List.docx`** (repository root; supersedes `TBX11K_Next_Steps_ToDo_Checklist.docx` where they differ; `YOLO_Test_Set_Comparison.pdf` is not used as authority).

- **Section 3 — Phase B (Standard Class-Imbalance Controls):** Compare E1, C1, and C2 on **validation only**; select the strongest standard imbalance control **never by EDS**.
- **Section 7 — Phase F (Freeze the Final Model Using Validation Only)** *(referenced as "Section 6, Phase F" in the task brief; in the `.docx`, Section 6 is Phase E localization baselines and Section 7 is Phase F)*:
  1. **Primary selection metric:** Detection `mAP50–95`.
  2. **Critical secondary metrics:** `Obsolete AP50–95`, followed by `Obsolete AP50`.
  3. **Safety check:** `Active AP50–95` must not show an unacceptable decline.
  4. **Image-level supporting metrics:** Global **macro PR-AUC**, with **Obsolete PR-AUC** reported separately (and ROC-AUC reported alongside).
  5. **Prohibition:** Do **not** use EDS as a selection metric.

---

## 4. Model Checkpoint Information

All three runs completed `150/150` epochs and used the identical validation-based checkpoint-selection rule: `fitness = 0.1 * mAP50 + 0.9 * mAP50-95` (EMA weights saved to `weights/best.pt`). Full manifest: [checkpoint_manifest.json](results/checkpoint_manifest.json).

| Model | Checkpoint Path (`best.pt`) | Size (bytes) | Total Params (Head) | Best Epoch (`results.csv`) | `results.csv` Fitness | SHA-256 (Verified Before = After) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **E1** | `yolo/runs/e1_yolov8s_150ep_seed42/weights/best.pt` | `22,520,608` | `11,138,168` (`1,794`) | `148` | `0.215760` | `89072a46fefa620967dab2c632146fc1e70e32e2d365146ecbd09cb3ad7617e9` |
| **C1** | `yolo/standard_class_imbalance_control/c1/runs/c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2/weights/best.pt` | `22,520,672` | `11,138,168` (`1,794`) | `141` | `0.132722` | `13dc7d581be4853de6f853398c86b01cfa17668738398d1e311b68cb88b66b6f` |
| **C2** | `yolo/standard_class_imbalance_control/c2/runs/c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4/weights/best.pt` | `22,520,736` | `11,138,168` (`1,794`) | `139` | `0.202430` | `642902d81661c2bf30cac84001b4ee9f0273a648d3d39e0053e294e3c59edd0d` |

**Verified identical training settings (all 19 checked keys match across E1, C1, C2):** `architecture=yolov8s.yaml`, `pretrained=False`, `epochs=150`, `patience=150`, `batch=4`, `imgsz=512`, `seed=42`, `deterministic=True`, `amp=True`, `optimizer=AdamW`, `lr0=0.001667`, `lrf=0.01`, `momentum=0.9`, `weight_decay=0.0005`, `close_mosaic=10`, `box=7.5`, `cls=0.5`, `dfl=1.5`, `lambda_g=0.1`.  
*Training run durations (from `experiment_metadata.json`):* E1 `7,985.64 s`, C1 `7,890.92 s`, C2 `7,697.96 s`.

---

## 5. Evaluation Dataset (Validation Split Only)

Verified directly from `yolo/dataset/images/val/` and `yolo/dataset/labels/val/` (no `tb1199` present; `dataset_val_only.yaml` created dynamically in a temp directory with **no `test:` key**):

| Quantity | Count |
| --- | ---: |
| Total validation images | `690` |
| Healthy (no boxes) | `570` |
| Active-only images | `103` |
| Obsolete-only images | `12` |
| Mixed images (Active + Obsolete) | `5` |
| Active-positive images (Active-only + Mixed) | `108` (`582` negative) |
| Obsolete-positive images (Obsolete-only + Mixed) | `17` (`673` negative) |
| Active bounding boxes | `172` |
| Obsolete bounding boxes | `23` |
| Total bounding boxes | `195` |

---

## 6. Unified Evaluation Methodology

All three checkpoints were evaluated by [evaluate_models.py](evaluate_models.py) using **one single deterministic FP32 validation pass per model** (`UnifiedValEvaluator`, subclassing `E1DetectionValidator` from `yolo/e1/e1_global_head.py`):

- **Environment:** `ultralytics 8.4.189`, `torch 2.14.1+cu130`, `Python 3.11.15`, `NVIDIA GeForce RTX 4050 Laptop GPU`.
- **Shared settings:** `imgsz=512`, `batch=4`, `conf=0.001`, `iou=0.70`, `max_det=300`, `half=False` (strict FP32), `workers=0`, `split="val"`, `seed=42` reset prior to each model.
- **Detection metrics:** Standard Ultralytics threshold-independent `AP50` and `AP50–95` (COCO 101-point precision-recall interpolation across IoU `0.50:0.05:0.95`), plus Ultralytics' operating-point Precision and Recall (`mp`, `mr`, `p[c]`, `r[c]`). Explicit check asserted `ap_class_index == [0, 1]` and verified `mAP == 0.5 * (AP_Active + AP_Obsolete)` to `<1e-6`.
- **Global classification metrics:** Captured from the exact same forward pass via `capture_neck_features_pre_hook` on `Detect` and `torch.sigmoid(model.global_head(pooled.float()))`. Per-image alignment with `labels/val/*.txt` was asserted for all `690` images (zero mismatches). Mixed images (`5`) contribute label `1` to both Active and Obsolete independently (multi-label evaluation).
  - **PR-AUC:** `sklearn.metrics.average_precision_score` (Average Precision, consistent with D1/E2 convention).
  - **ROC-AUC:** `sklearn.metrics.roc_auc_score`.
  - **Macro PR-AUC / ROC-AUC:** unweighted mean of Active and Obsolete values.
  - **Supplementary `F1@0.5`:** reported at an identical threshold (`0.50`) for all models; **not** a primary selection metric.
- **Sanity cross-check against D1 FP32 reference:** E1 global-head ROC-AUC reproduced D1 (`0.9904` Active / `0.9303` Obsolete) exactly (`0.990438` / `0.930251`).
- **Note on FP32 vs earlier FP16 logs:** Earlier standalone `eval_e1.py` ran detection with Ultralytics' default FP16 (`half=True`), reporting E1 `mAP50–95 = 0.1973` / `mAP50 = 0.3948`. In this unified strict-FP32 (`half=False`) evaluator, E1 scores `mAP50–95 = 0.1932` / `mAP50 = 0.3900`. All comparisons below strictly use the same FP32 evaluator — no values from different evaluators are mixed.

---

## 7. Overall Detection Results (Measured)

Source: [detection_metrics.csv](results/detection_metrics.csv) (all three checkpoints evaluated identically in FP32, `690` images, `195` boxes):

| Model | Precision (op. pt) | Recall (op. pt) | mAP50 | mAP50–95 (Primary) | Fitness (`0.1/0.9`) | `Δ mAP50–95` vs E1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** | `0.8460` | `0.3256` | **`0.3900`** | **`0.1932`** | **`0.2129`** | `—` |
| **C1** | `0.7136` | `0.2849` | `0.2700` | `0.1141` | `0.1297` | `-0.0791` |
| **C2** | `0.2839` | **`0.3720`** | `0.3786` | `0.1820` | `0.2016` | `-0.0112` |

*(C2 vs C1 on overall metrics: `Δ mAP50–95 = +0.0678`, `Δ mAP50 = +0.1087`, `Δ Recall = +0.0871`, `Δ Precision = -0.4297`.)*

---

## 8. Per-Class Detection Results (Measured)

Source: [detection_metrics.csv](results/detection_metrics.csv) and [per_class_comparison.csv](results/per_class_comparison.csv).

### ActiveTuberculosis (`108` images, `172` boxes)

| Model | Precision (op. pt) | Recall (op. pt) | Active AP50 | Active AP50–95 (Safety) | `Δ AP50–95` vs E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **E1** | **`0.6919`** | `0.6512` | **`0.6648`** | **`0.3351`** | `—` |
| **C1** | `0.4271` | `0.5698` | `0.4606` | `0.1953` | `-0.1399` |
| **C2** | `0.5121` | **`0.6570`** | `0.6255` | `0.3026` | `-0.0325` |

### ObsoletePulmonaryTuberculosis (`17` images, `23` boxes)

| Model | Precision (op. pt)* | Recall (op. pt) | Obsolete AP50 | Obsolete AP50–95 | `Δ AP50–95` vs E1 | `Δ AP50` vs E1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** | `1.0000*` | `0.0000` | `0.1151` | `0.0513` | `—` | `—` |
| **C1** | `1.0000*` | `0.0000` | `0.0794` | `0.0330` | `-0.0183` | `-0.0358` |
| **C2** | `0.0557` | **`0.0870`** | **`0.1318`** | **`0.0613`** | **`+0.0100`** | **`+0.0166`** |

*\*Important reading note:* Ultralytics assigns `Precision = 1.0000` by convention when `Recall = 0.0000` (zero true-positive detections emitted at the macro-F1 operating point). It does **not** indicate accurate Obsolete precision for E1 or C1.

---

## 9. Global Classification Results (Measured)

Source: [global_classification_metrics.csv](results/global_classification_metrics.csv) (`108` Active+ / `582` Active−; `17` Obsolete+ / `673` Obsolete−; threshold-independent `PR-AUC` computed via `average_precision_score`).

| Model | Active ROC-AUC | Active PR-AUC (AP) | Obsolete ROC-AUC | Obsolete PR-AUC (AP) | Macro ROC-AUC | Macro PR-AUC (AP) | Supp. Active F1@0.5 | Supp. Obsolete F1@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** | `0.9904` | `0.9111` | **`0.9303`** | **`0.3049`** | **`0.9603`** | **`0.6080`** | **`0.9156`** | `0.1905` |
| **C1** | `0.9881` | `0.9175` | `0.9121` | `0.1599` | `0.9501` | `0.5387` | `0.9130` | **`0.1947`** |
| **C2** | **`0.9915`** | **`0.9262`** | `0.9155` | `0.1437` | `0.9535` | `0.5350` | `0.8858` | `0.1500` |

*Mean predicted probabilities (diagnostic context):* E1 (`A=0.1671`, `O=0.0955`), C1 (`A=0.2155`, `O=0.1283`), C2 (`A=0.1583`, `O=0.0841`).

---

## 10. E1 vs C1 vs C2 Analysis (Interpretation)

### Key Pairwise Deltas (from [per_class_comparison.csv](results/per_class_comparison.csv))

| Scope | Metric | Role | `C1 − E1` | `C2 − E1` | `C2 − C1` |
| --- | --- | --- | ---: | ---: | ---: |
| Overall | `mAP50–95` | Primary | `-0.0791` | `-0.0112` | **`+0.0678`** |
| Overall | `mAP50` | Secondary | `-0.1200` | `-0.0113` | **`+0.1087`** |
| Active | `AP50–95` | Safety check | `-0.1399` | `-0.0325` | **`+0.1074`** |
| Active | `AP50` | Secondary | `-0.2042` | `-0.0392` | **`+0.1650`** |
| Obsolete | `AP50–95` | Critical secondary | `-0.0183` | **`+0.0100`** | **`+0.0283`** |
| Obsolete | `AP50` | Critical secondary | `-0.0358` | **`+0.0166`** | **`+0.0524`** |
| Global Macro | `PR-AUC (AP)` | Supporting | `-0.0693` | `-0.0730` | `-0.0037` |
| Global Active | `PR-AUC (AP)` | Supporting | `+0.0064` | **`+0.0151`** | `+0.0087` |
| Global Obsolete | `PR-AUC (AP)` | Supporting | `-0.1450` | `-0.1611` | `-0.0162` |
| Global Obsolete | `ROC-AUC` | Supporting | `-0.0182` | `-0.0148` | `+0.0034` |

### Answers to Core Comparison Questions

1. **Does C1 (CB-Focal) improve Obsolete localization over E1?**  
   **No.** C1 **degrades** every detection metric substantially: Obsolete `AP50–95` drops `-0.0183` (`0.0513 → 0.0330`), Obsolete `AP50` drops `-0.0358` (`0.1151 → 0.0794`), Active `AP50–95` collapses `-0.1399` (`0.3351 → 0.1953`), and overall `mAP50–95` drops `-0.0791` (`0.1932 → 0.1141`). Global Obsolete `PR-AUC` also drops sharply (`-0.1450`). Under the conservative untested-sweep configuration (`beta=0.999, gamma=2.0`, preserving `hyp.cls=0.5`), the focal factor `|y - p|^2` severely attenuates classification gradient scale (`train/cls_loss` drops to `~0.23–0.26` vs E1 `~6.66 → ~1.0`), under-training localization-aligned classification confidence.
2. **Does C2 (EQLv2-style) improve Obsolete localization over E1?**  
   **Modestly, with clear trade-offs.** C2 yields the highest Obsolete `AP50–95` (`0.0613`, `+0.0100` vs E1) and Obsolete `AP50` (`0.1318`, `+0.0166` vs E1), and achieves non-zero Obsolete recall (`0.0870`) at Ultralytics' operating point (vs `0.0000` for E1/C1, though with low precision `0.0557`). However, C2 lowers **overall `mAP50–95` (`-0.0112`)**, lowers **Active `AP50–95` (`-0.0325`)**, lowers **overall Precision (`0.8460 → 0.2839`, reflecting lower-threshold / noisier predictions triggered by reduced negative gradient weights)**, and drops **global Obsolete `PR-AUC` substantially (`0.3049 → 0.1437`, `-0.1611`)** and **Macro `PR-AUC` (`0.6080 → 0.5350`, `-0.0730`)**.
3. **Does C2 improve over C1?**  
   **Yes, decisively across detection.** C2 outperforms C1 by `+0.0678` overall `mAP50–95`, `+0.1087` overall `mAP50`, `+0.1074` Active `AP50–95`, `+0.0283` Obsolete `AP50–95`, and `+0.0524` Obsolete `AP50`. Global Macro `PR-AUC` is essentially tied (`0.5350` vs `0.5387`, `-0.0037`), with C2 slightly ahead on Active `PR-AUC` (`+0.0087`) and Obsolete `ROC-AUC` (`+0.0034`) and slightly behind on Obsolete `PR-AUC` (`-0.0162`).
4. **Are rare-class gains accompanied by unacceptable Active or overall degradation?**  
   - For **C1**: no rare-class gain exists, and Active `AP50–95` suffers severe degradation (`-0.1399`).  
   - For **C2**: the modest Obsolete detection gain (`+0.0100 AP50–95`, `+0.0166 AP50`) comes at the cost of a noticeable Active `AP50–95` decline (`-0.0325`), a slight overall `mAP50–95` decline (`-0.0112`), and a sharp drop in global Obsolete `PR-AUC` (`-0.1611`). Because the validation set has only `17` Obsolete-positive images, the `+0.0100` Obsolete detection gain is small and inconclusive from a single seed.
5. **Global vs. local divergence observation:** Interestingly, C2's gradient balancing helped *local* Obsolete AP slightly (`+0.0100` / `+0.0166`) and *global* Active ranking (`PR-AUC +0.0151`, `ROC-AUC +0.0011`), while *hurting* global Obsolete `PR-AUC` (`-0.1611`). Because EQLv2 suppresses negative detector gradients (`w_neg_O ≈ 0.110` at ep. 150) on shared neck features (`P3–P5`) that feed the global linear head, the backbone representations likely shifted toward higher sensitivity / noisier Obsolete responses, hurting top-rank precision on the 17 rare positives (`PR-AUC`).

---

## 11. Validation-Based Decision (Research Decision)

Applying the mentor's validation-only criteria (never using EDS):

| Role | Decision | Rationale |
| --- | --- | --- |
| **Strongest Standard Class-Imbalance Control (`C1` vs `C2`)** | **C2 (EQLv2-style gradient balancing)** | Clearly superior to C1 on primary `mAP50–95` (`0.1820` vs `0.1141`, `+0.0678`), Obsolete `AP50–95` (`0.0613` vs `0.0330`, `+0.0283`), Obsolete `AP50` (`0.1318` vs `0.0794`, `+0.0524`), and Active `AP50–95` (`0.3026` vs `0.1953`, `+0.1074`). C1 degraded both classes badly. |
| **Overall Best Model (`E1` vs `C1` vs `C2`)** | **E1 remains the primary joint baseline** | E1 leads primary overall `mAP50–95` (`0.1932` vs `0.1820`), Active `AP50–95` (`0.3351` vs `0.3026`), global Obsolete `PR-AUC` (`0.3049` vs `0.1437`), and global Macro `PR-AUC` (`0.6080` vs `0.5350`). C2's small Obsolete detection edge (`+0.0100 AP50–95`) does not outweigh those losses on a single seed with only 17 Obsolete-positive images. |

*(Selection strictly excluded EDS and test-split results.)*

---

## 12. Limitations

1. **Single random seed (`42`):** Without seeds `43` and `44`, variance across runs is unknown; small differences (especially C2's `+0.0100` Obsolete `AP50–95` and `+0.0166` `AP50`) **cannot** be claimed statistically significant.
2. **Very small rare-class validation sample:** Only `17` Obsolete-positive images (`23` bounding boxes) exist in the validation split. A single positive image's rank shift moves Obsolete `PR-AUC` / `AP` substantially.
3. **Validation-only evidence:** Final test evaluation is reserved strictly for frozen models after Phase C/D/G completion.
4. **No hyperparameter sweep on C1/C2:** Per the mentor's instruction to avoid large sweeps on controls, C1 used conservative `beta=0.999, gamma=2.0` (with unchanged `hyp.cls=0.5`) and C2 used official EQLv2 defaults (`gamma=12, mu=0.8, alpha=4`). Tuning `hyp.cls` or focal `gamma` could alter C1's behavior; findings apply to the *standard, untuned* configurations tested here.
5. **FP32 vs FP16 precision:** This evaluator intentionally uses strict FP32 (`half=False`) for reproducibility across models and parity with D1, producing slightly lower detection numbers (~`0.004 mAP50–95` for E1) than Ultralytics' default FP16 inference. Do not mix FP16 and FP32 rows.
6. **Non-fatal warning logged:** Ultralytics emitted `WARNING 'half' is deprecated and will be removed in the future. Use 'quantize' instead.` — this did not affect computation (`half=False` took effect normally).

---

## 13. Data Integrity and Reproducibility

- **Test-split isolation:** Verified. `evaluate_models.py` constructed a temporary `dataset_val_only.yaml` containing **only** `train` and `val` keys (no `test:` key), and asserted exact validation counts (`690` images, `195` boxes).
- **Checkpoint SHA-256 verification:** All three `best.pt` checkpoints were byte-identical before and after evaluation (see table in §4 and [checkpoint_manifest.json](results/checkpoint_manifest.json)). Additional protected-file spot check passed for `yolo/train_e0.py`, E0 `best.pt`, `yolo/e1/e1_global_head.py`, `c1_loss.py`, and `c2_loss.py`.
- **Git status before & after evaluation:** `git diff --stat HEAD` is **empty** (zero tracked files modified). No pre-existing untracked files were modified. The only new directory created is `yolo/standard_class_imbalance_control/unified_evaluation/`.
  ```text
  ?? TBX11K_Journal_Publication_ToDo_List.docx
  ?? pyrefly.toml
  ?? yolo/e1/eval_outputs/TEST_EVAL_LOG.md
  ?? yolo/e1/eval_outputs/comparison_test.csv
  ?? yolo/e1/eval_outputs/comparison_test.md
  ?? yolo/e1/eval_outputs/e0_test/
  ?? yolo/e1/eval_outputs/e1_test/
  ?? yolo/e1/post_d1_analysis/
  ?? yolo/standard_class_imbalance_control/
  ```
- **No automatic Git commit** was performed.

---

## 14. Final Conclusion and Next Research Step

- **Conclusion:** Between the two standard class-imbalance controls tested under identical conditions, **C2 (EQLv2-style gradient balancing)** is decisively stronger than **C1 (CB-Focal)** for object detection (`+0.0678 mAP50–95`, `+0.0283 Obsolete AP50–95`, `+0.1074 Active AP50–95`). However, **neither control dominates E1**: C1 collapses Active and Obsolete localization, while C2 achieves only a modest, single-seed Obsolete detection increase (`+0.0100 AP50–95`) at the expense of overall `mAP50–95` (`-0.0112`), Active `AP50–95` (`-0.0325`), and global Obsolete `PR-AUC` (`-0.1611`).
- **Next Research Step:** Per `TBX11K_Journal_Publication_ToDo_List.docx` (§4 Phase C), keep **E1** as the primary joint baseline and retain **C2** as the **strongest standard class-imbalance control comparator**. Proceed next to designing and implementing **E3 = E1 + Phenotype-Difficulty Adaptive Reweighting (PDAR)** (no consistency loss in the first E3 run), using validation-only selection against **E1** and **C2**. Do **not** open the test set yet.
