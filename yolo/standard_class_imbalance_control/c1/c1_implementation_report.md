# C1 Implementation Report — E1 + Class-Balanced Generalized Focal Loss

- **Authority Note:** `TBX11K_Journal_Publication_ToDo_List.docx` was not found in the repository; the explicit C1 specification in the task prompt was followed as authoritative.
- **Scope:** C1 only (`beta = 0.999`, `gamma = 2.0`, `lambda_G = 0.1`, `seed = 42`, `150` epochs). No consistency loss, no Noisy-OR, no PDAR, no second imbalance method.

---

## 1. Phase 1 Inspection Findings

### A. Original YOLO Classification Loss (`ultralytics/utils/loss.py`, `v8DetectionLoss`)
- Line 365: `self.bce = nn.BCEWithLogitsLoss(reduction="none")`
- Lines 432–435: `pred_scores = preds["scores"].permute(0, 2, 1).contiguous()` -> shape **`(B, 5376, 2)`** (`0: ActiveTuberculosis`, `1: ObsoletePulmonaryTuberculosis`).
- Line 461: `target_scores_sum = target_scores.sum().clamp_(min=1)`.
- Line 464: `bce_loss = self.bce(pred_scores, target_scores.to(dtype))` (element-wise `(B, 5376, 2)`).
- Line 467: `loss[1] = bce_loss.sum() / target_scores_sum`.
- Line 483: `loss[1] *= self.hyp.cls` (`cls = 0.5`).
- Box loss (`loss[0]`, gain `7.5`) and DFL loss (`loss[2]`, gain `1.5`) come from `self.bbox_loss(...)` (lines 470–480).

### B. Classification Target Type
- `TaskAlignedAssigner` (line 451) produces **IoU-aware soft targets** `target_scores` in `[0, 1]`, not hard binary `0/1` targets.

### C. E1 Initialization, `lambda_G`, and Ramp
- Fresh random initialization from `yolov8s.yaml` (`pretrained = False`, `seed = 42`, `deterministic = True`), no checkpoint loaded, nothing frozen.
- `model.global_head = nn.Linear(896, 2)` created inside `torch.random.fork_rng()`.
- `lambda_g = 0.1`, with zero-indexed ramp `min(1.0, float(self.current_epoch) / 3.0)` during training (`1.0` in eval).

### D. Training-Only Class Counts (`yolo/dataset/labels/train/*.txt`, Test Split Untouched)
- `3,219` label files (`2,660` empty healthy, `0` invalid/malformed).
- **`n_0` (Active):** `657` training boxes.
- **`n_1` (Obsolete):** `180` training boxes.
- With `beta = 0.999`:
  - `w_raw`: Active = `0.0020756957901681087`, Obsolete = `0.006067776713681892`
  - **`w_norm` (sum = 2):** Active = **`0.5097814941198068`** (~`0.51`), Obsolete = **`1.4902185058801931`** (~`1.49`).

---

## 2. Exact C1 Loss Formulation & Methodological Notes

- **Generalized Focal Factor for Soft Targets:**
  $$|y_{a,k} - p_{a,k}|^{\gamma}$$
  where $p_{a,k} = \sigma(\text{logit}_{a,k})$ and $y_{a,k} \in [0, 1]$ is the soft target from `TaskAlignedAssigner`. For hard binary targets $y \in \{0, 1\}$, $|y - p|^\gamma$ equals $(1 - p_t)^\gamma$ identically.
- **Element-wise CB-Focal BCE (applied to ALL anchor/class elements, positive AND negative):**
  $$L_{cls} = \frac{\text{hyp.cls}}{\max(1, \sum_{a,k} y_{a,k})} \sum_{a,k} w_k |y_{a,k} - p_{a,k}|^{\gamma} \operatorname{BCE}(p_{a,k}, y_{a,k})$$
  - Exact original `.sum() / target_scores_sum` and `* self.hyp.cls` are preserved.
  - **Methodological Note:** Applying $w_k$ to both positive and negative elements increases the contribution of Obsolete negative anchors (`w_1 / w_0 = 2.9232`). This is intentional under the approved specification.
  - **Unchanged Terms:** Box loss, DFL loss, E1 global BCE, `lambda_G = 0.1`, global-loss ramp, optimizer (`AdamW`), augmentation, `close_mosaic = 10`, and `150`-epoch schedule.
  - **Disabled-Balancing Parity:** When `--gamma 0 --no-class-weights`, `compute_cb_focal_bce_elementwise` returns the exact unmodified `self.bce(pred_scores, y)` tensor.
  - **NOTE:** Adding a positive-only or asymmetric class-weighting ablation could be useful in future work if Obsolete negative anchor weighting over-suppresses recall (not implemented here).

---

## 3. Files Created (`yolo/standard_class_imbalance_control/c1/` Only)
- `yolo/standard_class_imbalance_control/c1/c1_loss.py`
- `yolo/standard_class_imbalance_control/c1/train_c1.py`
- `yolo/standard_class_imbalance_control/c1/test_c1_unit.py`
- `yolo/standard_class_imbalance_control/c1/c1_implementation_report.md`
- `yolo/standard_class_imbalance_control/c1/c1_manual_training_guide.md`

---

## 4. Verification & Smoke-Test Results *(Engineering Checks Only — NOT Research Results)*

- **Test A (Class Weights):** PASS — `n_k={0: 657, 1: 180}`, `w_norm={0: 0.509781, 1: 1.490219}`, sum = `2.000000000000`.
- **Test B (Loss Tests):** PASS — disabled max diff vs original BCE = `0.00e+00`; hard-target focal vs textbook formula max diff = `7.15e-07`; soft targets finite with finite non-zero gradients; Obsolete/Active weight ratio = `2.9232`.
- **Test C (Unchanged Losses):** PASS — `box_diff=0.0`, `dfl_diff=0.0`, `global_bce_diff=0.0`, `cls_diff=4.802359`.
- **Test D (1-Epoch Disabled-Balancing Parity Smoke Test vs E1 Epoch 1):** PASS — **exact `0.000000` abs / `0.000000%` pct diff** across `train/box_loss` (`2.48593`), `train/cls_loss` (`6.65839`), `train/dfl_loss` (`2.61487`), `train/global_bce` (`0.72241`), `val/box_loss` (`0.45914`), `val/cls_loss` (`6.83964`), `val/dfl_loss` (`0.60566`), `val/global_bce` (`0.75505`), `precision` (`0.00274`), `recall` (`0.54727`), `mAP50` (`0.00379`), and `mAP50-95` (`0.00092`).
- **Test E (Enabled C1 Smoke Test, `beta=0.999`, `gamma=2`, `epochs=150`):** PASS — no `NaN`/`Inf`; `train/cls_loss`: `0.25756` (Ep 1), `0.23303` (Ep 2), `0.23103` (Ep 3); `val/cls_loss`: `0.40746`, `0.10187`, `0.07902`; `c1_class_loss_log.csv` recorded `w_active=0.509781`, `w_obsolete=1.490219`, and per-class mean focal BCE; `args.yaml` retained `epochs: 150`.
  *(Note: Epoch 2 finished just before the interrupt killed the background process, so `--resume` resumed from Epoch 2's `last.pt` and executed Epoch 3, cleanly stopping via `--stop-after-epochs 2` since `3 >= 2`.)*
- **Test F (Fresh-Process Checkpoint Load & Resume):** PASS — `YOLO('.../weights/best.pt')` loaded and ran prediction in a fresh Python process with zero `yolo/standard_class_imbalance_control/c1/` imports; `--resume` completed cleanly (`resume_exit=0`).
- **Test G (SHA-256 & Cleanup):** PASS — `5/5` E0 locked hashes match `yolo/E0_LOCKED.md`, `6/6` E1 manifest hashes match `protected_file_hash_manifest.json`, `4/4` pre/post `REF_ONLY` hashes (`train_e1.py`, `eval_e1.py`, `e2_consistency.py`, `train_e2.py`) match; all `_smoke_c1_*` directories deleted; test split never accessed.
