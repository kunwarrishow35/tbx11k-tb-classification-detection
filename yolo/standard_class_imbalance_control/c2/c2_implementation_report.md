# C2 Implementation Report — E1 + EQLv2-Style Gradient Balancing

**Experiment ID:** C2 (Standard Class-Imbalance Control)  
**Repository:** `C:\Users\kunwa\Desktop\IEEE RESEARCH`  
**Implementation Directory:** `yolo/standard_class_imbalance_control/c2/`  
**Training Output Directory (reserved for full run):** `yolo/standard_class_imbalance_control/c2/runs/<run_name>/`  
**Date:** 2026-12-20  
**Status:** Implemented, verified (Tests A–I passed), smoke-tested and cleaned up. **Full 150-epoch training NOT started** (awaiting explicit approval).

---

## 1. Mentor Requirement Compliance Checklist

Authoritative document inspected: **`TBX11K_Journal_Publication_ToDo_List.docx`** (repository root, Section 3 *Phase B — Standard Class-Imbalance Controls*, C2).

| Requirement | Source | Status | Evidence |
| --- | --- | --- | --- |
| Start from E1 formulation (not E2) | ToDo List §3 | PASS | `C2EQLv2Loss`, `C2DetectionValidator`, `C2DetectionTrainer` subclass E1 classes directly (`yolo/e1/e1_global_head.py`). Zero E2/consistency imports. |
| Do not inherit C1 CB-Focal loss | ToDo List §3; Prompt | PASS | AST import check in `test_c2_unit.py` confirms zero imports of `c1_loss`, `train_c1`, `e2_`, `noisy_or`, or `pdar`. |
| Implement established long-tailed detection control (EQLv2-style positive/negative gradient balancing) | ToDo List §3 (C2) | PASS | `EQLv2GradientState` + `compute_eqlv2_bce_elementwise` implement Tan et al. (CVPR 2021) gradient-guided pos/neg balancing. |
| Keep all non-imbalance settings identical to E1 and C1 | ToDo List §3 (C2) | PASS | `verify_args_against_e0()` passed against frozen `yolo/runs/e0_yolov8s_150ep_seed42/args.yaml` (`yolov8s.yaml`, `pretrained=False`, seed `42`, `150` ep, `patience=150`, `batch=4`, `imgsz=512`, `AdamW`, `lr0=0.001667`, `lrf=0.01`, `momentum=0.9`, `wd=0.0005`, `close_mosaic=10`, identical augs, `lambda_G=0.1`). |
| Document exactly which loss terms are modified | ToDo List §3 (C2) | PASS | Sections 3–4 & 6 below; only the element-wise detector classification BCE term is weighted. |
| Verify parity when balancing mechanism is disabled | ToDo List §3 (C2); Test A | PASS | Exact `0.0000%` difference across all 16 non-time columns of `results.csv` vs E1 Epoch 1 (Section 9). |
| No PDAR, no Noisy-OR, no E2 consistency loss | ToDo List §3; Prompt | PASS | Strictly excluded. |
| Checkpoint selection by detection fitness (`0.1*mAP50 + 0.9*mAP50-95`), NOT EDS | ToDo List §3 | PASS | Stock Ultralytics `fitness` rule preserved; EDS is not computed or referenced. |
| Train/val split isolation (no test-set access) | ToDo List §1; Test H | PASS | `run_train_val_preflight_check()` audits `train` (3,219 imgs, 837 boxes) and `val` (690 imgs, 195 boxes) only. |
| Protect E0, E1, E2, D1, C1 files and manifests | Prompt; Test I | PASS | 20/20 protected files SHA-256 verified unchanged (Section 13). |
| Unified E1/C1/C2 validation evaluation postponed | Prompt Phase 7 | PASS | Not executed; requirements documented in Section 17. |

### Superseding Note Across Mentor Documents

- **Older document (`TBX11K_Next_Steps_ToDo_Checklist.docx`, lines 70–79):** Defined C2 as effective-number class weighting on top of **E2**.
- **Latest authoritative document (`TBX11K_Journal_Publication_ToDo_List.docx`, 17 Dec 2026, §3):** Supersedes the older plan — starts **both C1 and C2 from E1 (not E2)**, uses CB-Focal for C1, and assigns **EQLv2-style positive/negative gradient balancing** to C2. This implementation follows the latest authoritative document strictly.

---

## 2. Research Paper and Reference Details

- **Primary paper:** J. Tan, X. Lu, G. Zhang, C. Yin, and Q. Li, *"Equalization Loss v2: A New Gradient Balance Approach for Long-tailed Object Detection,"* Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2021, pp. 1685–1694.
  - **DOI:** `10.1109/CVPR46437.2021.00173`
  - **arXiv:** `https://arxiv.org/abs/2012.08548`
  - **CVF Open Access:** `https://openaccess.thecvf.com/content/CVPR2021/papers/Tan_Equalization_Loss_v2_A_New_Gradient_Balance_Approach_for_Long-Tailed_CVPR_2021_paper.pdf`
- **Official implementation:** `https://github.com/tztztztztz/eqlv2` (`mmdet/models/losses/eqlv2.py`).
- **Detector framework reference:** Installed Ultralytics `8.4.189` (`ultralytics.utils.loss.v8DetectionLoss`, `ultralytics.engine.trainer.BaseTrainer`).

---

## 3. Explanation of the EQLv2 Adaptation to YOLOv8s

Official EQLv2 operates inside a two-stage/anchor-based MMDetection classifier with hard one-hot targets $y \in \{0, 1\}$ and an extra background/objectness logit (`[:-1]` excluded from gradient accumulation). Three minimal, mathematically principled adaptations are required for YOLOv8s `v8DetectionLoss`:

1. **No objectness/background branch:** YOLOv8s `Detect` is anchor-free with `nc = 2` sigmoid class logits (`0: ActiveTuberculosis`, `1: ObsoletePulmonaryTuberculosis`). Both classes are balanced directly (no `[:-1]` slice).
2. **TaskAlignedAssigner IoU-aware soft targets $y_{b,a,j} \in [0, 1]$:**
   - The official algebraic weight formula $W_{b,a,j} = w_j^{\text{pos}} y_{b,a,j} + w_j^{\text{neg}} (1 - y_{b,a,j})$ and gradient formula $g_{b,a,j} = |y_{b,a,j}(\sigma(z_{b,a,j}) - 1) + (1 - y_{b,a,j})\sigma(z_{b,a,j})| = |\sigma(z_{b,a,j}) - y_{b,a,j}|$ are continuous exact extensions to $y \in [0, 1]$ and reduce identically to the official formula for hard $y \in \{0, 1\}$. No arbitrary positive threshold is introduced.
   - Background anchors ($y = 0$) receive exact weight $w_j^{\text{neg}}$. High-quality foreground anchors ($y \to 1$) receive weight approaching $w_j^{\text{pos}}$.
3. **Training-only detached accumulation in `float64` & standalone checkpointing:**
   - Gradient statistics update **only** during `model.training == True`; validation is strictly read-only (`update_stats=False`).
   - `pos_grad` and `neg_grad` accumulate in `torch.float64` to avoid FP32 precision stagnation across ~120,750 iterations (150 epochs × 805 batches).
   - `torch.sigmoid(gamma * (r - mu))` is used for `map_func` (mathematically identical to $1 / (1 + e^{-\gamma(r - \mu)})$ and overflow-safe for any extreme ratio).
   - State is persisted in a sidecar JSON (`c2_eqlv2_state.json`) rather than a custom `nn.Module` attached to `model`, keeping `best.pt` / `last.pt` 100% standalone and loadable without importing any C2 module.

---

## 4. Mathematical Formulation of Implemented C2 Loss

For batch index $b \in \{1, \dots, B\}$, anchor $a \in \{1, \dots, 5376\}$, and class $j \in \{0, 1\}$ (`Active`, `Obsolete`):

1. **Mapping and dynamic class weights** (computed from *prior* cumulative ratio $r_j$ before updating statistics for the current batch):
   $$q_j = \sigma\!\big(\gamma (r_j - \mu)\big) = \frac{1}{1 + \exp\!\big(-\gamma(r_j - \mu)\big)}$$
   $$w_j^{\text{neg}} = q_j, \qquad w_j^{\text{pos}} = 1 + \alpha (1 - w_j^{\text{neg}})$$
2. **Element-wise detection classification loss** (weights strictly detached from autograd):
   $$W_{b,a,j} = \mathrm{sg}\!\big(w_j^{\text{pos}} y_{b,a,j} + w_j^{\text{neg}} (1 - y_{b,a,j})\big)$$
   $$\mathcal{L}^{\text{C2}}_{\text{cls}} = \text{hyp.cls} \cdot \frac{\sum_{b,a,j} W_{b,a,j} \cdot \mathrm{BCEWithLogits}(z_{b,a,j}, y_{b,a,j})}{\max\!\big(\sum_{b,a,j} y_{b,a,j},\, 1\big)}$$
3. **Gradient-statistics update** (training mode only, detached `float64`):
   $$g_{b,a,j} = \big|\sigma(z_{b,a,j}) - y_{b,a,j}\big|$$
   $$G_j^{\text{pos}} \leftarrow G_j^{\text{pos}} + \sum_{b,a} g_{b,a,j}\, y_{b,a,j}\, W_{b,a,j}, \qquad G_j^{\text{neg}} \leftarrow G_j^{\text{neg}} + \sum_{b,a} g_{b,a,j}\, (1 - y_{b,a,j})\, W_{b,a,j}$$
   $$r_j = \begin{cases} G_j^{\text{pos}} / (G_j^{\text{neg}} + \varepsilon) & \text{if } G_j^{\text{pos}} > 0 \text{ or } G_j^{\text{neg}} > 0 \\ r_0 & \text{otherwise} \end{cases}$$
4. **Total training loss** (unchanged E1 structure):
   $$\mathcal{L}_{\text{total}} = B \cdot \big(\mathcal{L}_{\text{box}} + \mathcal{L}^{\text{C2}}_{\text{cls}} + \mathcal{L}_{\text{dfl}}\big) + B \cdot \lambda_G \cdot \min(1, t/3) \cdot \mathcal{L}_{\text{global\_bce}}$$

---

## 5. Hyperparameters and Sources

| Parameter | Value | Source Classification | Reference |
| --- | --- | --- | --- |
| `gamma` ($\gamma$) | `12.0` | Literature-derived default | Tan et al. CVPR 2021; `tztztztztz/eqlv2` `eqlv2.py` |
| `mu` ($\mu$) | `0.8` | Literature-derived default | Tan et al. CVPR 2021; `tztztztztz/eqlv2` `eqlv2.py` |
| `alpha` ($\alpha$) | `4.0` | Literature-derived default | Tan et al. CVPR 2021; `tztztztztz/eqlv2` `eqlv2.py` |
| `init_ratio` ($r_0$) | `100.0` | Literature-derived default | `tztztztztz/eqlv2` `eqlv2.py` (`torch.ones(C) * 100`) |
| `eps` ($\varepsilon$) | `1e-10` | Literature-derived default | `tztztztztz/eqlv2` `eqlv2.py` (`neg_grad + 1e-10`) |
| `lambda_g` ($\lambda_G$) | `0.1` | Mentor requirement (E1 frozen) | `yolo/e1/e1_global_head.py`; ToDo List §3 |
| `warmup_epochs` (global head ramp) | `3.0` | Mentor requirement (E1 frozen) | `yolo/e1/e1_global_head.py` |
| `model` / `pretrained` | `yolov8s.yaml` / `False` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `epochs` / `patience` | `150` / `150` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `imgsz` / `batch` / `nbs` / `workers` | `512` / `4` / `64` / `2` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `optimizer` / `lr0` / `lrf` / `momentum` / `weight_decay` | `AdamW` / `0.001667` / `0.01` / `0.9` / `0.0005` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `box` / `cls` / `dfl` gains | `7.5` / `0.5` / `1.5` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `seed` / `deterministic` / `amp` | `42` / `True` / `True` | Mentor requirement (E0/E1 frozen) | `yolo/E0_LOCKED.md` |
| `close_mosaic` / augmentations | `10` / identical to E0 | Mentor requirement (E0/E1 frozen) | `yolo/runs/e0_yolov8s_150ep_seed42/args.yaml` |

*No custom/invented hyperparameters were introduced.*

---

## 6. Explicit Confirmation of Unchanged E1 Invariants

Confirmed by code inspection (`c2_loss.py:293-336`) and verified by Test D (`torch.equal`) + Test A (`0.0000%` diff):

- `target_scores_sum = target_scores.sum().clamp_(min=1)` — **UNCHANGED**
- `loss[1] = bce_loss.sum() / target_scores_sum` — **UNCHANGED**
- `self.hyp.cls = 0.5` gain — **UNCHANGED**
- `self.bbox_loss(...)` (`box_loss` with `hyp.box = 7.5`, `dfl_loss` with `hyp.dfl = 1.5`) — **UNCHANGED**
- E1 global head (`nn.Linear(896, 2)` created inside `torch.random.fork_rng()`), `capture_neck_features_pre_hook`, `global_bce` (`lambda_g = 0.1`, ramp `min(1.0, epoch / 3.0)`) — **UNCHANGED**
- `results.csv` column schema `("box", "cls", "dfl", "global_bce")` — **UNCHANGED** (EQLv2 diagnostics logged separately to `c2_eqlv2_diagnostics.csv`).

---

## 7. Files Created and Modified

**Created (all under `yolo/standard_class_imbalance_control/c2/`):**
- `c2_loss.py` — `EQLv2GradientState`, `compute_eqlv2_bce_elementwise`, `C2EQLv2Loss`, `C2DetectionValidator`, `C2DetectionTrainer`
- `train_c2.py` — training CLI entrypoint (`--disable-balancing`, `--stop-after-epochs`, `--resume`, train+val-only audit)
- `test_c2_unit.py` — synthetic & invariant unit test suite (Tests B, C, D, E, F-unit)
- `c2_implementation_report.md` — this report
- `c2_manual_training_guide.md` — manual launch, monitoring, and resume instructions

**Modified outside `c2/`:** **NONE** (0 tracked files modified; 0 existing untracked files modified).  
**Disposable smoke directories created and deleted:** `_smoke_c2_parity_e1`, `_smoke_c2_enabled` (both verified deleted; empty `c2/runs/` removed).

---

## 8. Synthetic Test Results (`test_c2_unit.py`)

Executed with `C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe` after `py_compile` passed (exit code `0`):

- **Test B (Gradient behaviour):** `PASS` — verified `init_ratio=100` yields `w_pos=w_neg=1.0`; verified skewed ratio `(2.0, 0.1)` gives exact analytical `(pos_w, neg_w)`; verified autograd logit gradients scale element-wise by exact `W` including soft target `0.8`; verified per-class independence during `collect_grad`; verified disabled mode returns exact unmodified tensor with `total_steps=0`.
- **Test C (Numerical stability):** `PASS` — zero NaN/Inf across no-Active+, no-Obsolete+, healthy-only batch, extreme logits `±80`, degenerate zero-gradient (`p == y`), extreme imbalance `1000:1`, extreme ratios `(-1e6, 1e6)` / `(0, 1e-30)` / `(1e-12, 1e12)`. Post-10-healthy-batches check: `w_neg=6.77e-05, w_pos=4.9997`, recovering smoothly on first Obsolete+ anchor (`r_O=0.0125`).
- **Test D (Unchanged loss components):** `PASS` — disabled C2 matches `E1DetectionLoss` with exact `torch.equal` on `total`, `box_loss`, `cls_loss`, `dfl_loss`, `global_bce`; enabled C2 with skewed ratio modifies **only** `cls_loss` (`5.062181 -> 4.362895`); eval mode does not mutate `total_steps`.
- **Test E (Initialization, config, data isolation):** `PASS` — `verify_args_against_e0()` passed, `pretrained=False`, `freeze=None`, `epochs=patience=150`, `cls=0.5`, `box=7.5`, `dfl=1.5`, `imgsz=512`, `batch=4`, `seed=42`, train/val preflight audit returned strictly `{"train", "val"}` (3,219 / 690 images; 837 / 195 boxes; 0 invalid), AST check confirmed zero forbidden imports.
- **Test F unit (JSON round-trip):** `PASS` — exact `float64` save/load round-trip of `pos_grad`, `neg_grad`, `pos_neg`, `total_steps`, `last_saved_epoch`, and hyperparameters.

---

## 9. Exact E1 Parity Results (Test A — Disabled Balancing)

Command: `train_c2.py --disable-balancing --epochs 150 --stop-after-epochs 1 --name _smoke_c2_parity_e1`  
Compared against `yolo/runs/e1_yolov8s_150ep_seed42/results.csv` Epoch 1:

| Column | E1 (Epoch 1) | C2 Disabled (Epoch 1) | Abs Diff | Rel % |
| --- | ---: | ---: | ---: | ---: |
| `epoch` | `1` | `1` | `0` | `0.0000%` |
| `time` | `130.919` | `94.5921` | wall-clock | N/A |
| `train/box_loss` | `2.48593` | `2.48593` | `0` | `0.0000%` |
| `train/cls_loss` | `6.65839` | `6.65839` | `0` | `0.0000%` |
| `train/dfl_loss` | `2.61487` | `2.61487` | `0` | `0.0000%` |
| `train/global_bce` | `0.72241` | `0.72241` | `0` | `0.0000%` |
| `metrics/precision(B)` | `0.00274` | `0.00274` | `0` | `0.0000%` |
| `metrics/recall(B)` | `0.54727` | `0.54727` | `0` | `0.0000%` |
| `metrics/mAP50(B)` | `0.00379` | `0.00379` | `0` | `0.0000%` |
| `metrics/mAP50-95(B)` | `0.00092` | `0.00092` | `0` | `0.0000%` |
| `val/box_loss` | `0.45914` | `0.45914` | `0` | `0.0000%` |
| `val/cls_loss` | `6.83964` | `6.83964` | `0` | `0.0000%` |
| `val/dfl_loss` | `0.60566` | `0.60566` | `0` | `0.0000%` |
| `val/global_bce` | `0.75505` | `0.75505` | `0` | `0.0000%` |
| `lr/pg0` | `0.000554976` | `0.000554976` | `0` | `0.0000%` |
| `lr/pg1` | `0.000554976` | `0.000554976` | `0` | `0.0000%` |
| `lr/pg2` | `0.000554976` | `0.000554976` | `0` | `0.0000%` |

**Result:** **PASS — exact `0.0000%` difference across all 16 non-time columns.**

---

## 10. Smoke-Test Results (ENGINEERING CHECK ONLY — NOT RESEARCH RESULTS)

> **Warning:** The numbers below are strictly engineering verification from a 2-epoch disposable smoke test (`_smoke_c2_enabled`, deleted after verification) on the full 150-epoch schedule. They must **never** be cited as C2 research results or compared against E1/C1.

- **Epoch 1 (fresh start, interrupted after `last.pt` saved):** `805` steps (`519` Active+ batches, `189` Obsolete+ batches); `train/box=2.48869`, `train/cls=4.8243`, `train/dfl=2.58118`, `train/global_bce=0.72121`; `val/box=0.46831`, `val/cls=13.5466`, `val/dfl=0.58414`, `val/global_bce=0.64815`. All finite.
  - EQLv2 diagnostics: Active `pos_grad=4058.624025`, `neg_grad=6441.524528`, `ratio=0.630072`, `w_pos=4.539381`, `w_neg=0.115155`; Obsolete `pos_grad=994.470615`, `neg_grad=1876.108890`, `ratio=0.530071`, `w_pos=4.849125`, `w_neg=0.037719`.
- **Epoch 2 (via `--resume --stop-after-epochs 2`):** `1610` cumulative steps (`+805` steps); `train/box=2.26201`, `train/cls=4.05587`, `train/dfl=2.21718`, `train/global_bce=0.4119`; `val/box=0.49285`, `val/cls=2.93126`, `val/dfl=0.52507`, `val/global_bce=0.20658`. All finite; configured `epochs=150, patience=150` preserved in `args.yaml`.
  - EQLv2 diagnostics: Active `pos_grad=7600.955939` (`+3542.331914`), `neg_grad=11909.036069` (`+5467.511541`), `ratio=0.638251`, `w_pos=4.497842`, `w_neg=0.125540`; Obsolete `pos_grad=1911.320159` (`+916.849545`), `neg_grad=3473.781636` (`+1597.672747`), `ratio=0.550213`, `w_pos=4.809834`, `w_neg=0.047542`.
- **Cleanup verified:** `_smoke_c2_enabled exists: False`, `c2\runs exists: False`.

---

## 11. Checkpoint and Resume Verification (Test F)

- Pre-resume `weights/last.pt` inspected: `epoch=0`, `has_optimizer=True`, `has_ema=True`, `train_args.epochs=150`, `train_args.patience=150`.
- Resume log confirmed: `[C2 EQLv2 Resume] Restored state from ...\c2_eqlv2_state.json | steps=805 last_epoch=1 | r=(0.6301, 0.5301) | w_pos=(4.5394, 4.8491) | w_neg=(0.1152, 0.0377)`.
- Arithmetic continuity across Epoch 1 → Epoch 2 verified exact: `total_steps` `805 -> 1610`; `pos_grad_A` `4058.624025 + 3542.331914 = 7600.955939`; `neg_grad_O` `1876.108890 + 1597.672747 = 3473.781637`.
- **Result:** `PASS`.

---

## 12. Fresh-Process Standalone Checkpoint Loading Verification (Test G)

Fresh Python process executed `YOLO("_smoke_c2_enabled/weights/best.pt")` and `model.predict()` on one validation image (`h3525.png`, never test):

- Custom modules in `sys.modules` before load / after load / after predict: `[]` / `[]` / `[]`.
- `hasattr(model.model, "global_head")`: `True`, type `nn.Linear(in_features=896, out_features=2, bias=True)`.
- Pre-hooks remaining on `Detect` module inside saved checkpoint: `0`.
- Standalone prediction completed cleanly (`57` boxes on random-early-epoch smoke model).
- **Result:** `PASS`.

---

## 13. E0 Lock, Post-D1 Manifest, and C1 Integrity Results (Test I)

All **20/20** checked files matched their recorded SHA-256 checksums identically:

- **E0 lock (`yolo/E0_LOCKED.md`):** 5/5 `PASS` (`train_e0.py`, `args.yaml`, `results.csv`, `weights/best.pt`, `weights/last.pt`).
- **Post-D1 manifest (`yolo/e1/post_d1_analysis/protected_file_hash_manifest.json`):** 6/6 `PASS` (`e1_global_head.py`, `diag_d1_noisyor.py`, E1 `args.yaml`, `results.csv`, `weights/best.pt`, `weights/last.pt`).
- **Additional E1/C1 baselines:** 9/9 `PASS` (`train_e1.py`, `eval_e1.py`, C1 `c1_loss.py`, `train_c1.py`, `test_c1_unit.py`, C1 `args.yaml`, `results.csv`, `weights/best.pt`, `weights/last.pt`).

---

## 14. Before-and-After Git Status and Diff Statistics

- **Before (`git diff --stat HEAD`):** empty (0 tracked files modified).
- **After (`git diff --stat HEAD`):** empty (0 tracked files modified).
- **Before & After `git status --short`** (all pre-existing untracked entries unchanged; new C2 files reside inside the already-untracked `yolo/standard_class_imbalance_control/` directory):
  ```text
  ?? TBX11K_Journal_Publication_ToDo_List.docx
  ?? yolo/e1/eval_outputs/TEST_EVAL_LOG.md
  ?? yolo/e1/eval_outputs/comparison_test.csv
  ?? yolo/e1/eval_outputs/comparison_test.md
  ?? yolo/e1/eval_outputs/e0_test/
  ?? yolo/e1/eval_outputs/e1_test/
  ?? yolo/e1/post_d1_analysis/
  ?? yolo/standard_class_imbalance_control/
  ```

---

## 15. Known Limitations and Unresolved Decisions

1. **Cold-start sensitivity on 82.6%-healthy batches:** With official EQLv2 defaults (`gamma=12, mu=0.8, alpha=4`), consecutive healthy-only batches at the very start of training can transiently push `w_neg` near `6.77e-5` and `w_pos` near `5.0` before the first positive appears. In our Epoch 1–2 smoke test with mosaic (`519` Active+ and `189` Obsolete+ batches/epoch), both classes stabilized smoothly (`ratio_A=0.638`, `ratio_O=0.550`). During the full 150-epoch run, monitor `c2_eqlv2_diagnostics.csv` (especially `ratio_A/O`, `w_pos`, `w_neg` after epoch 140 when `close_mosaic=10` disables mosaic!).
2. **`val/cls_loss` scale:** During training, `val/cls_loss` applies the frozen epoch-end `(w_pos, w_neg)` weights, so its raw numeric value is **not** directly comparable to E1's unweighted `val/cls_loss`. Checkpoint selection (`fitness = 0.1*mAP50 + 0.9*mAP50-95`) is unaffected.
3. **Single-class cumulative gradient ratio:** Because `pos_grad` and `neg_grad` accumulate monotonically over the full run, early-epoch gradients continue to contribute to the denominator in late epochs — this matches the official Tan et al. (CVPR 2021) implementation faithfully.
4. **No unresolved mentor conflicts:** `TBX11K_Journal_Publication_ToDo_List.docx` unambiguously governs C2.

---

## 16. Exact Manual Full-Training Command

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo\standard_class_imbalance_control\c2\train_c2.py --epochs 150 --seed 42
```

Default run directory: `yolo/standard_class_imbalance_control/c2/runs/c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4/`  
Expected wall-clock duration on RTX 4050 Laptop GPU: ~3.9–4.2 hours (~95s/epoch × 150 epochs).

---

## 17. Postponed Unified E1 / C1 / C2 Validation Evaluation (NOT Executed Now)

Per Phase 7, **no** standalone or unified evaluation of E1, C1, or C2 was executed during this task. After C2 full training finishes, a separate task should evaluate all three frozen `best.pt` checkpoints using the **exact same code path** on the canonical **validation split only** (690 images, 195 boxes; 108 Active+, 17 Obsolete+; `imgsz=512`, `conf=0.001` for mAP, identical NMS/IoU and global-head extraction):

- **Checkpoints:**
  - E1: `yolo/runs/e1_yolov8s_150ep_seed42/weights/best.pt`
  - C1: `yolo/standard_class_imbalance_control/c1/runs/c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2/weights/best.pt`
  - C2: `yolo/standard_class_imbalance_control/c2/runs/c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4/weights/best.pt`
- **Detection metrics:** Overall P, R, mAP@50, mAP@50–95; Active AP@50 & AP@50–95; Obsolete AP@50 & AP@50–95.
- **Global classification metrics** (via `capture_neck_features_pre_hook` + `model.global_head`, same preprocessing as `E1DetectionValidator`): Active ROC-AUC & PR-AUC (`average_precision_score`); Obsolete ROC-AUC & PR-AUC.
- **Selection rule:** Validation only; **do not select by EDS**. Report rare-class (Obsolete, n=17 val-positive images) uncertainty and Active/Obsolete trade-offs clearly. Do not touch the test split.
