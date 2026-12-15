# E2 Implementation Report — Global-Local Evidence Consistency Learning

1. **Files inspected:**
   - Mentor documents: `TBX11K_Next_Steps_ToDo_Checklist.docx` (Sections A and C). `YOLO_Test_Set_Comparison.pdf` was **not found** in the repository (reported missing).
   - E0: `yolo/train_e0.py`, `yolo/E0_LOCKED.md`, `yolo/runs/e0_yolov8s_150ep_seed42/args.yaml`.
   - E1: `yolo/e1/train_e1.py`, `yolo/e1/e1_global_head.py`, `yolo/runs/e1_yolov8s_150ep_seed42/args.yaml`, `yolo/runs/e1_yolov8s_150ep_seed42/results.csv`.
   - D1: `yolo/e1/diag_d1_noisyor.py`, `yolo/e1/d1_outputs/d1_k_selection.json`, `yolo/e1/d1_outputs/d1_report.md`.
   - Installed Ultralytics (`8.4.189`): `v8DetectionLoss.__call__`, `v8DetectionLoss.loss`, `v8DetectionLoss.get_assigned_targets_and_loss`, `BaseTrainer._do_train`.
2. **Files created (only under `yolo/e2/`):**
   - `yolo/e2/e2_consistency.py`
   - `yolo/e2/train_e2.py`
   - `yolo/e2/test_e2_unit.py`
   - `yolo/e2/e2_implementation_report.md`
   - `yolo/e2/e2_manual_training_guide.md`
3. **Mentor checklist Sections A and C requirements:**
   - Section A: Use validation only (test split untouched); keep E0/E1 data split, image size (`512`), optimizer (`AdamW`), `lr0` (`0.001667`), `lrf` (`0.01`), augmentation, batch size (`4`), 150-epoch schedule, seed (`42`), and checkpoint selection rule unchanged; keep `lambda_G` fixed at `0.1`; train E2 as a fresh run from scratch.
   - Section C: `E2 = E1 + top-K Noisy-OR (K=5) + Bernoulli JS consistency`; `L_E2 = L_YOLO + lambda_G * L_global + lambda_E(t) * L_EC`; `L_EC = sum_{k in {A,O}} JS(Bern(p_k) || Bern(q_k))`; `lambda_E(t) = lambda_E_final * min(1, t / 15)`; sweep `lambda_E in {0.01, 0.05, 0.10}` at seed `42`.
4. **E1 integration details:**
   - `E2DetectionLoss` subclasses `E1DetectionLoss` (`yolo/e1/e1_global_head.py`), reading `_e1_pooled_feat` before calling `super().loss(preds, batch)` so E1 detection and global BCE remain completely untouched.
   - `E2DetectionTrainer` subclasses `E1DetectionTrainer` (inheriting `get_model()` and `save_model()` pre-hook clearing).
   - `E2DetectionValidator` subclasses `E1DetectionValidator` so `val/ec_raw`, `val/lambda_e_t`, and `val/ec_weighted` are logged alongside `val/global_bce`.
5. **Actual initialization policy & reproduction:**
   - Fresh training from scratch (`MODEL_ARCH = "yolov8s.yaml"`, `PRETRAINED = False`, `SEED = 42`, `DETERMINISTIC = True`), no pretrained weights, no E0/E1 checkpoint loading. `model.global_head = nn.Linear(896, 2)` is initialized inside `torch.random.fork_rng()` via `E1DetectionTrainer.get_model()` so the detector RNG stream matches E0/E1.
6. **Verified `lambda_G`:** `0.1` (verified in `yolo/e1/e1_global_head.py` line 59 and `yolo/e1/train_e1.py` line 204). `train_e2.py` enforces `--lambda-g == 0.1`.
7. **Selected `K` and D1 source record:** `K = 5` (verified in `yolo/e1/d1_outputs/d1_k_selection.json`, Macro AP `0.587836`, Obsolete AP `0.266549`).
8. **Actual tensor names and dimensions:**
   - Global pooled neck feature: `detect_mod._e1_pooled_feat`, shape `(B, 896)` (`GAP(P3=128, P4=256, P5=512)`).
   - Global logits / probabilities: `model.global_head(pooled.float())` -> `p`, shape `(B, 2)`.
   - Local raw detector class logits: `preds_dict = self.parse_output(preds); preds_dict["scores"]`, shape `(B, 2, 5376)` (`5376 = 64^2 + 32^2 + 16^2` anchors for `512x512`).
9. **Class mapping:** `0: ActiveTuberculosis`, `1: ObsoletePulmonaryTuberculosis` (aligned in both `preds_dict["scores"][:, c, :]` and `global_head[:, c]`).
10. **Raw pre-NMS / pre-threshold probability extraction point:** `torch.sigmoid(preds_dict["scores"].float())` inside `E2DetectionLoss.loss()` — extracted from the exact `preds` dict passed into `v8DetectionLoss.loss()`, before any NMS or confidence thresholding.
11. **Gradient-flow explanation:** No `.detach()` is applied to `preds_dict["scores"]` or `pooled`. Gradients from `L_EC` flow backward through `q` -> `log1p(-topk)` -> `topk` -> `sigmoid` -> `Detect.cv3` (class head), neck, and backbone, and simultaneously through `p` -> `sigmoid` -> `global_head` -> `pooled` -> neck and backbone.
12. **Complete loss formulation:**
    `total_loss = det_loss + (lambda_G * ramp_G(t) * bce_loss * B) + (lambda_E(t) * raw_ec * B)`
    where `ramp_G(t) = min(1.0, t / 3.0)` (E1 unchanged), `lambda_E(t) = lambda_E_final * min(1.0, t / 15.0)`, and `t` is the zero-indexed epoch (`t = 0` at epoch 1, `t = 15` at epoch 16).
13. **Exact BCE and JS reductions:**
    - E1 BCE (`F.binary_cross_entropy_with_logits(logits.float(), targets)`): default `reduction='mean'`, averaging over both batch `B` and the 2 classes (`1/(2B) sum_{b,k} BCE_bk`). Multiplying by `B` yields `0.5 * sum_{b,k} BCE_bk`.
    - E2 JS (`bernoulli_js_consistency_loss`): sums over the 2 classes (`sum_{k in {A,O}} JS_bk`) and averages over batch `B` (`1/B sum_b sum_{k in {A,O}} JS_bk`). Multiplying by `B` yields `sum_{b,k} JS_bk`.
14. **Numerical scaling factor relative to E1 BCE (explicitly approved):** JS is summed over the two classes; E1's BCE is averaged, so the JS term is 2× on a per-class scale. No silent factor of 0.5 was introduced and `lambda_E` (`{0.01, 0.05, 0.10}`) is kept unchanged.
15. **`p`/`q` gradient decision:** Symmetric JS gradients flow through **both `p` and `q`** (neither is detached), while E1's global BCE remains unchanged.
16. **Experiment commands:** See `yolo/e2/e2_manual_training_guide.md` (`E2-A`: `0.01`, `E2-B`: `0.05`, `E2-C`: `0.10`, seed `42`, `150` epochs).
17. **Tests performed and results:**
    - Synthetic JS (Test A), Synthetic Noisy-OR (Test B), Gradient Flow on `L_EC` alone (Test C): **ALL PASS** (`unit_exit=0`).
    - 1-epoch parity smoke test (`_smoke_e2_parity`, `--lambda-e 0`): **PASS** — exact `0.000%` difference vs E1 Epoch 1 across `train/box_loss=2.48593`, `train/cls_loss=6.65839`, `train/dfl_loss=2.61487`, `train/global_bce=0.72241`, and val losses/mAP.
    - 2-epoch consistency smoke test (`_smoke_e2_consistency`, `--lambda-e 0.10`): **PASS** — Epoch 1 `train/ec_raw=0.38386`, `train/ec_weighted=0`; Epoch 2 `train/ec_raw=0.08303`, `train/lambda_e_t=0.00667`, `train/ec_weighted=0.00055`; no NaN/Inf.
    - Fresh-process checkpoint load without E2 imports & `--resume` (`_smoke_e2_resume`): **PASS** — loaded `best.pt` cleanly without importing `yolo/e2/` and resumed from Epoch 1 to Epoch 2 with `val/ec_raw=0.41642 -> 0.47147` and `val/ec_weighted=0 -> 0.00314`.
18. **SHA-256 integrity-check results:**
    - All 5 E0 locked files (`yolo/train_e0.py`, `e0_yolov8s_150ep_seed42/{args.yaml, results.csv, weights/best.pt, weights/last.pt}`): **PASS** vs `yolo/E0_LOCKED.md`.
    - All 6 E1 files in `yolo/e1/post_d1_analysis/protected_file_hash_manifest.json` (`e1_global_head.py`, `diag_d1_noisyor.py`, `e1_yolov8s_150ep_seed42/{args.yaml, results.csv, weights/best.pt, weights/last.pt}`): **PASS** vs post-D1 manifest. (`train_e1.py`, `eval_e1.py`, and `d1_outputs/` have no pre-existing baseline hash.)
19. **Unresolved issues:** None.
20. **Conflicts with mentor checklist or comparison PDF:**
    - `YOLO_Test_Set_Comparison.pdf` is missing from the repository.
    - No conflict with `TBX11K_Next_Steps_ToDo_Checklist.docx` Sections A and C.
21. **NOTE:** None.
