# C2 Manual Training Guide — E1 + EQLv2-Style Gradient Balancing

> **Note:** Do **not** launch full training until you have reviewed `c2_implementation_report.md` and approved execution. Keep the test split untouched throughout.

## 1. Pre-Flight Checklist

From the repository root (`C:\Users\kunwa\Desktop\IEEE RESEARCH`):

1. Verify you are using the project virtual environment:
   `C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe`
2. Ensure no existing run folder collides with the target name:
   `yolo\standard_class_imbalance_control\c2\runs\c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4`
3. (Optional quick check) Re-run syntax & synthetic tests:
   ```powershell
   $env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
   & "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo\standard_class_imbalance_control\c2\test_c2_unit.py
   ```

## 2. Launch Full 150-Epoch C2 Training

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo\standard_class_imbalance_control\c2\train_c2.py --epochs 150 --seed 42
```

- **Expected output directory:** `yolo\standard_class_imbalance_control\c2\runs\c2_yolov8s_150ep_seed42_eqlv2_g12_m0p8_a4\`
- **Expected duration on RTX 4050 Laptop GPU:** ~95 s/epoch (~4 hours for 150 epochs).
- **Configured defaults (all verified against E0/E1 and official EQLv2):**
  - `yolov8s.yaml`, `pretrained=False`, `seed=42`, `deterministic=True`, `amp=True`
  - `epochs=150`, `patience=150`, `batch=4`, `imgsz=512`, `nbs=64`, `workers=2`
  - `AdamW`, `lr0=0.001667`, `lrf=0.01`, `momentum=0.9`, `weight_decay=0.0005`, `close_mosaic=10`
  - `box=7.5`, `cls=0.5`, `dfl=1.5`, `lambda_g=0.1`
  - EQLv2: `gamma=12.0`, `mu=0.8`, `alpha=4.0`, `init_ratio=100.0`, `eps=1e-10`

## 3. What to Monitor During Training

Check these files inside the run directory periodically:

- **`results.csv`** — standard E1-identical columns (`train/box_loss`, `train/cls_loss`, `train/dfl_loss`, `train/global_bce`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `val/*`, `lr/*`).
  - *Note:* `val/cls_loss` reflects EQLv2-weighted BCE at frozen epoch-end weights, so do not compare its raw scale directly to E1's unweighted `val/cls_loss`. Checkpoint selection uses `fitness = 0.1 * mAP50 + 0.9 * mAP50-95`.
- **`c2_eqlv2_diagnostics.csv`** — per-epoch class-specific gradient-balancing telemetry:
  - `pos_batches_A`, `pos_batches_O`: number of batches containing Active / Obsolete boxes.
  - `pos_grad_A/O`, `neg_grad_A/O`: cumulative `float64` weighted absolute gradients.
  - `ratio_A`, `ratio_O`: cumulative `pos_grad / (neg_grad + 1e-10)` (target balance point `mu = 0.8`).
  - `w_pos_A/O`, `w_neg_A/O`: active positive/negative weights applied.
  - **Watch epochs 141–150 (`close_mosaic=10`)** to verify `ratio_O` and `w_neg_O` remain well-behaved once mosaic turns off.
- **`c2_eqlv2_state.json`** — atomic sidecar snapshot of EQLv2 accumulators used for exact `--resume` continuity.
- **Console logs** — `[C2 EQLv2 Ep N]` and `[E1 Val Global Head]` lines each epoch.

## 4. Resume After an Interruption

If training is interrupted (power loss, Ctrl+C, crash), **do not delete `c2_eqlv2_state.json` or `weights/last.pt`**:

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo\standard_class_imbalance_control\c2\train_c2.py --epochs 150 --seed 42 --resume
```

Verify in the console output that `[C2 EQLv2 Resume] Restored state from ...` prints the exact `total_steps`, `last_epoch`, `r`, `w_pos`, and `w_neg` from the last completed epoch before Epoch `N+1` starts.

## 5. After Training Completes

Verify the run folder contains:
- `weights/best.pt` and `weights/last.pt`
- `results.csv` (150 rows + header)
- `c2_eqlv2_diagnostics.csv` (150 rows + header)
- `c2_eqlv2_state.json` (`last_saved_epoch: 150`)
- `val_global_head_predictions.csv` (final validation epoch)
- `args.yaml` and `experiment_metadata.json` (`test_split_accessed: false`)

Then stop and issue the **separate unified validation evaluation prompt** for **E1 vs C1 vs C2**. Do not evaluate on the test split.
