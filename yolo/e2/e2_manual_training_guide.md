# E2 Manual Training Guide (`yolo/e2/train_e2.py`)

> **WARNING:** Do **NOT** touch or evaluate on the `test` split until all E2 (`lambda_E`) and subsequent model/hyperparameter choices are frozen on validation.

---

## 1. Fixed Settings & Duration Estimate
- **Python executable:** `C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe`
- **Verified E1 `lambda_G`:** `0.1`
- **Selected D1 `K`:** `5`
- **Consistency ramp:** `lambda_E(t) = lambda_E_final * min(1, t / 15)` (`t` zero-indexed)
- **Schedule / Seed:** `150` epochs, `seed = 42`
- **Estimated runtime per 150-epoch run:** **~2.21 hours (~133 minutes)** per run (estimate derived from E1's recorded 150-epoch runtime of `7,967.57 s` in `yolo/runs/e1_yolov8s_150ep_seed42/results.csv` on the NVIDIA GeForce RTX 4050 Laptop GPU; not a measured E2 full-run result). Run the three experiments **sequentially** (not in parallel, 6 GB VRAM).

---

## 2. Exact Manual Training Commands (Run Sequentially in PowerShell)

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"

# E2-A: lambda_E = 0.01
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/e2/train_e2.py --lambda-e 0.01 --epochs 150 --seed 42 --lambda-g 0.1 --k 5 --ramp-epochs 15

# E2-B: lambda_E = 0.05
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/e2/train_e2.py --lambda-e 0.05 --epochs 150 --seed 42 --lambda-g 0.1 --k 5 --ramp-epochs 15

# E2-C: lambda_E = 0.10
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/e2/train_e2.py --lambda-e 0.10 --epochs 150 --seed 42 --lambda-g 0.1 --k 5 --ramp-epochs 15
```

### Expected Output Directories
- E2-A: `yolo/runs/e2_yolov8s_150ep_seed42_le0p01/`
- E2-B: `yolo/runs/e2_yolov8s_150ep_seed42_le0p05/`
- E2-C: `yolo/runs/e2_yolov8s_150ep_seed42_le0p10/`

---

## 3. Resuming an Interrupted Run

If a run is interrupted before completing 150 epochs, pass `--resume` with the same flags:

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/e2/train_e2.py --lambda-e 0.05 --epochs 150 --seed 42 --lambda-g 0.1 --k 5 --ramp-epochs 15 --resume
```

---

## 4. Validation-Only Comparison & Selecting `lambda_E`

After all three runs finish, evaluate **on the validation split only** (`split="val"`) and select `lambda_E` using the mentor checklist's priority order:
1. **`mAP@50-95`:** Must not materially deteriorate relative to E1 (`0.1973` on `val`).
2. **`Obsolete AP@50` / `AP@50-95`:** Prefer clear improvement or preservation over E1 (`0.1230` / `0.0556`).
3. **`Active AP@50`:** Avoid substantial loss relative to E1 (`0.6667`).
4. **Global-head `Macro PR-AUC` (`Macro AP`):** Should improve or remain competitive (`0.6080` on `val`).
5. **`EDS`:** Supporting agreement metric; should decrease relative to D1 (`0.0374` at `K=5`).

If `EDS` decreases while detection AP and rare-class PR-AUC worsen, choose the smaller `lambda_E` rather than proceeding to PDAR. Freeze the selected `lambda_E` before any next step.
