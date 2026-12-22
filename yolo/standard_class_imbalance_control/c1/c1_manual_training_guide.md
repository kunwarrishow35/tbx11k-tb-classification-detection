# C1 Manual Training & Validation Guide (`yolo/standard_class_imbalance_control/c1/train_c1.py`)

> **WARNING:** Do **NOT** access or evaluate on the `test` split until all model/hyperparameter decisions are frozen on validation.

---

## 1. Exact Manual Training Command (PowerShell)

Estimated runtime: **~2.2–2.3 hours** on the NVIDIA GeForce RTX 4050 Laptop GPU (based on E1's `132.8 min` and E2's `134.5–135.3 min` 150-epoch runtimes; not a measured full C1 result).

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/standard_class_imbalance_control/c1/train_c1.py --epochs 150 --seed 42 --lambda-g 0.1 --beta 0.999 --gamma 2.0
```

- **Expected output directory:** `yolo/standard_class_imbalance_control/c1/runs/c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2/`
- **Logs written:** `results.csv`, `c1_class_loss_log.csv` (per-epoch `w_active`, `w_obsolete`, `mean_focal_bce_active`, `mean_focal_bce_obsolete`), `experiment_metadata.json`, `weights/best.pt`, `weights/last.pt`.

### Resume Command (if interrupted)

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/standard_class_imbalance_control/c1/train_c1.py --epochs 150 --seed 42 --lambda-g 0.1 --beta 0.999 --gamma 2.0 --resume
```

---

## 2. Validation-Only Evaluation Command (Do NOT Run Until Training Finishes)

Reuses `D1RawScoreValidator` from `yolo/e1/diag_d1_noisyor.py` (same FP32 validation code path used by `yolo/e2/eval_e2_val.py`) on `split="val"` **only** — evaluates `weights/best.pt` and prints detection `mAP@50`, `mAP@50-95`, per-class `AP@50` / `AP@50-95`, and global-head Active/Obsolete `PR-AUC` (`AP`), `ROC-AUC`, and `Macro PR-AUC` (`EDS` is not a C1 selection metric):

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" -c "
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'yolo/e1')
from diag_d1_noisyor import D1RawScoreValidator, compute_ranking_metrics, verify_model_class_mapping
from ultralytics import YOLO

ckpt = Path('yolo/standard_class_imbalance_control/c1/runs/c1_yolov8s_150ep_seed42_cbfocal_b0p999_g2/weights/best.pt')
data_yaml = Path('yolo/dataset/dataset.yaml')
ym = YOLO(str(ckpt))
verify_model_class_mapping(ym.names)
v = D1RawScoreValidator(args=dict(model=str(ckpt), data=str(data_yaml), split='val', imgsz=512, batch=4, conf=0.001, iou=0.70, device='0', half=False, plots=False, save=False, verbose=False))
v(model=str(ckpt))
bm = v.metrics.box
recs = v._d1_anchor_records
ya = np.array([r['target_A'] for r in recs], dtype=np.int32)
yo = np.array([r['target_O'] for r in recs], dtype=np.int32)
pa = np.array([r['p_A'] for r in recs], dtype=np.float64)
po = np.array([r['p_O'] for r in recs], dtype=np.float64)
gm = compute_ranking_metrics(ya, yo, pa, po)
out = {'detection': {'map50': float(bm.map50), 'map50_95': float(bm.map), 'active_ap50': float(bm.ap50[0]), 'active_ap50_95': float(bm.maps[0]), 'obsolete_ap50': float(bm.ap50[1]), 'obsolete_ap50_95': float(bm.maps[1])}, 'global_head': gm}
out_p = Path('yolo/standard_class_imbalance_control/c1/c1_val_evaluation.json')
out_p.write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
"
```
