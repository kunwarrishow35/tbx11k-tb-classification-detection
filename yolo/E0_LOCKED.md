# E0 Frozen Baseline Specification (`yolo/runs/e0_yolov8s_150ep_seed42/`)

- **Purpose:** Immutable E0 reference for E1 development. Do not edit `train_e0.py` or this run folder.
- **Created:** `2026-12-13T13:29:00+05:30`
- **Trainer Script:** `yolo/train_e0.py`
- **Run Folder:** `yolo/runs/e0_yolov8s_150ep_seed42/`

---

## 1. Architecture & Input Configuration
- **Model YAML:** `yolov8s.yaml` (from `yolo/train_e0.py` `MODEL_ARCH = "yolov8s.yaml"` and `args.yaml` `model: yolov8s.yaml`)
- **Pretrained Flag:** `false` (`PRETRAINED = False` in `yolo/train_e0.py`; `pretrained: false` in `args.yaml`; strictly random initialization from scratch)
- **Number of Classes (`nc`):** `2` (`0: ActiveTuberculosis`, `1: ObsoletePulmonaryTuberculosis`, from `experiment_metadata.json` `dataset.classes` and `yolo/dataset/dataset.yaml`)
- **Input Image Size (`imgsz`):** `512`
- **Batch Size (`batch`):** `4`
- **Total Parameters:** `11,136,374` (from `experiment_metadata.json`)

---

## 2. Optimization & Schedule (`args.yaml`)
- **Optimizer:** `AdamW`
- **Initial Learning Rate (`lr0`):** `0.001667`
- **Final Learning Rate Factor (`lrf`):** `0.01`
- **Momentum (`momentum`):** `0.9`
- **Weight Decay (`weight_decay`):** `0.0005`
- **Warmup Epochs (`warmup_epochs`):** `3.0`
- **Warmup Momentum (`warmup_momentum`):** `0.8`
- **Warmup Bias LR (`warmup_bias_lr`):** `0.0`
- **Cosine LR (`cos_lr`):** `false`
- **Close Mosaic (`close_mosaic`):** `10`
- **Epochs (`epochs`):** `150`
- **Patience (`patience`):** `150`
- **Seed (`seed`):** `42` (`deterministic: true`)
- **Workers (`workers`):** `2`
- **Nominal Batch Size (`nbs`):** `64`
- **AMP (`amp`):** `true`
- **Loss Gains:** `box: 7.5`, `cls: 0.5`, `dfl: 1.5`

---

## 3. Augmentation Parameters (`args.yaml`)
- **hsv_h:** `0.015`
- **hsv_s:** `0.7`
- **hsv_v:** `0.4`
- **degrees:** `0.0`
- **translate:** `0.1`
- **scale:** `0.5`
- **shear:** `0.0`
- **perspective:** `0.0`
- **flipud:** `0.0`
- **fliplr:** `0.5`
- **bgr:** `0.0`
- **mosaic:** `1.0`
- **mixup:** `0.0`
- **cutmix:** `0.0`
- **copy_paste:** `0.0`
- **copy_paste_mode:** `flip`
- **auto_augment:** `randaugment`
- **erasing:** `0.4`

> **Note:** Ultralytics' built-in `Albumentations` transforms (`Blur(p=0.01)`, `MedianBlur(p=0.01)`, `ToGray(p=0.01)`, `CLAHE(p=0.01)`) are applied automatically during training at `p = 0.01` and are not configurable through `args.yaml`.

---

## 4. Dataset & Pre-Flight Audit (`experiment_metadata.json`)
- **Data YAML Path:** `C:\Users\kunwa\Desktop\IEEE RESEARCH\yolo\dataset\dataset.yaml`
- **Train Split:** `3,219` images (`3,219` label files; `2,660` empty healthy; `837` boxes: `657` Active, `180` Obsolete; `0` invalid boxes)
- **Validation Split:** `690` images (`690` label files; `570` empty healthy; `195` boxes: `172` Active, `23` Obsolete; `0` invalid boxes)
- **Test Split:** `690` images (`690` label files; `570` empty healthy; `179` boxes: `143` Active, `36` Obsolete; `0` invalid boxes)

---

## 5. Checkpoint Rule & Validation Result (`results.csv`)
- **Checkpoint Selection Rule:** `weights/best.pt` is chosen by `fitness = 0.1 * mAP50 + 0.9 * mAP50-95` on the validation split.
- **Best Epoch:** `134` (out of `150` completed epochs)
- **Validation Precision (`metrics/precision(B)`):** `0.84411`
- **Validation Recall (`metrics/recall(B)`):** `0.31105`
- **Validation mAP@50 (`metrics/mAP50(B)`):** `0.39840` (`0.3984`)
- **Validation mAP@50-95 (`metrics/mAP50-95(B)`):** `0.19198`
- **Validation Fitness:** `0.212622`

---

## 6. Software Environment (`experiment_metadata.json`)
- **Ultralytics:** `8.4.189`
- **PyTorch:** `2.14.1+cu130` (CUDA `13.0`)
- **Python:** `3.11.15 (main, Mar 10 2026, 18:12:25) [MSC v.1944 64 bit (AMD64)]`

---

## 7. SHA-256 File Checksums
- `yolo/train_e0.py`: `9df5997a6c8a5d48449a94e3fda3d510c0317f0de12b543cef8fdda4173915e3`
- `yolo/runs/e0_yolov8s_150ep_seed42/args.yaml`: `a28d50e9aebe6e9d19bd938fab0c867ec6a4071571e8c75fd7a85f783495dd87`
- `yolo/runs/e0_yolov8s_150ep_seed42/results.csv`: `26628e921fd432a612b330a5f83d761bd21425fcdda3a5e6aae58c5a0b0569e4`
- `yolo/runs/e0_yolov8s_150ep_seed42/weights/best.pt`: `35b9be2731ce6fb3f347375c326668435a2c11c7e74af6985fbe103bbb357ba0`
- `yolo/runs/e0_yolov8s_150ep_seed42/weights/last.pt`: `d44ae7d1327b438122143f3a0d35e29fa7724590295d88f3b6efa93baa815e45`

---

## 8. Rules for E1
1. E1 must keep all of the above (dataset splits, input resolution, from-scratch initialization, optimizer, learning rate schedule, augmentations, epochs, patience, and seed) identical except for the added global classification head and its BCE loss.
2. The E1 training script must be created as a new file (never modify `yolo/train_e0.py`).
3. E0 (`e0_yolov8s_150ep_seed42`, seed 42) remains the fixed comparison baseline.
4. The test set must not be used for any design, hyperparameter, checkpoint, or threshold choice.
