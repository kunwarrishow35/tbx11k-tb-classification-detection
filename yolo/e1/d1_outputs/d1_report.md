# D1 Diagnostic Report — Top-K Noisy-OR on Frozen E1 (Validation Only)

- **Checkpoint:** `C:\Users\kunwa\Desktop\IEEE RESEARCH\yolo\runs\e1_yolov8s_150ep_seed42\weights\best.pt`
- **Split:** `val` (690 images: 108 Active+, 17 Obsolete+)
- **Score source:** Raw pre-threshold, pre-NMS anchor-level scores (`5376` anchors/class, FP32)
- **Selected K:** `K = 5` — Selected K=5 via highest validation Macro AP (0.587836 vs runner-up K=1: 0.586151).

| Method | Active ROC-AUC | Active AP | Obsolete ROC-AUC | Obsolete AP | Macro AP | EDS | EDS (Active) | EDS (Obsolete) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy-OR K=1 | 0.987607 | 0.911960 | 0.938554 | 0.260342 | 0.586151 | 0.083376 | 0.086244 | 0.080508 |
| Noisy-OR K=3 | 0.987718 | 0.910142 | 0.937243 | 0.261065 | 0.585603 | 0.047947 | 0.036328 | 0.059566 |
| Noisy-OR K=5 | 0.987766 | 0.909122 | 0.938117 | 0.266549 | 0.587836 | 0.037399 | 0.026600 | 0.048197 |
| E1 Global Head | 0.990438 | 0.911100 | 0.930251 | 0.304887 | 0.607994 | N/A | N/A | N/A |

## p_O vs q_O Inspection (K = 5)

- **Obsolete-Positive (n=17):** `p_O` mean=0.5535 (median=0.4979, range=[0.1498, 0.8709]); `q_O` mean=0.3353 (median=0.3351, range=[0.1915, 0.4926]).
- **Obsolete-Negative (n=673):** `p_O` mean=0.0839 (median=0.0042, range=[0.0005, 0.9342]); `q_O` mean=0.0479 (median=0.0004, range=[0.0000, 0.4932]).
- **Pearson r(p_O, q_O):** `0.8767`
