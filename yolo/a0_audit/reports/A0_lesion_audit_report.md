# A0: Active vs. Obsolete TB Lesion Audit Report

- **Scope:** Training-free, inference-free geometric and split-level audit of `ActiveTuberculosis` (`0`) and `ObsoletePulmonaryTuberculosis` (`1`) bounding-box annotations across the frozen TBX11K splits (`yolo/dataset/`).
- **Source Note:** `TBX11K_Journal_Publication_ToDo_List.docx` was not present in the repository; this audit implements the exact A0 specification provided in the task instructions.

---

## 1. Split-Level Summary & Reconciliation

All `4,599` images (`512×512` PNGs) and `1,211` bounding boxes have `0` missing label files, `0` invalid/zero-area/out-of-bounds boxes, and `0` mismatches against `data_prep/splits/{train,val,test}.csv` image-level labels:

| Split | Images | Healthy (Empty) | Active+ Imgs | Obsolete+ Imgs | Both Imgs | Active Boxes | Obsolete Boxes | Total Boxes | Active Boxes/Img | Obsolete Boxes/Img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 3,219 | 2,660 | 454 | 128 | 23 | 657 | 180 | 837 | 0.2041 (1.45/pos) | 0.0559 (1.41/pos) |
| **Val** | 690 | 570 | 108 | 17 | 5 | 172 | 23 | 195 | 0.2493 (1.59/pos) | 0.0333 (1.35/pos) |
| **Test** *(descriptive)* | 690 | 570 | 98 | 24 | 2 | 143 | 36 | 179 | 0.2072 (1.46/pos) | 0.0522 (1.50/pos) |
| **Total** | **4,599** | **3,800** | **660** | **169** | **30** | **972** | **239** | **1,211** | — | — |

---

## 2. Geometric Statistical Summaries (Valid Boxes)

### Normalized Area $r = (\text{box\_w} \times \text{box\_h}) / (\text{img\_w} \times \text{img\_h})$

| Split | Class | $n$ | Mean | Median | Q1 | Q3 | Min | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | Active | 657 | 0.0652 | 0.0577 | 0.0361 | 0.0843 | 0.0028 | 0.2581 |
| **Train** | Obsolete | 180 | 0.0491 | 0.0390 | 0.0237 | 0.0686 | 0.0026 | 0.1933 |
| **Val** | Active | 172 | 0.0646 | 0.0600 | 0.0380 | 0.0816 | 0.0067 | 0.2654 |
| **Val** | Obsolete | 23 | 0.0614 | 0.0558 | 0.0398 | 0.0805 | 0.0121 | 0.1214 |
| **Test** *(descriptive)* | Active | 143 | 0.0658 | 0.0595 | 0.0348 | 0.0863 | 0.0020 | 0.2244 |
| **Test** *(descriptive)* | Obsolete | 36 | 0.0460 | 0.0470 | 0.0308 | 0.0573 | 0.0029 | 0.1161 |

### Normalized Width, Height, Aspect Ratio ($w/h$), and Center Coordinates (Train & Val)

| Split | Class | Width Med [Q1, Q3] | Height Med [Q1, Q3] | Aspect Ratio Med [Q1, Q3] | Center X Med [Q1, Q3] | Center Y Med [Q1, Q3] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | Active | 0.237 [0.190, 0.276] | 0.242 [0.182, 0.309] | 0.954 [0.817, 1.127] | 0.389 [0.315, 0.709] | 0.297 [0.248, 0.361] |
| **Train** | Obsolete | 0.201 [0.160, 0.250] | 0.197 [0.142, 0.266] | 0.993 [0.844, 1.147] | 0.431 [0.330, 0.705] | 0.277 [0.238, 0.339] |
| **Val** | Active | 0.247 [0.193, 0.281] | 0.236 [0.186, 0.302] | 0.982 [0.837, 1.144] | 0.380 [0.317, 0.711] | 0.293 [0.233, 0.360] |
| **Val** | Obsolete | 0.230 [0.204, 0.245] | 0.245 [0.198, 0.313] | 0.941 [0.762, 1.066] | 0.402 [0.334, 0.713] | 0.284 [0.241, 0.318] |

Full table (including Test and All): [geometric_statistical_summaries.csv](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/a0_audit/outputs/geometric_statistical_summaries.csv).

---

## 3. Small / Medium / Large Lesion Distribution (Pooled Train Terciles)

Pooled **Train** boundaries ($n = 837$ valid boxes, both classes combined):
- **Small / Medium boundary (33.3rd percentile):** `0.038496`
- **Medium / Large boundary (66.7th percentile):** `0.069794`

| Split | Category | Active Count (Share) | Obsolete Count (Share) | Share Diff (Obs − Act) |
| :--- | :--- | :---: | :---: | :---: |
| **Train** | Small (`r <= 0.0385`) | 191 / 657 (29.07%) | 88 / 180 (48.89%) | **+19.82 pp** |
| **Train** | Medium (`0.0385 < r <= 0.0698`) | 230 / 657 (35.01%) | 49 / 180 (27.22%) | -7.79 pp |
| **Train** | Large (`r > 0.0698`) | 236 / 657 (35.92%) | 43 / 180 (23.89%) | -12.03 pp |
| **Val** | Small | 46 / 172 (26.74%) | 6 / 23 (26.09%) | **-0.66 pp** |
| **Val** | Medium | 66 / 172 (38.37%) | 8 / 23 (34.78%) | -3.59 pp |
| **Val** | Large | 60 / 172 (34.88%) | 9 / 23 (39.13%) | +4.25 pp |
| **Test** *(descriptive)* | Small | 41 / 143 (28.67%) | 12 / 36 (33.33%) | +4.66 pp |
| **Test** *(descriptive)* | Medium | 48 / 143 (33.57%) | 19 / 36 (52.78%) | +19.21 pp |
| **Test** *(descriptive)* | Large | 54 / 143 (37.76%) | 5 / 36 (13.89%) | -23.87 pp |

---

## 4. Deterministic Visual Overlays (Train Split)

Selection rule: for each of the 4 groups (`small_active`, `large_active`, `small_obsolete`, `large_obsolete`), compute the group median normalized area on `train` and select the 3 boxes with smallest $|r - \text{median}|$ (ties broken by filename order, then line number). Saved in [overlays/](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/a0_audit/outputs/overlays/) and [overlay_selection.csv](file:///c:/Users/kunwa/Desktop/IEEE%20RESEARCH/yolo/a0_audit/outputs/overlays/overlay_selection.csv):
- **Small Active (median `0.0256`):** `tb0216.png` (`r=0.0256`), `tb0223.png` (`r=0.0256`), `tb0499.png` (`r=0.0254`)
- **Large Active (median `0.0973`):** `tb0108.png` (`r=0.0974`), `tb0287.png` (`r=0.0971`), `tb0537.png` (`r=0.0968`)
- **Small Obsolete (median `0.0225`):** `tb0129.png` (`r=0.0229`), `tb0543.png` (`r=0.0221`), `tb0455.png` (`r=0.0216`)
- **Large Obsolete (median `0.0882`):** `tb0316.png` (`r=0.0882`), `tb0275.png` (`r=0.0896`), `tb0150.png` (`r=0.0908`)

---

## 5. Answers to Audit Questions

1. **Are Obsolete lesions smaller than Active lesions?**
   Yes, in the training split (`n=180` Obsolete vs `n=657` Active): Obsolete lesions have a smaller median normalized area (`0.0390` vs `0.0577`, `-32.5%`) and mean (`0.0491` vs `0.0652`, `-24.6%`), and in descriptive test (`0.0470` vs `0.0595`). In validation (`n=23` Obsolete boxes), the difference is much smaller (median `0.0558` vs `0.0600`, mean `0.0614` vs `0.0646`).
2. **Are their aspect ratios or other geometric characteristics different?**
   Aspect ratios (`w/h`) and spatial locations (`x_center`, `y_center`) are broadly similar across both classes: median aspect ratio is near `1.0` (`0.954` Active vs `0.993` Obsolete on train; `0.982` vs `0.941` on val), and both classes cluster in the upper lung zones (median `y_center` `0.297` vs `0.277` on train; `0.293` vs `0.284` on val). The main geometric difference is scale (both width and height are smaller for Obsolete on train: median width `0.201` vs `0.237`, median height `0.197` vs `0.242`).
3. **Are Obsolete lesions disproportionately represented in the small-lesion category?**
   In **train**, yes: **48.89%** (`88/180`) of Obsolete boxes fall into the Small category (`r <= 0.0385`) compared to **29.07%** (`191/657`) of Active boxes (`+19.82 pp`). However, in **val** (`n=23`), Small shares are nearly identical (`26.09%` Obsolete vs `26.74%` Active).
4. **Are the differences consistent across train and validation?**
   Only **partially**: the strong small-lesion skew seen in train (`48.89%` Small Obsolete, median `0.0390`) is **not** replicated at the same magnitude in validation (`26.09%` Small Obsolete, median `0.0558`), likely due to small-sample variance (`n=23` Obsolete boxes in val).
5. **Evidence regarding a possible P2/high-resolution detection head investigation:**
   **Obsolete lesions are smaller than Active lesions** in the training set (`median r = 0.0390` vs `0.0577`; `48.89%` vs `29.07%` in the pooled-train Small tercile) and overall (`median r = 0.0434` vs `0.0588`; `44.35%` vs `28.60%` Small), though validation (`n=23` Obsolete boxes) shows a much smaller gap (`median r = 0.0558` vs `0.0600`; `26.09%` vs `26.74%` Small). **Explicit caveat:** this audit measures ground-truth annotation size only, not detector performance by lesion size; therefore, it can support but cannot by itself prove a small-lesion detection disadvantage.
