**Validation split only, seed 42, single run; E0 = 150-epoch baseline, E1 = E0 + global head (lambda_G = 0.1).**

| Metric | E0 (derived from boxes) | E1 (derived from boxes) | E1 (global head) | E1 head minus E0 derived (or E1 - E0 det) |
| :--- | :---: | :---: | :---: | :---: |
| Det mAP@50 (Overall) | 0.3992 | 0.3948 | — | -0.0044 |
| Det mAP@50-95 (Overall) | 0.1927 | 0.1973 | — | +0.0047 |
| Det AP@50 (Active) | 0.6444 | 0.6667 | — | +0.0223 |
| Det AP@50-95 (Active) | 0.3100 | 0.3390 | — | +0.0291 |
| Det AP@50 (Obsolete) | 0.1541 | 0.1230 | — | -0.0311 |
| Det AP@50-95 (Obsolete) | 0.0754 | 0.0556 | — | -0.0198 |
| Box Active P @ tau | 0.7273 | 0.7267 | — | -0.0006 |
| Box Active R @ tau | 0.6047 | 0.6337 | — | +0.0291 |
| Box Active F1 @ tau | 0.6603 | 0.6770 | — | +0.0167 |
| Box Obsolete P @ tau | 0.0000 | 0.0000 | — | +0.0000 |
| Box Obsolete R @ tau | 0.0000 | 0.0000 | — | +0.0000 |
| Box Obsolete F1 @ tau | 0.0000 | 0.0000 | — | +0.0000 |
| Box Macro P @ tau | 0.3636 | 0.3633 | — | -0.0003 |
| Box Macro R @ tau | 0.3023 | 0.3169 | — | +0.0145 |
| Box Macro F1 @ tau | 0.3302 | 0.3385 | — | +0.0084 |
| Image Active ROC-AUC | 0.9870 | 0.9875 | 0.9904 | +0.0035 |
| Image Active PR-AUC | 0.8956 | 0.9118 | 0.9111 | +0.0155 |
| Image Active P | 0.8559 | 0.8455 | 0.8770 | +0.0211 |
| Image Active R | 0.9352 | 0.9630 | 0.9907 | +0.0556 |
| Image Active F1 | 0.8938 | 0.9004 | 0.9304 | +0.0366 |
| Image Obsolete ROC-AUC | 0.9254 | 0.9223 | 0.9303 | +0.0049 |
| Image Obsolete PR-AUC | 0.1483 | 0.1807 | 0.3049 | +0.1566 |
| Image Obsolete P | 0.1447 | 0.2051 | 0.4000 | +0.2553 |
| Image Obsolete R | 0.6471 | 0.4706 | 0.3529 | -0.2941 |
| Image Obsolete F1 | 0.2366 | 0.2857 | 0.3750 | +0.1384 |
| Image Any-TB ROC-AUC | 0.9975 | 0.9982 | 0.9995 | +0.0019 |
| Image Any-TB PR-AUC | 0.9894 | 0.9916 | 0.9974 | +0.0080 |
| Image Any-TB P | 0.9576 | 0.9431 | 0.9835 | +0.0258 |
| Image Any-TB R | 0.9417 | 0.9667 | 0.9917 | +0.0500 |
| Image Any-TB F1 | 0.9496 | 0.9547 | 0.9876 | +0.0380 |

*Footnote — Box-level tau:* E0 = `0.27`, E1 = `0.29`. *Image-level thresholds (Active / Obsolete / Any-TB):* E0 derived = `0.07 / 0.01 / 0.07`; E1 derived = `0.04 / 0.02 / 0.04`; E1 global head = `0.19 / 0.75 / 0.41`.
