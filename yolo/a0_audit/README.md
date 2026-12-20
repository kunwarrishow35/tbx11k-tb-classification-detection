# A0: Active vs. Obsolete TB Lesion Audit (`yolo/a0_audit/`)

Training-free, inference-free geometric and split-level audit of `ActiveTuberculosis` (`0`) and `ObsoletePulmonaryTuberculosis` (`1`) annotations across the frozen TBX11K splits.

## Structure
- `audit_a0.py` — reproducible audit script (reads `yolo/dataset/dataset.yaml`, `yolo/dataset/{images,labels}/{train,val,test}`, and cross-checks `data_prep/splits/{train,val,test}.csv`).
- `outputs/{train,val,test}/` — per-split detailed box CSVs (`*_boxes_detailed.csv`) and split summary CSVs (`*_split_summary.csv`).
- `outputs/all_splits_summary.csv`, `outputs/tercile_boundaries.json`, `outputs/geometric_statistical_summaries.csv`, `outputs/lesion_size_distribution.csv`.
- `outputs/figures/` — area histograms, geometric boxplots, and size-category proportion bar charts.
- `outputs/overlays/` — 12 deterministic median-nearest training overlays (`small_active`, `large_active`, `small_obsolete`, `large_obsolete`) + `overlay_selection.csv`.
- `reports/A0_lesion_audit_report.md` — full findings and answers to audit questions.

## Run Command
```powershell
& "C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe" yolo/a0_audit/audit_a0.py
```
