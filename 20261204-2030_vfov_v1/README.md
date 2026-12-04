# 20261204-2030_vfov_v1 — 垂直视野实验版 (VFOV V1)

3072x1166 canvas, vertical FOV 100.03 deg (half 50.02 deg), focal 488.924 px, 8.5333 px/deg.

Rows 199..966 of this canvas are the 3072x768 delivered canvas (same vertical mapping, same focal); rows 0..198 and 967..1165 are the extra +199/+199 rows that buy the wider vertical FOV.

## Provenance

- geometry: `avm_build.py geom --calib Calibration/2027-12-4_1_1840` (current `src/geom.py`, fold-safe)
- weights: DP seam solved on gain-applied one-hot panoramas (`src/seam.solve_seam`, lam 0.05, kappa 0.05, corridor 96, N=32) synthesised with the delivered recipe `seam_core.synthesize_weights` (hard split + 32 px feather; |V|>=3 -> smallest field angle)
- gain: copied verbatim from `avm_pipeline/20261204-1755_final_v1/gain.json`, NOT re-estimated

## Self-check

| item | value |
|---|---|
| max abs(sum w - 1) | 0 |
| holes (sum < 1-1e-4) | 0 |
| weight>1e-6 on map<0 | 0 |
| negative / >1 weights | 0 / 0 |
| coverage | 1.000000 |
| band05_ratio | 0.03763 |
| valid cameras (upper/lower half mean) | 2.107 / 2.048 |
| theta_c max (deg) | [97.579, 97.304, 97.114, 97.49] |
| fold angle (deg) | [108.593, 143.239, 143.239, 121.212] |

Runtime gate (|sum-1|<=1e-4, holes 0, no weight on map<0, 0<=w<=1): **PASS**.

`verify: []` — no external verification claimed for this experimental run.
