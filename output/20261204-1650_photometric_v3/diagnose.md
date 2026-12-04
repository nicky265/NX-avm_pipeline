# photometric v3 diagnosis — pair (1,0), audit-1840

## Why the old residual was 0.22–0.53

The far/parallax mask was **not working**:

- `estimate_block_disparity()` computed a block texture test on **linear luma in [0,1]** with `std > 2.0`. That threshold can never be true; `texture` was false for every block.
- For every unestimated block the function returned `0.0`, and the fitter treated `disparity <= 1` as "far". Thus **every** band pixel, including near-field and occlusion pixels, entered the fit.
- Measured on (1,0): band = 195,811 px, "far" = 195,811 px, disparity median = 0 — the mask selected the whole band.

This explains the 0.22–0.53 log residuals: the solver was asked to explain near-field parallax and occlusion as a smooth gain field.

## Fix and corrected measurement

Fixed in `src/photometric.py`: texture threshold is now `std > 0.01` on linear luma, and unestimated blocks return `NaN` (not 0), so `NaN <= 1` is false. Result on the same (1,0) ±8° band / audit-1840 frame:

- band 195,811 px; **far 21,250 px**; 300 random far pixels sampled.
- Raw log(Y1/Y0): p5/p50/p95 = **-0.4208 / -0.1581 / +0.1839**.
- After `gain.json` (multiplier 0.9711 / 0.8509): p5/p50/p95 = **-0.2888 / -0.0260 / +0.3160**.
- Low-gradient (grad ≤ p75=0.0414), gain-corrected: p50 = **-0.0252**.
- MAD of gain-corrected log ratio: **0.139** (target ≤0.05; still not met).
- Radial trend (corrected log ratio, normalized r): cam1 0.25–0.5 → -0.187 (n=40), 0.5–0.75 → +0.013 (n=260); cam0 0.25–0.5 → +0.313 (n=6), 0.5–0.75 → -0.033 (n=294). No clean monotonic vignette curve; spread is local.

The raw -0.158 is mostly the known global gain step (1.14×); after gain it is -0.026. **Coordinates, ROI and channel order are therefore not systematically wrong.** The remaining spread (±0.3 log, MAD 0.139) is local parallax/occlusion plus real vignetting, not a coordinate bug.

Scatter: `diagnose_scatter.png`. Per-pixel table: `diagnose_pixels.csv`.

## Model attempt and band_step

A 5×5 block-median field (128×128 blocks, `lsqr`, smooth/gauge) was tried on the corrected mask. It was unstable (field range 0.238–2.88, outside the required 0.5–2.0), audit M1* 6.63 vs 6.07 gain-only, M3 29.17 vs 28.08. The 4×4 refit on the corrected mask did not improve either (audit M1* 6.496, M3 29.818 vs gain-only 6.074/28.084).

`band_step` (8-bit luma difference between the two cameras inside ±32 px of the seam, audit-1840, same pixels for both rows):

| seam | baseline gain.json p50 / p90 | v3 field p50 / p90 | p90 improvement |
|---|---:|---:|---:|
| (1,0) | 9.26 / 81.95 | 9.51 / 85.26 | -4.0% |
| (2,1) | 17.36 / 73.10 | 9.50 / 81.65 | -11.7% |

The (2,1) median improves (17.36→9.50) but its p90 gets worse; (1,0) is slightly worse. **Gate (p90 ≥40% better) fails on both seams.** No acceptable solution was found with the tested field families on this data; the remaining error is dominated by near-field/occlusion and per-dataset exposure, not by a smooth field.

## A/B images

- `ab_seam10_4x.png` — (1,0) desktop seam, baseline (left) vs v3 (right), 4× nearest.
- `ab_seam21_4x.png` — (2,1) door seam, baseline (left) vs v3 (right), 4× nearest.

## Verdict

Diagnosis succeeded (far-mask defect found and fixed), but the photometric calibration does **not** meet the physical gates. `field.bin` in this run is diagnostic only; do not enable it. Keep `gain.json` as the runtime fallback. The required `band_step` p90 improvement and `overlap_ratio` MAD ≤0.05 were not achieved; reporting no feasible smooth-field solution rather than forcing one.
