# 20261208-1905_motionreal_v1 — real-motion baseline (reproduce)

All commands run from this directory. Inputs are read-only; nothing outside this
directory is written. Total output ≈ 7 MB.

## 0. Env

python3 with cv2 4.6.0, numpy 1.26, scipy 1.11, matplotlib 3.6 (Agg). 4 cores, no GPU.

## 1. Full reproduction (≈ 11 min on 4 cores)

```bash
cd /home/a1/hik-4/avm_pipeline/output/20261208-1905_motionreal_v1

# 1) global rig motion  ->  ..._motion.npy            (~20 s)
python3 mr_analyze.py p1
# 2) empirical seam detection (negative result) -> ..._detect_seams.csv  (~15 s)
python3 mr_analyze.py p2
# 3) per-seam band metrics -> ..._seam_meas.npy       (~3 min)
python3 mr_analyze.py p3
# 4) full self-similarity profiles (the decisive no-ghost test)  -> _probe/prof.npy  (~2 min)
python3 _prof.py
# 5) cut-line detector (motion-minus-static local maxima)         -> _probe/cut.npz  (~2 min)
python3 _cut.py
# 6) cross-check with empirically detected centres                -> _probe/alt_meas.npy
python3 _altcenters.py
# 7) static/mid/motion temporal stats                             -> temporal_stats.pkl, frames_sharp.npy  (~4 min)
python3 _temporal.py
# 8) all CSV/PNG/statistics
python3 build_outputs.py
# 9) 4x zoom motion-vs-static figure
python3 _zoom_compare.py
# 10) manifest (sha256 of inputs + every deliverable)
python3 _manifest.py
```

Steps 1–3 are independent; 4–7 need the video; 8 needs 1,3,4,5,7; 10 must be last.

## 2. Quick check (no video decoding)

```bash
head -3 20261208-1905_motionreal_v1_motion.csv
cat 20261208-1905_motionreal_v1_seam_shift_stats.json
cat 20261208-1905_motionreal_v1_cut_detection.json
```

## 3. Conventions that matter when reading the numbers

- `dx/dy` are **full-resolution panorama pixels** (3072×768), measured at 768×192 and
  scaled by 4. Positive dx = content moves toward +x (camera pans the other way).
- `yaw_rate_deg_s = dx / 8.5333 * 10` (8.5333 px/°, 10 fps); |yaw| p95 = 25.6 °/s.
- Seam labels A/B/C/D are ordered by x (460 / 1145 / 1962 / 2706) and are **not** the
  column order of `seam_paths.npy` (2 / 3 / 0 / 1).
- `dx_px` in `..._seam_shift.csv` and `delta_px` in `..._ghost.csv` are **scene texture
  autocorrelation lengths, not mis-registration**. A fused panorama has no per-camera
  reference; see report §1, §3.1, §4.
- The only motion-vs-static separator is the cut detector (`..._cut_detection.json`).

## 4. Regeneration after an input change

If the source video changes, update `VIDEO` in `mr_analyze.py`, `_cut.py`, `_temporal.py`,
`_zoom_compare.py` and `_manifest.py`, then rerun the chain above. Nothing is read from
`latest.json`, and no existing run or `avm_pipeline/src/` module is modified.
