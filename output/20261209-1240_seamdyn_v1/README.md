# 20261209-1240_seamdyn_v1_dynamic-seam prototype (offline, phase 1 of plan B)

Goal: can re-choosing the panorama seam per frame, and pushing it off moving /
near objects, remove the lateral knife-edge that high-parallax content leaves on
the fixed seam?

Read `20261209-1240_seamdyn_v1_report.md` first (conclusions up front).  This README only covers
what is here and how to rerun it.

## Files

| file | what |
|---|---|
| `20261209-1240_seamdyn_v1_report.md` | conclusions, method, hard numbers, verdicts, runtime estimate |
| `20261209-1240_seamdyn_v1_metrics.csv` | one row per (frame, variant): M1/M1*/M2/M3.onpath/M3c/M7 + seam-content metric |
| `20261209-1240_seamdyn_v1_per_frame_seam.csv` | 900 frames x 4 seams: shift from the shipped static seam, object-blocked flag, static/dynamic energy |
| `20261209-1240_seamdyn_v1_summary.json` | aggregated medians, judged criteria, clip statistics |
| `20261209-1240_seamdyn_v1_manifest.json` | file list with sizes and sha256, parameters, provenance |
| `20261209-1240_seamdyn_v1_fig*.png` | per-frame overview, shift-vs-yaw, metrics by kind, 4x crops |
| `20261209-1240_seamdyn_v1_pano_*.png` | full 3072x768 renders, static vs dynamic, for the figure frames |
| `_stage1.npz` | 900-frame per-frame chains (paths0/paths1), energies, omega, masks |
| `_selection.json` | which frames were evaluated and why |
| `dyn_select.py`, `dyn_stage1.py`, `dyn_stage3.py`, `dyn_figs.py`, `dyn_report2.py`, `dyn_manifest.py` | pipeline stages |
| `_probe_*.py`, `_bench.py` | one-off probes kept for reproducibility (seam ordering, weight semantics, DP timing) |

Library change: new file `avm_pipeline/src/seam_dyn.py` only.  No existing
module, calibration, run, `latest.json`, `data/` frame or C++ file was modified.

## Rerun

```bash
cd /home/a1/hik-4/avm_pipeline
python3 output/20261209-1240_seamdyn_v1/dyn_select.py      # -> _selection.json
python3 output/20261209-1240_seamdyn_v1/dyn_stage1.py      # -> _stage1.npz   (~6 min on 4-core aarch64)
python3 output/20261209-1240_seamdyn_v1/dyn_stage3.py      # -> metrics.csv, _records.json (~2 min/frame)
python3 output/20261209-1240_seamdyn_v1/dyn_figs.py        # -> figures
python3 output/20261209-1240_seamdyn_v1/dyn_report2.py     # -> report.md, summary.json, per_frame_seam.csv
python3 output/20261209-1240_seamdyn_v1/dyn_manifest.py    # -> manifest.json, README.md
```

`dyn_stage1.py` needs about 6 minutes for the 900-frame clip on this host and is
the only slow stage; `dyn_stage3.py` costs ~2 minutes per evaluated frame
because M1/M3/M3c/M7 are all measured on the full panorama.

## Parameters

- energy `0.4*Ec + 0.4*Eg + 0.2*Ed + w_obj*Eobj`, terms normalised inside each
  overlap band (p5/p95);
- object mask: frame difference, threshold `max(p90, 6 grey levels)`, 2 dilations;
- DP: `seam.solve_seam` with corridor 96, lam=0.05, kappa=0.05, feather 16,
  solved on a 1/4 grid from 1/8 energies;
- temporal clamp +-4 px/frame;
- weights: hard cut at the seam with N=16 feather (matches the shipped
  `weight.bin`, verified bit-identical), NOT `softmax_weights`.
