"""Write the run manifest: files, sizes, hashes, parameters, provenance."""
import glob, hashlib, json, os, time

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


files = []
for pat in (f'{OUT}/{PREFIX}*', f'{OUT}/*.py', f'{OUT}/*.json', f'{OUT}/*.csv', f'{OUT}/*.png'):
    files += glob.glob(pat)
files = sorted(set(files))
entries = []
for f in files:
    if f.endswith('_manifest.json'):
        continue
    entries.append({'path': os.path.relpath(f), 'bytes': os.path.getsize(f),
                    'sha256': sha256(f) if os.path.getsize(f) < (64 << 20) else None})

sel = json.load(open(f'{OUT}/_selection.json')) if os.path.exists(f'{OUT}/_selection.json') else {}
summary = json.load(open(f'{OUT}/{PREFIX}summary.json')) if os.path.exists(f'{OUT}/{PREFIX}summary.json') else {}

manifest = {
    'run': PREFIX.rstrip('_'),
    'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    'kind': 'offline prototype: dynamic seam + object avoidance (phase 1 of plan B)',
    'delivery_run': '20261204-2200_alt1n16_v1',
    'clip': 'data/20261204-1730_motion_v1',
    'frames_evaluated': len(sel.get('frames', [])),
    'parameters': {
        'energy': '0.4*Ec + 0.4*Eg + 0.2*Ed + w_obj*Eobj',
        'w_obj_default': 1.0,
        'w_obj_sweep': [0.0, 0.5, 1.0, 2.0],
        'object_mask': '|I_t - I_t-1| in the overlap band, threshold max(p90, 6 grey levels), 2x3x3 dilations',
        'dp': 'seam_dyn.solve_paths -> seam.solve_seam (lam=0.05, kappa=0.05, corridor=96, feather 16)',
        'dp_grid': 'energy at 1/8, DP solved at 1/4, paths bicubic-upsampled to 768 rows',
        'temporal_clamp_px_per_frame': 4.0,
        'feather_px': 16,
        'panorama': [3072, 768],
    },
    'assessment': summary,
    'files': entries,
}
json.dump(manifest, open(f'{OUT}/{PREFIX}manifest.json', 'w'), indent=1)
print('manifest', len(entries), 'files')

README = f'''# {PREFIX}dynamic-seam prototype (offline, phase 1 of plan B)

Goal: can re-choosing the panorama seam per frame, and pushing it off moving /
near objects, remove the lateral knife-edge that high-parallax content leaves on
the fixed seam?

Read `{PREFIX}report.md` first (conclusions up front).  This README only covers
what is here and how to rerun it.

## Files

| file | what |
|---|---|
| `{PREFIX}report.md` | conclusions, method, hard numbers, verdicts, runtime estimate |
| `{PREFIX}metrics.csv` | one row per (frame, variant): M1/M1*/M2/M3.onpath/M3c/M7 + seam-content metric |
| `{PREFIX}per_frame_seam.csv` | 900 frames x 4 seams: shift from the shipped static seam, object-blocked flag, static/dynamic energy |
| `{PREFIX}summary.json` | aggregated medians, judged criteria, clip statistics |
| `{PREFIX}manifest.json` | file list with sizes and sha256, parameters, provenance |
| `{PREFIX}fig*.png` | per-frame overview, shift-vs-yaw, metrics by kind, 4x crops |
| `{PREFIX}pano_*.png` | full 3072x768 renders, static vs dynamic, for the figure frames |
| `_stage1.npz` | 900-frame per-frame chains (paths0/paths1), energies, omega, masks |
| `_selection.json` | which frames were evaluated and why |
| `dyn_select.py`, `dyn_stage1.py`, `dyn_stage3.py`, `dyn_figs.py`, `dyn_report2.py`, `dyn_manifest.py` | pipeline stages |
| `_probe_*.py`, `_bench.py` | one-off probes kept for reproducibility (seam ordering, weight semantics, DP timing) |

Library change: new file `avm_pipeline/src/seam_dyn.py` only.  No existing
module, calibration, run, `latest.json`, `data/` frame or C++ file was modified.

## Rerun

```bash
cd /home/a1/hik-4/avm_pipeline
python3 output/{OUT.split('/')[-1]}/dyn_select.py      # -> _selection.json
python3 output/{OUT.split('/')[-1]}/dyn_stage1.py      # -> _stage1.npz   (~6 min on 4-core aarch64)
python3 output/{OUT.split('/')[-1]}/dyn_stage3.py      # -> metrics.csv, _records.json (~2 min/frame)
python3 output/{OUT.split('/')[-1]}/dyn_figs.py        # -> figures
python3 output/{OUT.split('/')[-1]}/dyn_report2.py     # -> report.md, summary.json, per_frame_seam.csv
python3 output/{OUT.split('/')[-1]}/dyn_manifest.py    # -> manifest.json, README.md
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
'''
open(f'{OUT}/README.md', 'w').write(README)
print('README written')
