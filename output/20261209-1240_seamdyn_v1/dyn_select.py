"""Pick the representative eval frames from the stage-1 per-frame table.

Three groups, all decoded from data/20261204-1730_motion_v1 so a single clip
serves every kind:
  static  omega < 0.5 deg/s  and the frame-difference object mask empty;
  yaw     omega > threshold (>=15 deg/s per the brief where available);
  ped     localised object motion: the object mask covers a small part of the
          band but sits on a seam column, with \|omega\| < 12 deg/s so the
          rotation flow does not dominate the frame difference.
"""
import json
import numpy as np

OUT = 'output/20261209-1240_seamdyn_v1'
CLIP = 'data/20261204-1730_motion_v1'
d = np.load(f'{OUT}/_stage1.npz')
omega = d['omega']
hit = d['obj_hit_static']
area = d['mask_area']
dp95 = d['diff_p95']
paths1 = d['paths1'].astype(np.float32)
static = d['static_paths']

print('omega p50/p95/max   ', np.percentile(omega, 50), np.percentile(omega, 95), omega.max())
for name, key in (('obj_hit_static max', hit.max(1)), ('mask_area mean', area.mean(1)),
                  ('diff_p95 max', dp95.max(1))):
    print(f'{name:22s}', np.percentile(key, [50, 90, 95, 99]), key.max())
dirmed = np.median(np.abs(paths1 - static), axis=1)
print('dyn1 shift px p50/p95/max', np.percentile(dirmed, 50),
      np.percentile(dirmed, 95), dirmed.max())


def spaced(cands, n, sep=30):
    out = []
    for f in cands:
        if all(abs(int(f) - g) >= sep for g in out):
            out.append(int(f))
        if len(out) == n:
            break
    return out


still = np.where((omega < 0.5) & (area.max(1) < 0.01) & (dp95.max(1) < 3.0))[0]
static_f = spaced([int(f) for f in still], 3, sep=120)

yaw_thr = 15.0 if (omega > 15.0).any() else float(np.percentile(omega, 99.5))
yaw_c = [int(f) for f in np.argsort(-omega) if omega[f] > yaw_thr]
yaw_f = spaced(yaw_c, 5)

# localised object: mask present but small, and it actually lands on a seam
local = (area.mean(1) < 0.20) & (dp95.max(1) > 3.0) & (np.abs(omega) < 12.0)
ped_score = np.where(local, hit.max(1), -1.0)
ped_c = [int(f) for f in np.argsort(-ped_score) if ped_score[f] > 0.15]
ped_f = spaced(ped_c, 3, sep=60)

print('static frames', static_f, 'omega', [round(float(omega[f]), 2) for f in static_f])
print('yaw frames   ', yaw_f, 'omega', [round(float(omega[f]), 1) for f in yaw_f],
      'hit', [round(float(hit[f].max()), 3) for f in yaw_f])
print('ped frames   ', ped_f, 'hit', [round(float(hit[f].max()), 3) for f in ped_f],
      'omega', [round(float(omega[f]), 1) for f in ped_f],
      'area', [round(float(area[f].mean()), 3) for f in ped_f])
if not ped_f:
    print('NO localised-object frame found in this clip')

frames = ([{'kind': 'static', 'clip': CLIP, 'frame': f} for f in static_f]
          + [{'kind': 'yaw', 'clip': CLIP, 'frame': f} for f in yaw_f]
          + [{'kind': 'ped', 'clip': CLIP, 'frame': f} for f in ped_f])
figs = []
if yaw_f:
    figs += [f'{yaw_f[0]}_static', f'{yaw_f[0]}_dyn1']
if ped_f:
    figs += [f'{ped_f[0]}_static', f'{ped_f[0]}_dyn1']
json.dump({'frames': frames, 'figures': figs, 'yaw_threshold_deg_s': yaw_thr},
          open(f'{OUT}/_selection.json', 'w'), indent=1)
print('selected', len(frames), 'frames')
