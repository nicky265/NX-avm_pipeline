"""B1+B2: per-frame 1/8 energy maps, object masks, and full-res DP paths.

Runs the whole 900-frame motion clip once, solving two seam chains:
  dyn0  w_obj=0.0  (per-frame photometric optimum, temporal clamp +-4 px)
  dyn1  w_obj=1.0  (same plus the motion/near-object term)
Writes _stage1.npz consumed by dyn_stage3.py.
"""
import sys, time, json, os
import numpy as np, cv2
sys.path.insert(0, 'src')
import seam_dyn as sd
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H, CAMERA_COUNT
import geom
from energy import ed_term, normalize_term
from metrics import read_weight, apply_gain_bgr

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'
RUN = '20261204-2200_alt1n16_v1'
CLIP = 'data/20261204-1730_motion_v1'
SCALE = 8
W8, H8 = W // SCALE, H // SCALE
NFRAMES = 900
W_OBJ = 1.0
MAX_STEP = 4.0
DPS = 4  # DP is solved on a 1/DPS grid for speed; rendered/cut paths are xDPS upsampled
H4, W4 = H // DPS, W // DPS

t0 = time.time()
maps = sd.load_maps_half(RUN, SCALE)
map8 = [(cv2.resize(mx, (W8, H8), interpolation=cv2.INTER_AREA),
         cv2.resize(my, (W8, H8), interpolation=cv2.INTER_AREA)) for mx, my in maps]
gains = []
for k in range(CAMERA_COUNT):
    with open(f'{RUN}/camera_{k}/gain.json') as f:
        g = json.load(f)
    entry = [q for q in g['per_camera'] if q['camera'] == k][0]
    gains.append(np.asarray(entry['gain_bgr_linear'], np.float32))
cal = geom.load_calib(RUN)
xeq = sd.geom_eq_to_cyclic(geom.seam_eq_locus_all([c['intr'] for c in cal], [c['extr'] for c in cal], W, H)[0])
static_paths = np.load(f'{RUN}/seam_paths.npy').astype(np.float32)
base = [read_weight(f'{RUN}/camera_{k}/weight.bin')[2] for k in range(CAMERA_COUNT)]
base_b = [b > 0 for b in base]
base8 = [cv2.resize(b.astype(np.uint8), (W8, H8), interpolation=cv2.INTER_AREA) > 0 for b in base_b]
band8_all = np.logical_or.reduce(base8)
band8_pairs = [base8[a] | base8[b] for (a, b) in sd.CYCLIC_PAIRS]
band4_pairs = [cv2.resize((base_b[a] | base_b[b]).astype(np.uint8), (W4, H4),
                         interpolation=cv2.INTER_AREA) > 0 for (a, b) in sd.CYCLIC_PAIRS]
xeq4 = np.stack([cv2.resize(xeq[:, k].reshape(H, 1), (1, H4),
                                 interpolation=cv2.INTER_LINEAR).ravel() for k in range(4)], axis=1) / float(DPS)
base4 = [cv2.resize(b.astype(np.uint8), (W4, H4), interpolation=cv2.INTER_AREA) > 0 for b in base_b]


def solve_paths_scaled(E_full, source_shape_hw=None):
    E4 = [cv2.resize(E, (W4, H4), interpolation=cv2.INTER_AREA) for E in E_full]
    p4 = sd.solve_paths(E4, band4_pairs, xeq4, feather=max(2, 16 // DPS), corridor=96 // DPS)
    out = np.empty((H, 4), np.float32)
    for k in range(4):
        grid = np.where(np.isfinite(p4[:, k]), p4[:, k], xeq4[:, k]) * float(DPS)
        col = np.clip(grid, 0.0, float(W - 1)).astype(np.float32)
        out[:, k] = cv2.resize(col.reshape(H4, 1), (1, H),
                               interpolation=cv2.INTER_CUBIC).ravel()
    return out
disp = np.load('output/gain-builder/disparity_audit1840.npy')
ed_full = ed_term(disp, threshold=2.0, sigma_d=24.0, target_shape=(H, W))
ed8 = cv2.resize(ed_full, (W8, H8), interpolation=cv2.INTER_AREA)
print(f'setup {time.time()-t0:.1f}s', flush=True)


def gray_gain(layer, gain):
    return sd.gray_bgr(apply_gain_bgr(layer, gain)) if not np.allclose(gain, 1.0) else sd.gray_bgr(layer)


def norm_band(term, band):
    vals = term[band]
    if vals.size == 0:
        return np.zeros_like(term)
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    if hi <= lo + 1e-9:
        return np.zeros_like(term)
    return np.clip((term - lo) / (hi - lo), 0, 1).astype(np.float32)


def path_energy_fast(E, path, half=4):
    rows = np.arange(H)
    cols = (np.rint(path).astype(np.int64)[:, None] + np.arange(-half, half + 1)[None, :]) % E.shape[1]
    ok = np.isfinite(path)
    if not ok.any():
        return float('nan')
    return float(np.mean(E[rows[ok][:, None], cols[ok]]))


def obj_hit_frac(mask8, path, half=0):
    rows = np.arange(H) // SCALE
    cols = np.clip(np.rint(path / SCALE).astype(np.int64), 0, W8 - 1)
    ok = np.isfinite(path)
    if not ok.any():
        return float('nan')
    return float(np.mean(mask8[rows[ok], cols[ok]]))


caps = [cv2.VideoCapture(f'{CLIP}/cam{c}.mp4') for c in range(CAMERA_COUNT)]
prev_g = None
paths0 = np.zeros((NFRAMES, H, 4), np.float32)
paths1 = np.zeros((NFRAMES, H, 4), np.float32)
rec = {k: np.zeros((NFRAMES, 4), np.float32) for k in
       ('energy_static', 'energy_dyn0', 'energy_dyn1', 'obj_hit_static', 'obj_hit_dyn0',
        'obj_hit_dyn1', 'shift0', 'shift1', 'energy_dyn1_at_static',
        'mask_area', 'diff_p95')}
omega = np.zeros(NFRAMES, np.float32)
prev_p8 = None
t_loop = time.time()
for fi in range(NFRAMES):
    frames = []
    for c in range(CAMERA_COUNT):
        ok, f = caps[c].read()
        if not ok:
            raise SystemExit(f'read fail frame {fi} cam {c}')
        frames.append(cv2.resize(f, (230, 230), interpolation=cv2.INTER_AREA).astype(np.float32))
    grays = []
    for c in range(CAMERA_COUNT):
        lyr = sd.sample_panorama(frames[c], map8[c][0], map8[c][1], (H8, W8))
        grays.append(gray_gain(lyr, gains[c]))
    p8 = np.zeros((H8, W8), np.float32)
    for c in range(CAMERA_COUNT):
        p8 += base8[c] * grays[c]
    if prev_p8 is not None:
        (dx, dy), resp = cv2.phaseCorrelate(prev_p8.astype(np.float32), p8.astype(np.float32))
        omega[fi] = abs(dx) * SCALE / 8.5333 * 10.0
    prev_p8 = p8
    E0s, E1s, masks = [], [], []
    for p, (a, b) in enumerate(sd.CYCLIC_PAIRS):
        band8 = base8[a] & base8[b]
        ec = np.abs(grays[a] - grays[b]).astype(np.float32)
        gxa = cv2.Sobel(grays[a], cv2.CV_32F, 1, 0, 3); gya = cv2.Sobel(grays[a], cv2.CV_32F, 0, 1, 3)
        gxb = cv2.Sobel(grays[b], cv2.CV_32F, 1, 0, 3); gyb = cv2.Sobel(grays[b], cv2.CV_32F, 0, 1, 3)
        eg = ((gxa - gxb) ** 2 + (gya - gyb) ** 2).astype(np.float32)
        E0 = 0.4 * norm_band(ec, band8) + 0.4 * norm_band(eg, band8) + 0.2 * norm_band(ed8, band8)
        m = sd.object_mask(grays[a], prev_g[a] if prev_g else None, band8)
        m = m | sd.object_mask(grays[b], prev_g[b] if prev_g else None, band8)
        E1 = E0 + W_OBJ * m.astype(np.float32)
        E0s.append(sd.upsample_field(E0, (H, W)))
        E1s.append(sd.upsample_field(E1, (H, W)))
        masks.append(m)
    paths0[fi] = solve_paths_scaled(E0s)
    paths1[fi] = solve_paths_scaled(E1s)
    for arr in (paths0, paths1):
        if fi:
            prev = arr[fi - 1]
            fin = np.isfinite(arr[fi]) & np.isfinite(prev)
            arr[fi] = np.where(fin, np.clip(arr[fi], prev - MAX_STEP, prev + MAX_STEP), arr[fi])
    for p in range(4):
        rec['energy_static'][fi, p] = path_energy_fast(E0s[p], static_paths[:, p])
        rec['energy_dyn0'][fi, p] = path_energy_fast(E0s[p], paths0[fi][:, p])
        rec['energy_dyn1'][fi, p] = path_energy_fast(E1s[p], paths1[fi][:, p])
        rec['energy_dyn1_at_static'][fi, p] = path_energy_fast(E1s[p], static_paths[:, p])
        rec['obj_hit_static'][fi, p] = obj_hit_frac(masks[p], static_paths[:, p])
        rec['obj_hit_dyn0'][fi, p] = obj_hit_frac(masks[p], paths0[fi][:, p])
        rec['obj_hit_dyn1'][fi, p] = obj_hit_frac(masks[p], paths1[fi][:, p])
        rec['shift0'][fi, p] = float(np.median(paths0[fi][:, p] - static_paths[:, p]))
        rec['shift1'][fi, p] = float(np.median(paths1[fi][:, p] - static_paths[:, p]))
        rec['mask_area'][fi, p] = float(masks[p].mean())
        rec['diff_p95'][fi, p] = float(np.percentile(np.abs(grays[a] - (prev_g[a] if prev_g else grays[a]))[base8[a] & base8[b]], 95)) if (prev_g and (base8[a] & base8[b]).any()) else 0.0
    prev_g = grays
    if fi % 25 == 0:
        el = time.time() - t_loop
        print(f'frame {fi}/{NFRAMES} {el:.0f}s eta {el/(fi+1)*(NFRAMES-fi-1):.0f}s', flush=True)

for c in caps:
    c.release()
np.savez_compressed(f'{OUT}/_stage1.npz', paths0=paths0.astype(np.float16), paths1=paths1.astype(np.float16),
                    omega=omega, static_paths=static_paths, xeq=xeq, **rec)
print('done', round(time.time() - t0, 1), 's')
