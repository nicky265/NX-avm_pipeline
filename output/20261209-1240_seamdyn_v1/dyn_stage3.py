"""B3+B4: per-frame renders, hard metrics, seam-content metric, figures.

Consumes _stage1.npz (900-frame per-frame seam chains) and evaluates a fixed
set of representative frames against the shipped static seam.
"""
import sys, os, json, time, csv, math
import numpy as np, cv2
sys.path.insert(0, 'src')
import seam_dyn as sd
import metrics as M
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H, CAMERA_COUNT
from weights import theta_fields_from_calib
import geom
from energy import ed_term

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'
RUN = '20261204-2200_alt1n16_v1'
CLIP = 'data/20261204-1730_motion_v1'
SCLIP = 'data/20261204-1705_motion_v1/raw'
SCALE, DPS = 8, 4
W8, H8 = W // SCALE, H // SCALE
H4, W4 = H // DPS, W // DPS
FOCAL = W / (2.0 * math.pi)
W_OBJ_DEFAULT = 1.0

t0 = time.time()
stage1 = np.load(f'{OUT}/_stage1.npz')
paths0_all = stage1['paths0'].astype(np.float32)
paths1_all = stage1['paths1'].astype(np.float32)
omega = stage1['omega']
static_paths = np.load(f'{RUN}/seam_paths.npy').astype(np.float32)
xeq = sd.geom_eq_to_cyclic(geom.seam_eq_locus_all(
    *[[c['intr'] for c in geom.load_calib(RUN)], [c['extr'] for c in geom.load_calib(RUN)]], W, H)[0])

run = M.load_run(RUN)
mv = M.strict_map_valid(run)
fields, _ = theta_fields_from_calib(RUN, W, H)
base_w = [np.asarray(w, np.float32) for w in run.rawW]
base8 = [cv2.resize((w > 0).astype(np.uint8), (W8, H8), interpolation=cv2.INTER_AREA) > 0 for w in base_w]
band8_pairs = [base8[a] | base8[b] for (a, b) in sd.CYCLIC_PAIRS]
band4_pairs = [cv2.resize(((base_w[a] > 0) | (base_w[b] > 0)).astype(np.uint8), (W4, H4), interpolation=cv2.INTER_AREA) > 0
               for (a, b) in sd.CYCLIC_PAIRS]
xeq4 = np.stack([cv2.resize(xeq[:, k].reshape(H, 1), (1, H4), interpolation=cv2.INTER_LINEAR).ravel()
                 for k in range(4)], axis=1) / float(DPS)
maps = sd.load_maps_half(RUN, SCALE)
map8 = [(cv2.resize(mx, (W8, H8), interpolation=cv2.INTER_AREA),
         cv2.resize(my, (W8, H8), interpolation=cv2.INTER_AREA)) for mx, my in maps]
gains = []
for k in range(CAMERA_COUNT):
    with open(f'{RUN}/camera_{k}/gain.json') as f:
        g = json.load(f)
    gains.append(np.asarray([q for q in g['per_camera'] if q['camera'] == k][0]['gain_bgr_linear'], np.float32))
disp = np.load('output/gain-builder/disparity_audit1840.npy')
ed8 = cv2.resize(ed_term(disp, threshold=2.0, sigma_d=24.0, target_shape=(H, W)),
                 (W8, H8), interpolation=cv2.INTER_AREA)


def norm_band(term, band):
    vals = term[band]
    if vals.size == 0:
        return np.zeros_like(term)
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    return np.zeros_like(term) if hi <= lo + 1e-9 else np.clip((term - lo) / (hi - lo), 0, 1).astype(np.float32)


def frame_gray_energy(frames):
    """Return (grays, E0) at 1/8 for a 4-frame set."""
    small = [cv2.resize(f, (230, 230), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    grays = []
    for c in range(CAMERA_COUNT):
        lyr = sd.sample_panorama(small[c], map8[c][0], map8[c][1], (H8, W8))
        grays.append(sd.gray_bgr(M.apply_gain_bgr(lyr, gains[c])) if not np.allclose(gains[c], 1.0)
                     else sd.gray_bgr(lyr))
    E0, masks = [], []
    for p, (a, b) in enumerate(sd.CYCLIC_PAIRS):
        band = band8_pairs[p]
        ec = np.abs(grays[a] - grays[b]).astype(np.float32)
        gxa = cv2.Sobel(grays[a], cv2.CV_32F, 1, 0, 3); gya = cv2.Sobel(grays[a], cv2.CV_32F, 0, 1, 3)
        gxb = cv2.Sobel(grays[b], cv2.CV_32F, 1, 0, 3); gyb = cv2.Sobel(grays[b], cv2.CV_32F, 0, 1, 3)
        eg = ((gxa - gxb) ** 2 + (gya - gyb) ** 2).astype(np.float32)
        E0.append(0.4 * norm_band(ec, band) + 0.4 * norm_band(eg, band) + 0.2 * norm_band(ed8, band))
    return grays, E0


def solve_scaled(E8, prev, w_obj, masks8):
    E4 = [cv2.resize(E + w_obj * m, (W4, H4), interpolation=cv2.INTER_AREA) for E, m in zip(E8, masks8)]
    p4 = sd.solve_paths(E4, band4_pairs, xeq4, feather=max(2, 16 // DPS), corridor=96 // DPS)
    out = np.empty((H, 4), np.float32)
    for k in range(4):
        grid = np.where(np.isfinite(p4[:, k]), p4[:, k], xeq4[:, k]) * float(DPS)
        col = np.clip(grid, 0.0, float(W - 1)).astype(np.float32)
        out[:, k] = cv2.resize(col.reshape(H4, 1), (1, H), interpolation=cv2.INTER_CUBIC).ravel()
    if prev is not None:
        fin = np.isfinite(out) & np.isfinite(prev)
        out = np.where(fin, np.clip(out, prev - 4.0, prev + 4.0), out)
    return out


def read_frames(clip, fi):
    frames = []
    for c in range(CAMERA_COUNT):
        cap = cv2.VideoCapture(f'{clip}/cam{c}.mp4')
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f'frame {fi} missing in {clip}')
        frames.append(f)
    return frames


def read_frames_pair(clip, fi):
    return read_frames(clip, fi), read_frames(clip, max(fi - 1, 0))


def full_masks(masks8):
    return [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            for m in masks8]


def m3c_half(ctx):
    """M3c on a half-resolution copy of the context (~4x faster).

    The 2D correspondence search is sub-pixel and scale invariant, so shifts
    measured at half resolution are multiplied back by 2.  Residual energies
    are in grey levels and stay comparable.
    """
    import copy as _copy
    h, w = ctx.H // 2, ctx.W // 2
    sub = _copy.copy(ctx)
    sub.layers = [cv2.resize(L, (w, h), interpolation=cv2.INTER_AREA) for L in ctx.layers]
    sub.oks = [cv2.resize(o.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for o in ctx.oks]
    if getattr(ctx, 'map_valid', None) is not None:
        sub.map_valid = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                         for m in ctx.map_valid]
    sub.W, sub.H, sub.focal = w, h, ctx.focal / 2.0
    sub.seams = _copy.copy(ctx.seams)
    sub.seams.xeq = np.asarray(ctx.seams.xeq, np.float64) / 2.0
    r = M.metric_M3c(sub)
    for key in ('shift_p50', 'shift_p90', 'dx_p50', 'dy_p50'):
        if isinstance(r.get(key), (int, float)):
            r[key] = float(r[key]) * 2.0
    return r


def eval_variant(layers, oks, rawW, paths, masks_full, obj_stats):
    wstack = np.stack([np.asarray(w, np.float32) for w in rawW], axis=0)
    ctx = M.build_context(layers, oks, wstack, run.calibs, W, H, FOCAL,
                          seam_paths=paths, map_valid=mv)
    m1 = M.metric_M1(ctx); m1s = M.metric_M1_star(ctx); m2 = M.metric_M2(ctx)
    m3 = M.metric_M3_onpath(ctx); m3c = m3c_half(ctx); m7 = M.metric_M7(ctx)
    sc = sd.seam_content_metric(ctx.P, paths, masks_full)
    return {
        'M1.mean': m1.get('mean'), 'M1.p90': m1.get('p90'), 'M1.frac': m1.get('frac'),
        'M1star.band': m1s.get('band'), 'M2.frac': m2.get('frac'),
        'M3onpath.step_p50': m3.get('step_p50'), 'M3onpath.step_p95': m3.get('step_p95'),
        'M3onpath.rows_gt30': m3.get('rows_gt30'), 'M3onpath.rows': m3.get('rows'),
        'M3c.shift_p50': m3c.get('shift_p50'), 'M3c.shift_p90': m3c.get('shift_p90'),
        'M3c.resid_best_p50': m3c.get('resid_best_p50'), 'M3c.explained_frac': m3c.get('explained_frac'),
        'M7.residual_p95': m7.get('residual_p95'), 'M7.residual_mean': m7.get('residual_mean'),
        'M7.ghost_ratio': m7.get('ghost_ratio'),
        'SC.in_frac': sc.get('in_frac'),
        'SC.jump_p95': sc.get('jump_p95'),
        'SC.in.jump_p95': sc['in']['jump_p95'], 'SC.out.jump_p95': sc['out']['jump_p95'],
        'SC.in.dI8_p95': sc['in']['dI8_p95'], 'SC.out.dI8_p95': sc['out']['dI8_p95'],
        'SC.in.grad_ratio_p95': sc['in']['grad_ratio_p95'],
        'SC.out.grad_ratio_p95': sc['out']['grad_ratio_p95'],
        'SC.in.rows': sc['in']['rows'], 'SC.out.rows': sc['out']['rows'],
        'OBJ.hit_static': obj_stats['hit_static'], 'OBJ.hit_dyn': obj_stats['hit_dyn'],
        '_pano': ctx.P,
    }


def obj_stats_of(paths, masks8):
    rows8 = np.arange(H) // SCALE
    out = {}
    for name, ps in (('static', static_paths), ('dyn', paths)):
        fracs = []
        for p in range(4):
            cols = np.clip(np.rint(ps[:, p] / SCALE).astype(np.int64), 0, W8 - 1)
            fracs.append(float(np.mean(masks8[p][rows8, cols])))
        out[name] = fracs
    return out


# ---------------- frame selection ----------------
sel = json.load(open(f'{OUT}/_selection.json')) if os.path.exists(f'{OUT}/_selection.json') else None
frames_list = sel['frames']
records = []
chosen_for_figs = sel.get('figures', [])
for entry in frames_list:
    clip = entry['clip']; fi = int(entry['frame'])
    t1 = time.time()
    frames, prevframes = read_frames_pair(clip, fi)
    layers, oks = M.render_layers(frames, run)
    grays, E8 = frame_gray_energy(frames)
    small_prev = [cv2.resize(f, (230, 230), interpolation=cv2.INTER_AREA).astype(np.float32) for f in prevframes]
    prev_grays = []
    for c in range(CAMERA_COUNT):
        lyr = sd.sample_panorama(small_prev[c], map8[c][0], map8[c][1], (H8, W8))
        prev_grays.append(sd.gray_bgr(M.apply_gain_bgr(lyr, gains[c])) if not np.allclose(gains[c], 1.0)
                          else sd.gray_bgr(lyr))
    masks8 = []
    for p, (a, b) in enumerate(sd.CYCLIC_PAIRS):
        m = sd.object_mask(grays[a], prev_grays[a], band8_pairs[p]) | sd.object_mask(grays[b], prev_grays[b], band8_pairs[p])
        masks8.append(m)
    masks_full = full_masks(masks8)

    # The 900-frame chains from stage 1 are the "true" dynamic seams; a frame
    # from the same clip reuses them so the render matches the per-frame CSV.
    use_chain = entry['clip'] == CLIP
    if use_chain:
        chain = {'dyn0': paths0_all[fi], 'dyn1': paths1_all[fi]}
        prevchain = {'dyn0': paths0_all[fi - 1] if fi else static_paths,
                     'dyn1': paths1_all[fi - 1] if fi else static_paths}
    else:
        chain, prevchain = {}, {}
    variants = {'static': (base_w, static_paths, None)}
    for name, w_obj in (('dyn0', 0.0), ('dyn1', 1.0)):
        if name in chain:
            variants[name] = (sd.synth_weights_hard(base_w, chain[name], fields), chain[name], w_obj)
        else:
            ps = solve_scaled(E8, static_paths, w_obj, masks8)
            variants[name] = (sd.synth_weights_hard(base_w, ps, fields), ps, w_obj)
    # w_obj sweep: single-frame, unclamped, so the term's pull is not masked by
    # the +-4 px temporal limit (a runtime would clamp; see report caveats).
    for name, w_obj in (('free05', 0.5), ('free2', 2.0)):
        ps = solve_scaled(E8, None, w_obj, masks8)
        variants[name] = (sd.synth_weights_hard(base_w, ps, fields), ps, w_obj)
    print(f"  frame {fi} ({entry['kind']}) masks area "
          f"{[round(float(m.mean()), 3) for m in masks8]}", flush=True)
    for name, (rawW, paths, w_obj) in variants.items():
        st = obj_stats_of(paths, masks8)
        stats = {'hit_static': max(st['static']), 'hit_dyn': max(st['dyn'])}
        res = eval_variant(layers, oks, rawW, paths, masks_full, stats)
        pano = res.pop('_pano')
        row = {'kind': entry['kind'], 'clip': entry['clip'], 'frame': fi, 'variant': name,
               'w_obj': w_obj, 'omega_deg_s': float(omega[fi]) if entry['kind'] == 'motion' else 0.0,
               'shift_med_px': float(np.median(paths - static_paths)),
               'shift_abs_px': float(np.median(np.abs(paths - static_paths))),
               'n_obj_rows_static': int(np.sum(st['static'])), 'n_obj_rows_dyn': int(np.sum(st['dyn'])),
               'secs': round(time.time() - t1, 2)}
        row.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in res.items()})
        row['_pano'] = None
        records.append(row)
        if name in ('static', 'dyn1') and f'{fi}_{name}' in chosen_for_figs:
            cv2.imwrite(f'{OUT}/{PREFIX}pano_{entry["kind"]}_f{fi:04d}_{name}.png',
                        np.clip(pano, 0, 255).astype(np.uint8))
    print(f'frame {fi} {entry["kind"]} took {time.time()-t1:.1f}s ({len(records)} rows)', flush=True)

keys = [k for k in records[0].keys() if k != '_pano']
with open(f'{OUT}/{PREFIX}metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in records:
        w.writerow({k: r[k] for k in keys})
json.dump(records, open(f'{OUT}/_records.json', 'w'), indent=1, default=float)
print('done', round(time.time() - t0, 1), 's')
