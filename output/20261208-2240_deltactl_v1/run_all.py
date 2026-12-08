"""E1/E2/E3 discriminative control experiment for the 28-px seam delta.

Usage:  python3 run_all.py e1|e2|e3|all
Writes JSON blobs into /tmp/dc920/out/ and prints tables.
"""
import sys, os, json, time
sys.path.insert(0, '/tmp/dc920')
import numpy as np, cv2, dlib

OUT = '/tmp/dc920/out'
os.makedirs(OUT, exist_ok=True)
FACT = '/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1'
A_DIR = '/home/a1/hik-4/hik-quad_gpu/data/audit-1840'
B_DIR = '/home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1'
C_DIR = '/home/a1/hik-4/output/20261208-221146'
FPS_B, FPS_C = 10.0, 5.0
DEG_PX = 360.0 / 3072.0


def factory_maps():
    return {k: list(dlib.read_lut(f'{FACT}/camera_{k}/lut.bin'))[:2] for k in range(4)}


def cams_from_maps(maps):
    return [dlib.Cam(maps[k], None) for k in range(4)]


def run_measure(cams, frames, pairs=dlib.PAIRS, tag=''):
    """frames: iterable of dict k->gray.  Returns store[pair][grid] = list of (dx,dy)."""
    store = {p: [[] for _ in dlib.GRID] for p in pairs}
    perframe = {p: [] for p in pairs}
    t0 = time.time()
    for fi, fg in enumerate(frames):
        r = dlib.measure_frame(cams, fg, pairs)
        for pr, res in r.items():
            dd = []
            for gi, v in enumerate(res):
                if v is None:
                    continue
                store[pr][gi].append(v)
                dd.append(v[0])
            perframe[pr].append(float(np.median(dd)) if len(dd) >= 1 else float('nan'))
        if fi % 50 == 0 and fi:
            print(f'  {tag} frame {fi} t={time.time()-t0:.0f}s', flush=True)
    return store, perframe


def metrics(stats):
    """Add far-field baseline + spread info to a pair's stats."""
    for pr, s in stats.items():
        dx = np.array(s['patch_dx']) if s['patch_dx'] else np.array([])
        if len(dx) == 0:
            s.update(dx_abs_p50=float('nan'), dx_min_abs=float('nan'),
                     frac_near0=float('nan'), dx_spread=float('nan'))
            continue
        s['dx_abs_p50'] = float(np.median(np.abs(dx)))
        s['dx_min_abs'] = float(np.min(np.abs(dx)))
        s['frac_near0'] = float(np.mean(np.abs(dx) < 5))
        s['dx_spread'] = float(np.percentile(dx, 90) - np.percentile(dx, 10))
    return stats


def emit(stats, csv_rows, exp, dataset):
    for pr, s in stats.items():
        csv_rows.append(dict(experiment=exp, dataset=dataset, pair=f'{pr[0]}-{pr[1]}',
                             dx_p50=round(s['dx_p50'], 2), dx_p95=round(s['dx_p95'], 2),
                             dy_p50=round(s['dy_p50'], 2), dy_p95=round(s['dy_p95'], 2),
                             n_valid=int(s['patch_n'])))


# ---------------------------------------------------------------- E1
def e1():
    print('== E1: dataset A (1840 static, factory LUT, 1 frame)')
    maps = factory_maps()
    cams = cams_from_maps(maps)
    imgs = {k: cv2.cvtColor(cv2.imread(f'{A_DIR}/cam{k}.png'), cv2.COLOR_BGR2GRAY)
            for k in range(4)}
    store, pf = run_measure(cams, [imgs], tag='E1')
    st = metrics(dlib.agg_patches(store))
    dlib.summarise(st, 'E1 A')
    for pr in dlib.PAIRS:
        print('   ', pr, 'dx', [round(v) for v in st[pr]['patch_dx']])
    json.dump({'stats': {str(k): v for k, v in st.items()},
               'perframe': {str(k): v for k, v in pf.items()}},
              open(f'{OUT}/e1.json', 'w'), default=float)
    return st


# ---------------------------------------------------------------- E2
def omega_series(video, band_pi=1, step=3, fps=FPS_B):
    """Angular speed proxy from camera 0's seam band (panorama px -> deg/s)."""
    cams = cams_from_maps(factory_maps())
    cap = cv2.VideoCapture(video)
    prev = None
    rows = []
    i = -1
    idx = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        b, _ = cams[0].render(band_pi, g)
        b = b.astype(np.float32)
        if prev is not None:
            win = cv2.createHanningWindow((b.shape[1], b.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(prev - prev.mean(), b - b.mean(), win)
            rows.append(dict(frame=i, dx_pano=float(dx), dy_pano=float(dy),
                             omega_deg_s=float(abs(dx) * DEG_PX * fps / step),
                             resp=float(resp)))
        prev = b
        idx.append(i)
    cap.release()
    return rows


def e2():
    print('== E2: dataset B (1840 motion, factory LUT, every 3rd frame)')
    maps = factory_maps()
    cams = cams_from_maps(maps)
    om = omega_series(f'{B_DIR}/cam0.mp4')
    oms = {r['frame']: r for r in om}
    print('  omega frames', len(om), 'deg/s p50/p90/max',
          np.round(np.percentile([r['omega_deg_s'] for r in om], [50, 90, 100]), 1))
    sample_idx = sorted(oms)
    caps = [cv2.VideoCapture(f'{B_DIR}/cam{k}.mp4') for k in range(4)]
    want = set(sample_idx)
    frames = []
    i = -1
    while True:
        ok = all(c.grab() for c in caps)
        if not ok:
            break
        i += 1
        if i not in want:
            continue
        fg = {}
        for k in range(4):
            ok2, f = caps[k].retrieve()
            if not ok2:
                break
            fg[k] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if len(fg) == 4:
            frames.append((i, fg))
    for c in caps:
        c.release()
    print('  sampled frames', len(frames))
    store = {p: [[] for _ in dlib.GRID] for p in dlib.PAIRS}
    perframe = {p: [] for p in dlib.PAIRS}
    meta = []
    t0 = time.time()
    for j, (fi, fg) in enumerate(frames):
        r = dlib.measure_frame(cams, fg)
        for pr, res in r.items():
            dd = []
            for gi, v in enumerate(res):
                if v is None:
                    continue
                store[pr][gi].append(v)
                dd.append(v[0])
            perframe[pr].append(float(np.median(dd)) if dd else float('nan'))
        meta.append(dict(frame=fi, omega=oms[fi]['omega_deg_s'], resp=oms[fi]['resp']))
        if j % 50 == 0 and j:
            print(f'  E2 frame {j} t={time.time()-t0:.0f}s', flush=True)
    st = metrics(dlib.agg_patches(store))
    dlib.summarise(st, 'E2 B all')
    # static / fast split on per-frame medians
    om_arr = np.array([m['omega'] for m in meta])
    split = {}
    for pr in dlib.PAIRS:
        v = np.array(perframe[pr])
        for gname, mask in [('all', np.ones_like(om_arr, bool)),
                            ('static', om_arr < 0.5), ('fast', om_arr > 15.0)]:
            vv = v[mask & np.isfinite(v)]
            split.setdefault(gname, {})[str(pr)] = dict(
                n=int(len(vv)),
                dx_p50=float(np.median(vv)) if len(vv) else float('nan'),
                dx_abs_p50=float(np.median(np.abs(vv))) if len(vv) else float('nan'),
                dx_p95=float(np.percentile(np.abs(vv), 95)) if len(vv) else float('nan'))
    print('  split:')
    for g, d in split.items():
        print('   ', g, {k: (round(x['dx_p50'], 1) if np.isfinite(x['dx_p50']) else None,
                             x['n']) for k, x in d.items()})
    # correlation between per-frame |dx| and omega
    corr = {}
    for pr in dlib.PAIRS:
        v = np.array(perframe[pr]); m = np.isfinite(v) & (om_arr > 0.5)
        if m.sum() > 10:
            from scipy.stats import spearmanr
            corr[str(pr)] = float(spearmanr(np.abs(v[m]), om_arr[m]).correlation)
        else:
            corr[str(pr)] = float('nan')
    print('  spearman(|dx|,omega) on moving frames:', corr)
    json.dump({'stats': {str(k): v for k, v in st.items()}, 'split': split,
               'corr': corr, 'perframe': {str(k): v for k, v in perframe.items()},
               'meta': meta},
              open(f'{OUT}/e2.json', 'w'), default=float)
    return st, split, corr


# ---------------------------------------------------------------- E3
def cams_920(maps1840, scale=1.0, dx=0.0, dy=0.0):
    c = []
    for k in range(4):
        mx, my = maps1840[k]
        mx = mx * scale - dx
        my = my * scale - dy
        w = np.zeros((768, 3072), np.float32)
        w[(mx >= 0) & (my >= 0)] = 1.0
        c.append(dlib.Cam((mx, my), w))
    return c


def hypothesis_cams(maps1840):
    H = {}
    H['b_off0_Kx0.5'] = cams_920(maps1840, 0.5, 0.0, 0.0)
    H['a_off308x52_Kx0.5'] = cams_920(maps1840, 0.5, 308.0, 52.0)
    H['c_off308x52_Kx1'] = cams_920(maps1840, 1.0, 308.0, 52.0)
    for ox in (154, 231, 308, 385, 462):
        H[f'd_ox{ox}'] = cams_920(maps1840, 0.5, float(ox), 0.0)
    return H


def coverage(cams):
    """Mean usable fraction of the 340x768 bands across the 4 seams."""
    fr = []
    for pi in range(4):
        m = cams[0].bands[pi][4]
        fr.append(float(m.mean()))
    return float(np.mean(fr))


def e3(step=5):
    print('== E3: dataset C (920, ROI hypothesis sweep, every %dth frame)' % step)
    maps1840 = factory_maps()
    H = hypothesis_cams(maps1840)
    caps = [cv2.VideoCapture(f'{C_DIR}/cam {k}.mp4') for k in range(4)]
    frames = []
    i = -1
    while True:
        ok = all(c.grab() for c in caps)
        if not ok:
            break
        i += 1
        if i % step:
            continue
        fg = {}
        for k in range(4):
            ok2, f = caps[k].retrieve()
            fg[k] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        frames.append(fg)
    for c in caps:
        c.release()
    print('  C frames', len(frames))
    results = {}
    for name, cams in H.items():
        t0 = time.time()
        store, pf = run_measure(cams, frames, tag=name)
        st = metrics(dlib.agg_patches(store))
        results[name] = dict(
            stats={str(k): v for k, v in st.items()},
            coverage=coverage(cams),
            median_abs_p50=float(np.median([abs(st[p]['dx_p50']) for p in st
                                            if st[p]['n_patches'] >= 3] or [np.nan])))
        print(f'  {name}: cov={results[name]["coverage"]:.2f} '
              f'|dx_p50|med={results[name]["median_abs_p50"]:.1f} t={time.time()-t0:.0f}s')
        for p in dlib.PAIRS:
            print(f'     {p} n={st[p]["n_patches"]:2d} dx_p50={st[p]["dx_p50"]:+7.1f} '
                  f'n={st[p]["patch_n"]}')
    json.dump(results, open(f'{OUT}/e3.json', 'w'), default=float)
    return results


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    t0 = time.time()
    if which in ('e1', 'all'):
        e1()
    if which in ('e2', 'all'):
        e2()
    if which in ('e3', 'all'):
        e3()
    print('total %.0fs' % (time.time() - t0))
