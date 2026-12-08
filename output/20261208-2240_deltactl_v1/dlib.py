"""Shared band-matching machinery for the delta control experiment (E1/E2/E3).

The method is the same as 20261208-2215_delta_v1/measure_delta.py:
  * for each seam, take a 340-px-wide panorama band centred on the seam,
  * remap every camera into that band with its LUT,
  * 56x56 patches on a 76-px grid, TM_CCOEFF_NORMED search +-56 px,
  * dx = matched_x - patch_x (panorama px @3072x768).
"""
import sys, os, numpy as np, cv2

SRC = '/home/a1/hik-4/avm_pipeline/src'
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from lutio import read_lut, read_weight  # noqa: E402
from geom import build_maps, load_calib  # noqa: E402

PS, STRIDE, RAD = 56, 76, 100
RADY = 56
MIN_STD, MIN_NCC = 6.0, 0.45      # A/B are bright; C is dark -> keep low but report n
BAND = 170
XEQ = [1153, 1922, 2689, 384]
PAIRS = [(1, 0), (0, 3), (3, 2), (2, 1)]
GRID = [(x, y) for y in range(0, 768 - PS + 1, STRIDE)
        for x in range(0, 2 * BAND - PS + 1, STRIDE)]
NB = 2 * BAND


class Cam:
    """One camera's LUT, sliced to the four seam bands."""

    def __init__(self, maps, weight=None):
        self.mx, self.my = maps
        self.bands = []
        for xc in XEQ:
            x0 = max(0, xc - BAND); x1 = min(3072, xc + BAND)
            mx = self.mx[:, x0:x1].copy(); my = self.my[:, x0:x1].copy()
            w = weight[:, x0:x1] if weight is not None else (mx >= 0)
            self.bands.append((x0, x1, mx, my, (mx >= 0) & (my >= 0)))

    def render(self, pi, gray):
        x0, x1, mx, my, m = self.bands[pi]
        g = cv2.remap(gray, mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return g, m


def load_cams_from_run(run):
    cams = []
    for k in range(4):
        mx, my, _, _ = read_lut(f'{run}/camera_{k}/lut.bin')
        try:
            w = read_weight(f'{run}/camera_{k}/weight.bin')
        except Exception:
            w = None
        cams.append(Cam((mx, my), w))
    return cams


def load_cams_920_build(calib, scale=0.5, dx=0.0, dy=0.0, base=None):
    """Build 920-domain maps.  Coord = coord_1840*scale - (dx,dy)."""
    cams = []
    for k in range(4):
        intr, extr = load_calib(f'{calib}/camera_{k}')
        K = np.array(intr['K'], dtype=np.float64).copy()
        K[0, 0] *= scale; K[1, 1] *= scale
        K[0, 2] *= scale; K[1, 2] *= scale
        cc = intr.get('circle_center', (0.0, 0.0))
        intr = dict(intr)
        intr['K'] = K
        intr['circle_center'] = (cc[0] * scale - dx, cc[1] * scale - dy)
        intr['circle_radius'] = float(intr['circle_radius']) * scale
        intr['image_width'] = 920; intr['image_height'] = 920
        mx, my, valid, _ = build_maps(intr, extr, 3072, 768, chunk_rows=128)
        if base is not None:            # reuse an existing build and just shift
            mx = base[k][0] - dx; my = base[k][1] - dy
        w = np.zeros((768, 3072), np.float32)
        w[my >= 0] = 1.0
        cams.append(Cam((mx, my), w))
    return cams


def shift_cams(cams, dx, dy=0.0):
    out = []
    for c in cams:
        mx = c.mx - dx; my = c.my - dy
        w = np.zeros((768, 3072), np.float32)
        w[(mx >= 0) & (my >= 0)] = 1.0
        out.append(Cam((mx, my), w))
    return out


def match_band(A8, Am, B8, Bm):
    """Return list over GRID of (dx,dy,ncc) or None."""
    out = []
    H, W = A8.shape
    for (x, y) in GRID:
        pa = A8[y:y + PS, x:x + PS]
        ma = Am[y:y + PS, x:x + PS]
        if ma.mean() < 0.95:
            out.append(None); continue
        if pa.std() < MIN_STD:
            out.append(None); continue
        x0 = max(0, x - RAD); x1 = min(W, x + PS + RAD)
        y0 = max(0, y - RADY); y1 = min(H, y + PS + RADY)
        if (x1 - x0) < PS or (y1 - y0) < PS:
            out.append(None); continue
        mb = Bm[y0:y1, x0:x1]
        if mb.mean() < 0.95:
            out.append(None); continue
        r = cv2.matchTemplate(B8[y0:y1, x0:x1], pa, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(r)
        if mv < MIN_NCC:
            out.append(None); continue
        out.append((float(ml[0] + x0 - x), float(ml[1] + y0 - y), float(mv)))
    return out


def measure_frame(cams, frames_gray, pairs=PAIRS):
    """frames_gray: dict k -> gray image.  Returns per pair list over GRID of (dx,dy)."""
    res = {}
    for pi, (a, b) in enumerate(pairs):
        A8, Am = cams[a].render(pi, frames_gray[a])
        B8, Bm = cams[b].render(pi, frames_gray[b])
        m = match_band(A8, Am, B8, Bm)
        res[(a, b)] = m
    return res


def agg_patches(store):
    """store: dict pair -> list over grid of list of (dx,dy).  -> dict pair -> stats."""
    out = {}
    for pr, per_grid in store.items():
        gx, gy, gn = [], [], []
        for gi, vals in enumerate(per_grid):
            if not vals:
                continue
            arr = np.array(vals)
            dxm = np.median(arr[:, 0]); dym = np.median(arr[:, 1])
            gx.append(dxm); gy.append(dym); gn.append(len(arr))
        out[pr] = dict(
            n_patches=len(gx),
            dx_p50=float(np.median(gx)) if gx else float('nan'),
            dx_p95=float(np.percentile(np.abs(gx), 95)) if gx else float('nan'),
            dy_p50=float(np.median(gy)) if gy else float('nan'),
            dy_p95=float(np.percentile(np.abs(gy), 95)) if gy else float('nan'),
            patch_dx=[float(v) for v in gx],
            patch_dy=[float(v) for v in gy],
            patch_n=int(sum(gn)),
        )
    return out


def summarise(stats, name):
    xs = [abs(stats[p]['dx_p50']) for p in stats if stats[p]['n_patches'] >= 3]
    print(f'  {name}: pairs={len(stats)} |dx_p50| median={np.median(xs) if xs else float("nan"):.1f} '
          f'max={max(xs) if xs else float("nan"):.1f}')
    for p in stats:
        s = stats[p]
        print(f'    {p}: npat={s["n_patches"]:2d} dx_p50={s["dx_p50"]:+7.1f} '
              f'|dx|p95={s["dx_p95"]:5.1f} dy_p50={s["dy_p50"]:+6.1f} n={s["patch_n"]}')
