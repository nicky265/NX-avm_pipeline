#!/usr/bin/env python3
"""motionreal v1: quantify dynamic degradation of a real, moving live pano.

Input : /home/a1/hik-4/output/pano-20261207-222727.mp4 (3072x768 @10fps, 623 frames)
Output: CSVs / NPZs in this directory, prefix RUN_.

Passes (each cached, streaming; never holds the whole video):
  p1  global motion  : 768x192 phase correlation, 3x2 blocks, median vector
  p2  seam detection : temporal-median vertical-discontinuity column profile (empirical)
  p3  seam band meas.: per-row seam path band +-64 px, rows 160..600
                       - self-shift profile -> ghost repeat offset (dx) + residual
                       - dy refinement
                       - edge-doublet spacing (method 3a)
  p4  temporal       : per-column temporal mean/std (global + per seam band), flicker
  p5  worst frames   : 1:1x2 strips

Units: dx/dy in FULL-RES panorama px (3072-wide grid).  f=488.923985 px/rad,
8.5333 px/deg, sps=10.
"""
import argparse, json, os, sys, hashlib
import numpy as np
import cv2

RUN = "20261208-1905_motionreal_v1"
VIDEO = "/home/a1/hik-4/output/pano-20261207-222727.mp4"
OUT = os.path.dirname(os.path.abspath(__file__))
F_PX_RAD = 488.923985
PX_DEG = 180.0 / np.pi / F_PX_RAD * 1.0   # px per degree ~= 8.5333
SPS = 10.0
W, H = 3072, 768
ROWS = (160, 600)          # analysis band rows (avoid ceiling lights / floor)
BAND = 64                  # +- px around seam
SEAM_PATHS_NPY = "/home/a1/hik-4/avm_pipeline/output/20261204-1457_seam-scan16_v1/seam_paths.npy"


def p(name):
    return os.path.join(OUT, f"{RUN}_{name}")


def video_sha256(path=VIDEO):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Reader:
    def __init__(self, path=VIDEO):
        self.cap = cv2.VideoCapture(path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frame(self, i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"read frame {i} failed")
        return f

    def iter(self, step=1):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        i = 0
        while True:
            ok, f = self.cap.read()
            if not ok:
                break
            if i % step == 0:
                yield i, f
            i += 1


# ---------------------------------------------------------------- pass 1
def pass_motion(step=1):
    rd = Reader()
    small = (768, 192)
    win = cv2.createHanningWindow(small, cv2.CV_32F)
    prev = None
    rows = []
    cap = rd.cap
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for i in range(rd.n):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        s = cv2.resize(g, small, interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            # 3x2 blocks -> median vector, robust to moving people
            vecs = []
            for by in range(2):
                for bx in range(3):
                    y0, x0 = by * 96, bx * 256
                    a = prev[y0:y0 + 96, x0:x0 + 256]
                    b = s[y0:y0 + 96, x0:x0 + 256]
                    (dx, dy), resp = cv2.phaseCorrelate(a, b, win[y0:y0 + 96, x0:x0 + 256])
                    vecs.append((dx * 4.0, dy * 4.0, resp))
            v = np.array(vecs)
            good = v[v[:, 2] > np.percentile(v[:, 2], 25)]
            if len(good) == 0:
                good = v
            dx, dy = float(np.median(good[:, 0])), float(np.median(good[:, 1]))
            resp = float(np.median(good[:, 2]))
            rows.append((i, dx, dy, resp, float(g.mean())))
        prev = s
    a = np.array(rows)  # frame, dx, dy, resp, mean
    np.save(p("motion.npy"), a)
    print(f"p1 motion: {len(a)} pairs, speed p50={np.median(np.hypot(a[:,1],a[:,2])):.2f}px/f, "
          f"p95={np.percentile(np.hypot(a[:,1],a[:,2]),95):.2f}")


# ---------------------------------------------------------------- seams
def _paths():
    return np.load(SEAM_PATHS_NPY).astype(np.float32)  # (768,4)


def pass_seam_detect(step=3):
    """Empirical: temporal median of per-column vertical-discontinuity energy.

    The live pano is feathered (N16) and gain-matched, so the seam has *no*
    photometric step; the only signature left is a weak excess of vertical
    edge energy in the fixed column. We measure it, report prominence, and
    compare against the per-row DP paths from the same rig's calibration.
    """
    rd = Reader()
    prof = []
    n = 0
    for i, f in rd.iter(step=step):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)[ROWS[0]:ROWS[1]]
        prof.append(np.abs(np.diff(g, axis=0)).mean(axis=0))
        n += 1
    prof = np.array(prof)                     # (n, 3072)
    med = np.median(prof, axis=0)
    np.save(p("seamdetect_profile.npy"), med)
    import scipy.ndimage as ndi
    base = ndi.median_filter(med, 151, mode="wrap")
    dev = med - base
    mad = np.median(np.abs(dev)) + 1e-6
    z = dev / mad
    prior = _paths()
    names, xs, off, zs = [], [], [], []
    for s in range(4):
        pc = float(np.median(prior[:, s]))
        w0 = max(0, int(pc) - 120)
        w = z[w0:int(pc) + 121]
        if len(w) == 0:
            continue
        j = int(np.argmax(w))
        names.append(f"s{s}")
        xs.append(w0 + j)
        off.append(w0 + j - pc)
        zs.append(float(w[j]))
    import csv
    with open(p("detect_seams.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seam_id", "prior_x", "detected_x", "offset_px", "prominence_z"])
        for s, nm in enumerate(names):
            w.writerow([nm, float(np.median(prior[:, s])), xs[s], off[s], round(zs[s], 2)])
    print("p2 seam detect (prominence z should be >5 to count as detected):",
          list(zip(names, xs, [round(v, 1) for v in zs])))


def band_indices(paths, seam, rows=ROWS):
    """(h, 2*BAND) integer index arrays for the per-row seam band."""
    y0, y1 = rows
    ys = np.arange(y0, y1)
    xc = paths[y0:y1, seam]
    cols = (xc[:, None] + np.arange(-BAND, BAND)[None, :]).astype(np.int32)
    cols = np.clip(cols, 0, W - 1)
    return ys[:, None].repeat(2 * BAND, 1), cols


# ---------------------------------------------------------------- pass 3
def shift_profile(B, mask, maxdx):
    """mean |B(x) - B(x+d)| over high-gradient pixels, d=0..maxdx."""
    prof = np.full(maxdx + 1, np.nan, np.float32)
    w = B.shape[1]
    for d in range(maxdx + 1):
        if d == 0:
            a, b, m = B, B, mask
        else:
            a, b, m = B[:, :w - d], B[:, d:], mask[:, :w - d]
        mm = m.astype(bool)
        if mm.sum() < 300:
            continue
        prof[d] = float(np.abs(a - b)[mm].mean())
    return prof


def doublet(B):
    """Method 3a: two strongest horizontal-gradient peaks in the band."""
    gx = np.abs(np.diff(B, axis=1))
    prof = gx.mean(axis=0)                     # (W-1,)
    k = np.ones(3, np.float32) / 3.0
    prof = np.convolve(prof, k, mode="same")
    if prof.max() < 1e-3:
        return None
    c = len(prof) // 2
    lo, hi = max(1, c - 34), min(len(prof) - 1, c + 34)
    seg = prof[lo:hi]
    import scipy.signal as ss
    pk, pr = ss.find_peaks(seg, distance=4, prominence=0.02 * seg.max())
    if len(pk) < 2:
        return None
    # pick the pair with best combined prominence, spacing 5..40 px
    best = None
    order = np.argsort(pr["prominences"])[::-1]
    cand = pk[order]
    for i in range(min(6, len(cand))):
        for j in range(i + 1, min(8, len(cand))):
            d = abs(int(cand[j]) - int(cand[i]))
            if 5 <= d <= 40:
                sc = min(pr["prominences"][order[i]], pr["prominences"][order[j]])
                if best is None or sc > best[2]:
                    best = (int(min(cand[i], cand[j])) + lo, d, float(sc))
    if best is None:
        return None
    return best  # x in band coords, spacing, strength


def pass_seams(step=1, maxdx=40):
    paths = _paths()
    ysc = [band_indices(paths, s) for s in range(4)]
    rd = Reader()
    cap = rd.cap
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = []          # frame, seam, dx, dy, resid, contrast, doubled_x, doubled_d
    tstats = {s: [np.zeros((len(ysc[s][0]), 2 * BAND), np.float64),
                  np.zeros((len(ysc[s][0]), 2 * BAND), np.float64)] for s in range(4)}
    gsum = np.zeros(W, np.float64); gsq = np.zeros(W, np.float64)
    gn = 0
    flick = []
    for i in range(rd.n):
        ok, f = cap.read()
        if not ok:
            break
        if i % step:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if g.shape[1] != W:
            g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        flick.append([i, float(g.mean()), float(g.std())])
        # global temporal accumulators (rows 100..668, per column)
        gg = g[100:668]
        gsum += gg.mean(axis=0); gsq += (gg.astype(np.float64) ** 2).mean(axis=0); gn += 1
        # high-frequency emphasis: remove slow vertical gain -> helps tiny ghosts
        for s in range(4):
            ys, cols = ysc[s]
            B = g[ys, cols]                            # (440,128)
            # detrend along x to kill gain ramp, keep edges
            Bx = B - cv2.blur(B, (31, 1))
            gx = np.abs(np.diff(Bx, axis=1))
            thr = np.percentile(gx, 75)
            mask = np.zeros_like(B, np.float32)
            mask[:, 1:] = (gx > thr).astype(np.float32)
            mask[:, 0] = mask[:, 1]
            if mask.sum() < 500 or Bx.std() < 3.0:
                continue
            n0, nn = tstats[s]
            n0 += B; nn += B.astype(np.float64) ** 2
            prof = shift_profile(Bx, mask, maxdx)
            # skip trivial d<4; find best secondary (min residual) and its residual
            valid = np.where(np.isfinite(prof))[0]
            if len(valid) < 6:
                continue
            cand = valid[valid >= 4]
            if len(cand) == 0:
                continue
            j = int(cand[np.nanargmin(prof[cand])])
            # subpixel parabola around j
            dsub = float(j)
            if 0 < j < maxdx and np.isfinite(prof[j - 1]) and np.isfinite(prof[j + 1]):
                a0, a1, a2 = prof[j - 1], prof[j], prof[j + 1]
                den = a0 - 2 * a1 + a2
                if abs(den) > 1e-9:
                    dsub = j + 0.5 * (a0 - a2) / den
            resid = float(prof[j])
            contrast = float(np.abs(Bx[mask > 0]).mean()) + 1e-6
            # dy refinement at integer d
            bestdy, bestr = 0, resid
            for dy in range(-12, 13):
                if dy == 0:
                    a, b = Bx[:, :2 * BAND - j], Bx[:, j:]
                elif dy > 0:
                    a, b = Bx[:-dy, :2 * BAND - j], Bx[dy:, j:]
                else:
                    a, b = Bx[-dy:, :2 * BAND - j], Bx[:dy, j:]
                if a.size < 1000:
                    continue
                r = float(np.abs(a - b).mean())
                if r < bestr:
                    bestr, bestdy = r, dy
            dou = doublet(Bx)
            out.append([i, s, dsub, bestdy, resid / contrast, contrast,
                        dou[0] - BAND + float(paths[ysc[s][0][0, 0], s]) if dou else np.nan,
                        dou[1] if dou else np.nan,
                        dou[2] / contrast if dou else np.nan])
        if i % 100 == 0:
            print(f"  p3 frame {i}", flush=True)
    a = np.array(out, np.float64)
    np.save(p("seam_meas.npy"), a)
    np.savez_compressed(p("temporal_global.npz"), colsum=gsum, colsq=gsq,
                        n=gn, flick=np.array(flick))
    np.savez_compressed(p("temporal_bands.npz"),
                        **{f"s{s}": tstats[s][0] / gn for s in range(4)},
                        **{f"q{s}": tstats[s][1] / gn for s in range(4)},
                        n=gn)
    print(f"p3 seam meas: {len(a)} rows")


# ---------------------------------------------------------------- driver
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("passes", nargs="*", default=["all"])
    a = ap.parse_args()
    ps = a.passes
    if ps == ["all"]:
        ps = ["p1", "p2", "p3"]
    for x in ps:
        if x == "p1":
            pass_motion()
        elif x == "p2":
            pass_seam_detect()
        elif x == "p3":
            pass_seams()
