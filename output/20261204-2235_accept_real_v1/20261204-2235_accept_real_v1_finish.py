#!/usr/bin/env python3
"""Finish the 20261204-2235_accept_real_v1 real-capture acceptance.

The predecessor's collect.py already produced the 8-frame x 3-version metrics
(static + motion).  This script adds the three missing evidence blocks and the
report:

  temporal  100-frame (source 600..699) per-pixel temporal std, A/B/C
  motion    moving-object x seam crossing stills + split measurement
  figures   panos (frames 650 / 400) + 4 seam 2x zooms
  report    report.md / README.md / manifest.json

A/B/C rendering is exactly the numpy replica used by collect.py:
metrics.render_layers (same ROI / LUT / gain) then per-pixel weight fusion.
C is always cropped to common FOV rows 199..966 (== A/B rows 0..767).

Stages write their own artefacts so any one can be re-run alone.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = "/home/a1/hik-4"
AVM = f"{ROOT}/avm_pipeline"
sys.path.insert(0, f"{AVM}/src")
import metrics as M  # noqa: E402  (read-only)

RUN_ID = "20261204-2235_accept_real_v1"
OUT = f"{AVM}/output/{RUN_ID}"
WORK = f"{OUT}/_work"
SRC = f"{AVM}/data/20261204-1730_motion_v1"
RUNS = {
    "A": f"{ROOT}/Calibration/2027-12-4_1_1840",
    "B": f"{AVM}/20261204-2200_alt1n16_v1",
    "C": f"{AVM}/20261204-2030_vfov_v1",
}
VERS = ("A", "B", "C")
C_ROWS = slice(199, 967)          # C common-FOV rows == A/B rows 0..767
H, W = 768, 3072
TEMPORAL = (600, 699)
BAND = 32
SEAM_X = [1922, 2689, 384, 1153]  # analytic seam columns, pairs (0,3),(3,2),(2,1),(1,0)
SEAM_PAIRS = [(0, 3), (3, 2), (2, 1), (1, 0)]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def ensure_dirs():
    for d in (OUT, WORK):
        os.makedirs(d, exist_ok=True)


def jdump(obj, path):
    def san(o):
        if isinstance(o, dict):
            return {k: san(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [san(v) for v in o]
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return san(o.tolist())
        return o
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(san(obj), fh, indent=1, ensure_ascii=False, allow_nan=False)
        fh.write("\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(x, nd=4):
    try:
        v = float(x)
    except Exception:
        return ""
    return "" if not math.isfinite(v) else round(v, nd)


def open_caps():
    caps = [cv2.VideoCapture(f"{SRC}/cam{k}.mp4") for k in range(4)]
    for c in caps:
        c.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return caps


def luma(im):
    return (0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]).astype(np.float32)


def fuse(layers, wt):
    Y = np.zeros(layers[0].shape[:2], np.float32)
    for k in range(4):
        Y += wt[k] * luma(layers[k])
    return Y


def read_frame(f):
    """Sequentially decode source frame f for all 4 cameras (grab-only before f)."""
    caps = open_caps()
    for _ in range(f):
        for c in caps:
            c.grab()
    fr = []
    for c in caps:
        ok, im = c.retrieve()
        if not ok or im is None:
            raise RuntimeError(f"retrieve failed at frame {f}")
        fr.append(im)
    for c in caps:
        c.release()
    return fr


def load_saved_frame(f):
    return [cv2.imread(f"{WORK}/frames/f{f:04d}/cam{k}.png", cv2.IMREAD_COLOR)
            for k in range(4)]


def render_version(ver, frames, run=None, wt=None):
    run = run or M.load_run(RUNS[ver])
    wt = wt if wt is not None else M.normalize_weights(run.rawW)
    layers, oks = M.render_layers(frames, run)
    if ver == "C":
        layers = [l[C_ROWS] for l in layers]
        return layers, wt[:, C_ROWS], run
    return layers, wt, run


# ---------------------------------------------------------------------------
# stage: temporal stability (one worker per version, 100-frame sequential)
# ---------------------------------------------------------------------------
def _temporal_worker(ver):
    cv2.setNumThreads(1)
    run = M.load_run(RUNS[ver])
    wt = M.normalize_weights(run.rawW)
    if ver == "C":
        wt = wt[:, C_ROWS]
    caps = open_caps()
    s = np.zeros((H, W), np.float64)
    ss = np.zeros((H, W), np.float64)
    n = 0
    t0 = time.time()
    for i in range(TEMPORAL[1] + 1):
        for c in caps:
            c.grab()
        if i < TEMPORAL[0]:
            continue
        fr = []
        for c in caps:
            ok, im = c.retrieve()
            if not ok or im is None:
                raise RuntimeError(f"{ver}: retrieve failed at {i}")
            fr.append(im)
        layers, _ = M.render_layers(fr, run)
        if ver == "C":
            layers = [l[C_ROWS] for l in layers]
        Y = fuse(layers, wt)
        s += Y
        ss += Y * Y
        n += 1
    for c in caps:
        c.release()
    mu = s / n
    var = np.maximum(ss / n - mu * mu, 0.0)
    std = np.sqrt(var).astype(np.float32)
    np.save(f"{WORK}/temporal_std_{ver}.npy", std)
    return ver, std, n, time.time() - t0


def stage_temporal(workers=3):
    ensure_dirs()
    t0 = time.time()
    npys = [f"{WORK}/temporal_std_{v}.npy" for v in VERS]
    if os.environ.get("TEMPORAL_FORCE") != "1" and all(os.path.isfile(p) for p in npys):
        print("[temporal] reusing existing std npy (set TEMPORAL_FORCE=1 to redo)", flush=True)
        res = [(v, np.load(p), 0, 0.0) for v, p in zip(VERS, npys)]
    else:
        with Pool(workers) as pool:
            res = pool.map(_temporal_worker, VERS)
    for ver, std, n, dt in res:
        print(f"[temporal] {ver}: {n} frames in {dt:.0f}s  full median "
              f"{np.median(std):.3f} p95 {np.percentile(std, 95):.3f}", flush=True)

    # seam path medians (B/C) for an "own seam" sanity band
    own = {}
    for ver in VERS:
        p = f"{RUNS[ver]}/seam_paths.npy"
        if os.path.isfile(p):
            sp = np.load(p)
            own[ver] = [float(np.median(sp[:, i])) for i in range(4)]
        else:
            own[ver] = [float(x) for x in SEAM_X]  # A: analytic soft weights

    rows = []
    for ver in VERS:
        std = np.load(f"{WORK}/temporal_std_{ver}.npy")
        full_med = float(np.median(std))
        full_p95 = float(np.percentile(std, 95))
        # column representative = median over rows of per-pixel temporal std
        rows.append({"version": ver, "scope": "full", "seam_x": "",
                     "col_std_median": "", "col_std_p95": "", "col_std_max": "",
                     "full_std_median": round(full_med, 4),
                     "full_std_p95": round(full_p95, 4),
                     "columns": W, "pixels": int(std.size)})
        for p, sx in enumerate(SEAM_X):
            cols = (np.arange(sx - BAND, sx + BAND + 1)) % W
            col_med = np.median(std[:, cols], axis=0)
            rows.append({"version": ver, "scope": f"seam{p}", "seam_x": sx,
                         "col_std_median": round(float(np.median(col_med)), 4),
                         "col_std_p95": round(float(np.percentile(col_med, 95)), 4),
                         "col_std_max": round(float(col_med.max()), 4),
                         "full_std_median": round(full_med, 4),
                         "full_std_p95": round(full_p95, 4),
                         "columns": int(cols.size), "pixels": int(std[:, cols].size)})
    csv_path = f"{OUT}/{RUN_ID}_temporal_stability.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # own-seam sanity numbers (reported in the md, not part of the fixed CSV)
    own_rows = []
    for ver in VERS:
        std = np.load(f"{WORK}/temporal_std_{ver}.npy")
        for p, sx in enumerate(own[ver]):
            cols = (np.arange(round(sx) - BAND, round(sx) + BAND + 1)) % W
            col_med = np.median(std[:, cols], axis=0)
            own_rows.append({"version": ver, "seam": p, "seam_x_own": round(sx, 1),
                             "col_std_median": round(float(np.median(col_med)), 4),
                             "col_std_p95": round(float(np.percentile(col_med, 95)), 4),
                             "col_std_max": round(float(col_med.max()), 4)})
    jdump({"note": "band centred on each version's own seam_paths median x "
                   "(A has analytic soft weights); for B/C the DP seam moves up to "
                   "~1 band width away from the analytic x",
           "rows": own_rows}, f"{WORK}/temporal_own_seam.json")

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, 5.4), dpi=150)
    colors = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    for ver in VERS:
        std = np.load(f"{WORK}/temporal_std_{ver}.npy")
        curve = np.median(std, axis=0)
        k = np.ones(9) / 9.0
        smooth = np.convolve(curve, k, mode="same")
        ax.plot(np.arange(W), smooth, color=colors[ver], lw=1.1,
                label=f"{ver}  full pix-std: med {np.median(std):.2f}, p95 {np.percentile(std,95):.2f}")
    for sx in SEAM_X:
        ax.axvline(sx, color="0.35", ls="--", lw=0.9)
        ax.text(sx - 8, ax.get_ylim()[1] * 0.97, f"seam {sx}", rotation=90,
                va="top", ha="right", fontsize=8, color="0.35")
    ax.set_xlabel("panorama column x (3072 wide)")
    ax.set_ylabel("temporal std of fused luma (100 frames, 600..699)")
    ax.set_ylim(0.6, None)
    ax.set_title("temporal stability, per-column median over rows (9-col moving average)")
    ax.set_xlim(0, W - 1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=9,
              frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{RUN_ID}_temporal_std.png")
    plt.close(fig)
    print(f"[temporal] csv + png written in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# stage: motion crossings
# ---------------------------------------------------------------------------
def _bg_worker(args):
    """Decode one contiguous chunk; return every-10th half-res fused luma and
    per-camera half-res luma (B run) as uint8 arrays."""
    w, i0, i1 = args
    cv2.setNumThreads(2)
    run = M.load_run(RUNS["B"])
    wt = M.normalize_weights(run.rawW)
    caps = open_caps()
    samples = []
    for i in range(i1):
        for c in caps:
            c.grab()
        if i < i0:
            continue
        if i % 10 != 0:
            continue
        fr = []
        for c in caps:
            ok, im = c.retrieve()
            if not ok or im is None:
                raise RuntimeError(f"bg retrieve failed at {i}")
            fr.append(im)
        layers, _ = M.render_layers(fr, run)
        Y = fuse(layers, wt)
        samples.append({
            "frame": i,
            "pano": cv2.resize(Y, (W // 2, H // 2), interpolation=cv2.INTER_AREA).astype(np.uint8),
            "cams": [cv2.resize(luma(layers[k]), (W // 2, H // 2),
                                interpolation=cv2.INTER_AREA).astype(np.uint8)
                     for k in range(4)],
        })
    for c in caps:
        c.release()
    return w, samples


def stage_motion(max_cross=4, workers=4):
    ensure_dirs()
    t0 = time.time()
    bounds = np.linspace(0, 900, workers + 1).astype(int)
    with Pool(workers) as pool:
        res = pool.map(_bg_worker, [(i, int(bounds[i]), int(bounds[i + 1]))
                                    for i in range(workers)])
    samples = []
    for _, ss in sorted(res):
        samples.extend(ss)
    samples.sort(key=lambda s: s["frame"])
    frames = [s["frame"] for s in samples]
    print(f"[motion] background samples: {len(samples)} frames, "
          f"{frames[0]}..{frames[-1]} in {time.time()-t0:.0f}s", flush=True)

    pano_stack = np.stack([s["pano"] for s in samples])          # (N,384,1536) u8
    bg = np.median(pano_stack, axis=0).astype(np.float32)        # H/2, W/2
    del pano_stack
    cam_med = {}
    for k in range(4):
        st = np.stack([s["cams"][k] for s in samples])
        cam_med[k] = np.median(st, axis=0).astype(np.float32)
        del st
    print("[motion] temporal medians done", flush=True)

    # candidates: fused foreground overlapping seam +-32 full-res (16 half-res)
    cand = []
    for s in samples:
        fg = np.abs(s["pano"].astype(np.float32) - bg) > 25.0
        for p, sx in enumerate(SEAM_X):
            hx = sx // 2
            c0, c1 = hx - BAND // 2, hx + BAND // 2 + 1
            cols = np.arange(c0, c1) % (W // 2)
            cnt = int(fg[:, cols].sum())
            nb = int(fg.sum())
            if cnt > 60:
                cand.append({"frame": s["frame"], "seam": p, "overlap_px_half": cnt,
                             "fg_px_half": nb})
    cand.sort(key=lambda c: -c["overlap_px_half"])
    motion_windows = [(77, 267), (343, 492), (560, 900)]
    picked, seen = [], set()
    for c in cand:
        if c["frame"] in seen:
            continue
        if any(a <= c["frame"] <= b for a, b in motion_windows):
            picked.append(c)
            seen.add(c["frame"])
        if len(picked) >= max_cross:
            break
    if len(picked) < 3:
        for c in cand:
            if c["frame"] not in seen:
                picked.append(c)
                seen.add(c["frame"])
            if len(picked) >= 3:
                break
    picked.sort(key=lambda c: c["frame"])
    print(f"[motion] picked: {[(c['frame'], c['seam'], c['overlap_px_half']) for c in picked]}",
          flush=True)

    # render picked frames (sequential decode) and write 1:1 A|B|C strips
    measurements = []
    by_frame = {s["frame"]: s for s in samples}
    for c in picked:
        f, p = c["frame"], c["seam"]
        fr = read_frame(f)
        panos, layer_full, run_cache = {}, {}, {}
        for ver in VERS:
            layers, wtv, run = render_version(ver, fr)
            Y = fuse(layers, wtv)
            if ver == "C":
                # C is common-FOV only; pad back to 768 rows for the side-by-side
                Yp = np.zeros((H, W), np.float32)
                Yp[:] = Y
                Y = Yp
            panos[ver] = Y
            layer_full[ver] = layers
            run_cache[ver] = run
        sx = SEAM_X[p]
        cols = (np.arange(sx - 160, sx + 160)) % W
        tiles = []
        for ver in VERS:
            strip = panos[ver][:, cols]
            img = np.clip(strip, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            bar = np.full((28, img.shape[1], 3), 32, np.uint8)
            cv2.putText(bar, f"{ver}  f{f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 1, cv2.LINE_AA)
            img = np.vstack([bar, img])
            cv2.line(img, (160, 0), (160, img.shape[0] - 1), (0, 0, 255), 1)
            tiles.append(img)
        cv2.imwrite(f"{OUT}/{RUN_ID}_crossing_f{f:03d}_seam{p}_1to1.png",
                    np.hstack(tiles))
        print(f"[motion] strip f{f} seam{p} written", flush=True)

        # split measurement: full-res per-camera layers vs upsampled temporal medians
        a, b = SEAM_PAIRS[p]
        band = np.arange(max(0, sx - 240), min(W, sx + 240))
        res = {}
        for cam in (a, b):
            L = layer_full["B"][cam]
            Lm = cv2.resize(cam_med[cam], (W, H), interpolation=cv2.INTER_LINEAR)
            fg = (np.abs(luma(L) - Lm) > 18.0).astype(np.uint8)
            fg[:, [x for x in range(W) if x not in set(band.tolist())]] = 0
            n, lab, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
            best = None
            for j in range(1, n):
                area = stats[j, cv2.CC_STAT_AREA]
                if area < 200:
                    continue
                cx, cy = cents[j]
                d = abs(cx - sx)
                if best is None or d < best[0]:
                    best = (d, cx, cy, area)
            res[cam] = best
        split = None
        dy = None
        if res[a] and res[b]:
            split = abs(res[a][1] - res[b][1])
            dy = abs(res[a][2] - res[b][2])
        measurements.append({
            "frame": f, "seam": p, "pair": f"{a}-{b}", "seam_x": sx,
            "overlap_px_half": c["overlap_px_half"],
            "cam_a": a, "cam_b": b,
            "centroid_a_px": None if not res[a] else round(res[a][1], 1),
            "centroid_b_px": None if not res[b] else round(res[b][1], 1),
            "centroid_a_y": None if not res[a] else round(res[a][2], 1),
            "centroid_b_y": None if not res[b] else round(res[b][2], 1),
            "area_a_px": None if not res[a] else int(res[a][3]),
            "area_b_px": None if not res[b] else int(res[b][3]),
            "split_px": None if split is None else round(split, 1),
            "split_dy_px": None if dy is None else round(dy, 1),
        })
        print(f"[motion] f{f} seam{p} split_px={split}", flush=True)

    jdump({
        "method": "background = temporal median of 90 frames (every 10th); "
                  "foreground = |fused - median| > 25 at half res; candidate = fg "
                  "overlap with seam +-32 full-res. split = |x_centroid(cam_a layer) "
                  "- x_centroid(cam_b layer)| from the largest fg component within "
                  "seam +-240 px, full-res, per-camera temporal median background.",
        "candidates_top": cand[:12],
        "measurements": measurements,
    }, f"{WORK}/crossing.json")
    print(f"[motion] done in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# stage: figures
# ---------------------------------------------------------------------------
def stage_figures():
    ensure_dirs()
    for f in (650, 400):
        fr = load_saved_frame(f) if os.path.isdir(f"{WORK}/frames/f{f:04d}") else read_frame(f)
        for ver in VERS:
            layers, wtv, _ = render_version(ver, fr)
            P = np.zeros((H, W, 3), np.float32)
            for k in range(4):
                P += wtv[k][..., None] * layers[k]
            img = np.clip(np.rint(P), 0, 255).astype(np.uint8)
            cv2.imwrite(f"{OUT}/{RUN_ID}_pano_frame{f}_{ver}.png", img)
        print(f"[figures] pano frame {f} done", flush=True)

    fr = load_saved_frame(650)
    panos = {}
    for ver in VERS:
        layers, wtv, _ = render_version(ver, fr)
        P = np.zeros((H, W, 3), np.float32)
        for k in range(4):
            P += wtv[k][..., None] * layers[k]
        panos[ver] = np.clip(np.rint(P), 0, 255).astype(np.uint8)
    for p, sx in enumerate(SEAM_X):
        cols = (np.arange(sx - 160, sx + 160)) % W
        tiles = []
        for ver in VERS:
            crop = panos[ver][:, cols]
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
            bar = np.full((30, crop.shape[1], 3), 32, np.uint8)
            cv2.putText(bar, f"{ver}  seam{p}  x={sx}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(np.vstack([bar, crop]))
        cv2.imwrite(f"{OUT}/{RUN_ID}_seam{p}_zoom2x_3way.png", np.vstack(tiles))
        print(f"[figures] seam{p} zoom done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["temporal", "motion", "figures"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "temporal":
        stage_temporal()
    elif a.stage == "motion":
        stage_motion(workers=a.workers)
    elif a.stage == "figures":
        stage_figures()
    print(f"[done] {a.stage} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
