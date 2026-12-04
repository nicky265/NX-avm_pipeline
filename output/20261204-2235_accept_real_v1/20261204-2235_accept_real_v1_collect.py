#!/usr/bin/env python3
"""20261204-2235_accept_real_v1 — real-capture acceptance harness (A/B/C).

Renders 8 fixed frames from the 2026-12-04 17:30 motion capture through the
numpy replica of the C++ stitcher (``metrics.render_layers``), evaluates
metrics.evaluate's metric set, and adds the two things only real video can
measure: temporal stability and moving-object seam crossings.

Stages (each writes its own artefacts so any step can be re-run alone):
  prepare   sequential decode of all 900 frames -> 8 frames on disk + frames.json
  metrics   per (frame, version) metrics -> _metrics_per_frame.csv + summary
  temporal  frames 600..699 -> _temporal_stability.csv + _temporal_std.png
  motion    foreground vs seam overlap -> crossing stills
  figures   panos + seam zooms
  report    _report.md, README.md, manifest.json

Usage:
  python3 20261204-2235_accept_real_v1_collect.py all
  python3 20261204-2235_accept_real_v1_collect.py metrics
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = "/home/a1/hik-4"
AVM = f"{ROOT}/avm_pipeline"
sys.path.insert(0, f"{AVM}/src")
import metrics as M  # noqa: E402  (read-only use, file is not modified)

RUN_ID = "20261204-2235_accept_real_v1"
OUT = f"{AVM}/output/{RUN_ID}"
WORK = f"{OUT}/_work"
SRC = f"{AVM}/data/20261204-1730_motion_v1"
RUNS = {
    "A": f"{ROOT}/Calibration/2027-12-4_1_1840",      # old LUT sigma35, no gain
    "B": f"{AVM}/20261204-2200_alt1n16_v1",           # geom+gain+DP seam N=16
    "C": f"{AVM}/20261204-2030_vfov_v1",              # 3072x1166, N=16
}
REF = f"{AVM}/20261204-1405_geom_v1"                  # fixed M6 truth
VERS = ("A", "B", "C")
# (source frame, segment) — the frozen acceptance set
FRAMES = [(30, "static"), (120, "static"), (650, "static"), (820, "static"),
          (200, "motion"), (400, "motion"), (480, "motion"), (573, "motion")]
N_SRC = 900
# Analytic equal-weight seam columns at row 384 (pairs (0,3),(3,2),(2,1),(1,0)).
SEAM_X = [1922, 2689, 384, 1153]
SEAM_PAIRS = [(0, 3), (3, 2), (2, 1), (1, 0)]
C_ROWS = slice(199, 967)          # C rows that equal A/B rows 0..767
TEMPORAL = (600, 699)
BAND = 32


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    for d in (OUT, WORK, f"{WORK}/frames", f"{WORK}/raw", f"{WORK}/tmp"):
        os.makedirs(d, exist_ok=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _san(o):
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    return o


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_san(obj), f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def fnum(x):
    try:
        v = float(x)
    except Exception:
        return ""
    return "" if not math.isfinite(v) else round(v, 4)


def luma(im: np.ndarray) -> np.ndarray:
    return (0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]).astype(np.float32)


def open_caps():
    caps = [cv2.VideoCapture(f"{SRC}/cam{k}.mp4") for k in range(4)]
    for c in caps:
        c.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return caps


def retrieve(caps):
    out = []
    for c in caps:
        ok, im = c.retrieve()
        if not ok or im is None:
            raise RuntimeError("retrieve failed")
        out.append(im)
    return out


def grab(caps) -> None:
    for c in caps:
        c.grab()


def frame_path(f: int, k: int) -> str:
    return f"{WORK}/frames/f{f:04d}/cam{k}.png"


def load_frame(f: int):
    return [cv2.imread(frame_path(f, k), cv2.IMREAD_COLOR) for k in range(4)]


# ---------------------------------------------------------------------------
# stage: prepare (one sequential pass, 8 frames, stats, seek verification)
# ---------------------------------------------------------------------------
def stage_prepare() -> None:
    """One sequential pass: stats for the 8 frames, save them, verify seek."""
    ensure_dirs()
    targets = {f for f, _ in FRAMES}
    need = set()
    for f in targets:
        for n in (f - 1, f, f + 1):
            if 0 <= n < N_SRC:
                need.add(n)
    for f in targets:
        os.makedirs(f"{WORK}/frames/f{f:04d}", exist_ok=True)

    stats, small = {}, {}
    caps = open_caps()
    prev_luma, prev_idx = None, -1
    for i in range(N_SRC):
        grab(caps)
        if i not in need:
            continue
        fr = retrieve(caps)
        Y = [luma(im) for im in fr]
        rec = {"mean_cam": [float(y.mean()) for y in Y]}
        if prev_idx == i - 1 and prev_luma is not None:
            rec["diff_cam"] = [float(np.mean(np.abs(Y[k] - prev_luma[k]))) for k in range(4)]
        stats[i] = rec
        # quarter-resolution luma kept only for the seek comparison
        small[i] = [cv2.resize(y, (460, 460), interpolation=cv2.INTER_AREA) for y in Y]
        if i in targets:
            for k in range(4):
                cv2.imwrite(frame_path(i, k), fr[k])
        prev_luma, prev_idx = Y, i
    for c in caps:
        c.release()

    # POS_FRAMES seek vs sequential truth (nearest of f-1,f,f+1 by quarter-res MAD)
    seek_caps = open_caps()
    seek_check = {}
    for f in sorted(targets):
        for c in seek_caps:
            c.set(cv2.CAP_PROP_POS_FRAMES, f)
        fr = retrieve(seek_caps)
        Y = [cv2.resize(luma(im), (460, 460), interpolation=cv2.INTER_AREA) for im in fr]
        best, best_mad, mad0 = None, None, None
        for off in (-2, -1, 0, 1, 2):
            n = f + off
            if n not in small:
                continue
            mad = float(np.mean([np.mean(np.abs(Y[k] - small[n][k])) for k in range(4)]))
            if off == 0:
                mad0 = mad
            if best_mad is None or mad < best_mad:
                best, best_mad = off, mad
        seek_check[f] = {"best_offset": best, "mad_at_seek": round(mad0, 4),
                         "mad_at_best": round(best_mad, 4), "ok": best == 0}
    for c in seek_caps:
        c.release()

    frames = []
    for f, seg in FRAMES:
        s = stats[f]
        frames.append({
            "frame": f, "segment": seg,
            "source": f"{SRC}/cam{{0,1,2,3}}.mp4",
            "mean_luma_per_camera": [round(v, 3) for v in s["mean_cam"]],
            "mean_luma": round(float(np.mean(s["mean_cam"])), 3),
            "frame_diff_per_camera": [round(v, 3) for v in s.get("diff_cam", [])],
            "frame_diff": round(float(np.mean(s["diff_cam"])), 3) if s.get("diff_cam") else None,
            "seek_check": seek_check[f],
        })
    jdump({
        "run_id": RUN_ID, "source": SRC, "n_source_frames": N_SRC, "fps": 10.0,
        "resolution": [1840, 1840], "roi": [616, 104, 1840, 1840],
        "note": "fixed acceptance frame set: 4 static + 4 motion. mean_luma = mean over "
                "the 4 cameras of mean luma (0.114B+0.587G+0.299R). frame_diff = "
                "mean |Y(n)-Y(n-1)| averaged over cameras. seek_check compares a "
                "CAP_PROP_POS_FRAMES seek read with the sequential frame (quarter-res MAD).",
        "frames": frames, "seam_x_analytic": SEAM_X,
    }, f"{OUT}/frames.json")
    print(f"[prepare] saved; seek offsets {[e['seek_check']['best_offset'] for e in frames]}",
          flush=True)


# ---------------------------------------------------------------------------
# stage: metrics (2 worker processes; one task = frame x version)
# ---------------------------------------------------------------------------
_W = {}


def _worker_init():
    cv2.setNumThreads(1)
    _W["runs"] = {v: M.load_run(RUNS[v]) for v in VERS}
    _W["ref"] = M.load_run(REF)
    _W["mv"] = {v: M.strict_map_valid(_W["runs"][v]) for v in VERS}
    _W["wt"] = {v: M.normalize_weights(_W["runs"][v].rawW) for v in VERS}


def _ctx_for(ver: str, frames):
    run = _W["runs"][ver]
    layers, oks = M.render_layers(frames, run)
    if ver == "C":
        H, W = 768, 3072
        layers = [l[C_ROWS] for l in layers]
        oks = [o[C_ROWS] for o in oks]
        rawW = run.rawW[:, C_ROWS]
        mv = _W["mv"][ver][:, C_ROWS]
        sp = run.seam_paths[C_ROWS] if run.seam_paths is not None else None
    else:
        H, W = run.H, run.W
        rawW = run.rawW
        mv = _W["mv"][ver]
        sp = run.seam_paths
    focal = W / (2.0 * math.pi)
    ctx = M.build_context(layers, oks, rawW, run.calibs, W, H, focal,
                          seam_paths=sp, map_valid=mv)
    return run, ctx, layers, oks, rawW, mv


def _m7_p50(ctx) -> float:
    """Same residual definition as metrics.metric_M7, 50th percentile."""
    W, H = ctx.W, ctx.H
    band = ctx.ref_band02
    a, b, _, _ = M.top_pair(ctx.ref_w)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Yp = M.luma_bgr(ctx.P)
    Ya = M.luma_bgr(M.take_layers(L, a))
    Yb = M.luma_bgr(M.take_layers(L, b))
    va = M.take_layers(ctx.map_valid.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    vb = M.take_layers(ctx.map_valid.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    oa = M.take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ob = M.take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    rel = np.stack([M.reliable(x) for x in ctx.layers])
    ra = M.take_layers(rel.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    rb = M.take_layers(rel.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    m = band & va & vb & oa & ob & ra & rb & M.reliable(ctx.P)
    if not m.any():
        return float("nan")
    D = np.minimum(np.abs(Yp - Ya), np.abs(Yp - Yb))
    return float(np.percentile(D[m].astype(np.float64), 50))


def _task(args):
    f, ver = args
    t0 = time.time()
    frames = load_frame(f)
    run, ctx, layers, oks, rawW, mv = _ctx_for(ver, frames)
    m1 = M.metric_M1(ctx)
    m1s = M.metric_M1_star(ctx)
    m2 = M.metric_M2(ctx)
    m3 = M.metric_M3(ctx)
    m3o = M.metric_M3_onpath(ctx)
    m3c = M.metric_M3c(ctx)
    M.attach_truth(ctx, frames, _W["ref"])
    m6 = M.metric_M6(ctx, None)
    m7 = M.metric_M7(ctx)
    p50 = _m7_p50(ctx)
    seg = dict(FRAMES)[f]
    rec = {
        "frame": f, "segment": seg, "version": ver,
        "M1_mean": m1.get("mean"), "M1_p90": m1.get("p90"), "M1_n": m1.get("n"),
        "M1star_band": m1s.get("band"),
        "M2_frac": m2.get("frac"),
        "M3a_step_p50": m3.get("a_step_p50"), "M3a_step_p95": m3.get("a_step_p95"),
        "M3_onpath_step_p50": m3o.get("step_p50"), "M3_onpath_step_p95": m3o.get("step_p95"),
        "M3_onpath_rows_gt30": m3o.get("rows_gt30"),
        "M3c_shift_p50": m3c.get("shift_p50"), "M3c_shift_p90": m3c.get("shift_p90"),
        "M3c_dy_p50": m3c.get("dy_p50"),
        "M3c_resid_zero_p50": m3c.get("resid_zero_p50"),
        "M3c_resid_best_p50": m3c.get("resid_best_p50"),
        "M3c_explained_frac": m3c.get("explained_frac"),
        "M6_psnr": m6.get("psnr"), "M6_ssim": m6.get("ssim"),
        "M7_residual_p50": p50, "M7_residual_p95": m7.get("residual_p95"),
        "M7_residual_mean": m7.get("residual_mean"), "M7_ghost_ratio": m7.get("ghost_ratio"),
        "per_seam": m3c.get("per_seam"),
        "flags": sorted(set(ctx.flags)),
        "seconds": round(time.time() - t0, 2),
    }
    return rec


def stage_metrics(workers: int = 2) -> None:
    ensure_dirs()
    tasks = [(f, v) for v in VERS for f, _ in FRAMES]
    t0 = time.time()
    with Pool(workers, initializer=_worker_init) as pool:
        for rec in pool.imap_unordered(_task, tasks):
            jdump(rec, f"{WORK}/raw/f{rec['frame']:04d}_{rec['version']}.json")
            print(f"[metrics] f{rec['frame']} {rec['version']} "
                  f"{rec['seconds']}s M7p50={fnum(rec['M7_residual_p50'])}", flush=True)
    print(f"[metrics] {len(tasks)} tasks in {time.time() - t0:.0f}s", flush=True)

    recs = []
    for v in VERS:
        for f, _ in FRAMES:
            with open(f"{WORK}/raw/f{f:04d}_{v}.json", encoding="utf-8") as fh:
                recs.append(json.load(fh))
    cols = ["frame", "segment", "version", "M1_mean", "M1_p90", "M1star_band", "M2_frac",
            "M3a_step_p50", "M3a_step_p95", "M3_onpath_step_p50", "M3_onpath_step_p95",
            "M3c_shift_p50", "M3c_shift_p90", "M3c_dy_p50", "M3c_resid_zero_p50",
            "M3c_resid_best_p50", "M3c_explained_frac", "M6_psnr",
            "M7_residual_p50", "M7_residual_p95", "M7_residual_mean"]
    with open(f"{OUT}/{RUN_ID}_metrics_per_frame.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in recs:
            w.writerow([r["frame"], r["segment"], r["version"]] +
                       [fnum(r[c]) for c in cols[3:]])

    with open(f"{OUT}/{RUN_ID}_metrics_per_seam.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "frame", "segment", "seam", "pair", "mid_deg",
                    "shift_p50", "shift_p90", "dx_p50", "dy_p50", "resid_zero_p50",
                    "resid_best_p50", "explained_frac", "rows"])
        for r in recs:
            for s in r["per_seam"] or []:
                w.writerow([r["version"], r["frame"], r["segment"], s["seam"],
                            "-".join(str(x) for x in s["pair"]), fnum(s["mid_deg"]),
                            fnum(s["shift_p50"]), fnum(s["shift_p90"]), fnum(s["dx_p50"]),
                            fnum(s["dy_p50"]), fnum(s["resid_zero_p50"]),
                            fnum(s["resid_best_p50"]), fnum(s["explained_frac"]), s["rows"]])

    # ---- summary ----
    key_metrics = ["M1_mean", "M1star_band", "M2_frac", "M3a_step_p95",
                   "M3_onpath_step_p95", "M3c_shift_p50", "M3c_resid_zero_p50",
                   "M3c_resid_best_p50", "M3c_explained_frac", "M6_psnr",
                   "M7_residual_p50", "M7_residual_p95"]
    means = {v: {seg: {} for seg in ("static", "motion")} for v in VERS}
    rng = {v: {seg: {} for seg in ("static", "motion")} for v in VERS}
    for v in VERS:
        for seg in ("static", "motion"):
            sel = [r for r in recs if r["version"] == v and r["segment"] == seg]
            for c in key_metrics:
                vals = [float(r[c]) for r in sel if r[c] is not None and math.isfinite(float(r[c]))]
                if not vals:
                    continue
                means[v][seg][c] = round(float(np.mean(vals)), 3)
                rng[v][seg][c] = (round(float(np.min(vals)), 3), round(float(np.max(vals)), 3))
    with open(f"{OUT}/{RUN_ID}_metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"means": means, "min_max": rng}, fh, indent=1, ensure_ascii=False)
    lines = ["# metric summary — static vs motion segments", ""]
    for seg in ("static", "motion"):
        lines += [f"## {seg} segment (frames " +
                  ", ".join(str(f) for f, s in FRAMES if s == seg) + ")", "",
                  "| metric | " + " | ".join(f"{v} mean [min,max]" for v in VERS) + " |",
                  "|" + "---|" * (len(VERS) + 1)]
        for c in key_metrics:
            row = [c]
            for v in VERS:
                if c in means[v][seg]:
                    lo, hi = rng[v][seg][c]
                    row.append(f"{means[v][seg][c]} [{lo}, {hi}]")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    with open(f"{OUT}/{RUN_ID}_metrics_summary.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("[metrics] csv + summary written", flush=True)


# ---------------------------------------------------------------------------
# stage: temporal stability (frames 600..699, one sequential pass)
# ---------------------------------------------------------------------------
def stage_temporal() -> None:
    ensure_dirs()
    runs = {v: M.load_run(RUNS[v]) for v in VERS}
    wt = {v: M.normalize_weights(runs[v].rawW) for v in VERS}
    n = TEMPORAL[1] - TEMPORAL[0] + 1
    acc = {v: [np.zeros((768, 3072), np.float64), np.zeros((768, 3072), np.float64)]
           for v in VERS}
    caps = open_caps()
    t0 = time.time()
    for i in range(TEMPORAL[1] + 1):
        grab(caps)
        if i < TEMPORAL[0]:
            continue
        fr = retrieve(caps)
        for v in VERS:
            layers, _ = M.render_layers(fr, runs[v])
            if v == "C":
                layers = [l[C_ROWS] for l in layers]
                w = wt[v][:, C_ROWS]
            else:
                w = wt[v]
            Y = np.zeros((768, 3072), np.float32)
            for k in range(4):
                Y += w[k] * luma(layers[k])
            a = acc[v]
            a[0] += Y
            a[1] += Y * Y
        if (i - TEMPORAL[0]) % 20 == 0:
            print(f"[temporal] frame {i} {time.time() - t0:.0f}s", flush=True)
    for c in caps:
        c.release()

    std = {}
    for v in VERS:
        mu = acc[v][0] / n
        var = np.maximum(acc[v][1] / n - mu * mu, 0.0)
        std[v] = np.sqrt(var).astype(np.float32)
        print(f"[temporal] {v} full median {np.median(std[v]):.3f} "
              f"p95 {np.percentile(std[v], 95):.3f}", flush=True)
    np.savez_compressed(f"{WORK}/temporal_std.npz", **{v: std[v] for v in VERS})

    rows = []
    for v in VERS:
        s = std[v]
        rows.append({"version": v, "scope": "full", "seam_x": "",
                     "columns": s.shape[1], "pixels": int(s.size),
                     "std_median": round(float(np.median(s)), 4),
                     "std_p95": round(float(np.percentile(s, 95)), 4),
                     "pixel_std_median": round(float(np.median(s)), 4),
                     "pixel_std_p95": round(float(np.percentile(s, 95)), 4)})
        for p, sx in enumerate(SEAM_X):
            cols = (np.arange(sx - BAND, sx + BAND + 1)) % s.shape[1]
            band = s[:, cols]
            col_med = np.median(band, axis=0)
            rows.append({"version": v, "scope": f"seam{p}", "seam_x": sx,
                         "columns": int(cols.size), "pixels": int(band.size),
                         "std_median": round(float(np.median(col_med)), 4),
                         "std_p95": round(float(np.percentile(col_med, 95)), 4),
                         "pixel_std_median": round(float(np.median(band)), 4),
                         "pixel_std_p95": round(float(np.percentile(band, 95)), 4)})
    with open(f"{OUT}/{RUN_ID}_temporal_stability.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # plot: per-column median over rows, 9-column smoothing
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)
    colors = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    for v in VERS:
        curve = np.median(std[v], axis=0)
        k = np.ones(9) / 9.0
        smooth = np.convolve(curve, k, mode="same")
        ax.plot(smooth, color=colors[v], lw=1.1,
                label=f"{v} (median {np.median(std[v]):.2f})")
    for sx in SEAM_X:
        ax.axvline(sx, color="0.35", ls="--", lw=0.9)
        ax.text(sx, ax.get_ylim()[1] * 0.96, f"seam {sx}", rotation=90,
                va="top", ha="right", fontsize=8, color="0.35")
    ax.set_xlabel("panorama column x (3072 wide)")
    ax.set_ylabel("temporal std of luma (100 frames, 600..699)")
    ax.set_title("temporal stability, median over rows per column (9-col smoothed)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{RUN_ID}_temporal_std.png")
    plt.close(fig)
    print("[temporal] csv + png written", flush=True)


# ---------------------------------------------------------------------------
# stage: motion crossings
# ---------------------------------------------------------------------------
def stage_motion(max_cross: int = 4) -> None:
    ensure_dirs()
    run_b = M.load_run(RUNS["B"])
    wt_b = M.normalize_weights(run_b.rawW)
    xs = np.arange(3072)
    # 1) 90 sampled frames (every 10th): fused luma at half resolution + camera
    #    layers for the first 30 samples (background median in layer space).
    bg_stack, cam_bg = [], {k: [] for k in range(4)}
    caps = open_caps()
    t0 = time.time()
    sampled = list(range(0, N_SRC, 10))
    for idx, i in enumerate(range(N_SRC)):
        grab(caps)
        if i % 10 != 0:
            continue
        fr = retrieve(caps)
        layers, _ = M.render_layers(fr, run_b)
        Y = np.zeros((768, 3072), np.float32)
        for k in range(4):
            Y += wt_b[k] * luma(layers[k])
        Yh = cv2.resize(Y, (1536, 384), interpolation=cv2.INTER_AREA)
        bg_stack.append(Yh.astype(np.uint8))
        if len(cam_bg[0]) < 30:
            for k in range(4):
                cam_bg[k].append(cv2.resize(luma(layers[k]), (1536, 384),
                                            interpolation=cv2.INTER_AREA))
        if idx % 30 == 0:
            print(f"[motion] bg frame {i} {time.time() - t0:.0f}s", flush=True)
    for c in caps:
        c.release()
    bg = np.median(np.stack(bg_stack), axis=0).astype(np.float32)
    cam_med = {k: np.median(np.stack(cam_bg[k]), axis=0).astype(np.float32) for k in range(4)}
    print(f"[motion] background median from {len(bg_stack)} frames", flush=True)

    # 2) foreground vs seam band overlap on the sampled frames
    cand = []
    for idx, i in enumerate(sampled):
        fg = np.abs(bg_stack[idx].astype(np.float32) - bg) > 25.0
        for p, sx in enumerate(SEAM_X):
            c0, c1 = sx // 2 - BAND // 2, sx // 2 + BAND // 2 + 1
            cols = np.arange(c0, c1) % 1536
            cnt = int(fg[:, cols].sum())
            if cnt > 60:
                cand.append((i, p, cnt))
    cand.sort(key=lambda t: -t[2])
    # prefer distinct frames inside the known motion windows
    motion_windows = [(77, 267), (343, 492), (573, 573)]
    picked = []
    for i, p, cnt in cand:
        if i in [x[0] for x in picked]:
            continue
        if any(a <= i <= b for a, b in motion_windows):
            picked.append((i, p, cnt))
        if len(picked) >= max_cross:
            break
    if len(picked) < 3:
        for i, p, cnt in cand:
            if i not in [x[0] for x in picked]:
                picked.append((i, p, cnt))
            if len(picked) >= 3:
                break
    print(f"[motion] crossing candidates: {picked}", flush=True)

    # 3) render A/B/C for each crossing frame; 1:1 strips + split measurement
    results = []
    runs = {v: M.load_run(RUNS[v]) for v in VERS}
    wt = {v: M.normalize_weights(runs[v].rawW) for v in VERS}
    for f, p, cnt in picked:
        caps = open_caps()
        for _ in range(f + 1):
            grab(caps)
        fr = retrieve(caps)
        for c in caps:
            c.release()
        panos, layerY = {}, {}
        for v in VERS:
            layers, _ = M.render_layers(fr, runs[v])
            if v == "C":
                layers = [l[C_ROWS] for l in layers]
                w = wt[v][:, C_ROWS]
            else:
                w = wt[v]
            Y = np.zeros((768, 3072), np.float32)
            for k in range(4):
                Y += w[k] * luma(layers[k])
            panos[v] = Y
            layerY[v] = [luma(l) for l in layers]
        # 1:1 strip per seam involved
        for p2, sx in enumerate(SEAM_X):
            cols = (np.arange(sx - 160, sx + 160)) % 3072
            tiles = []
            for v in VERS:
                strip = panos[v][:, cols]
                img = np.clip(strip, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                cv2.putText(img, f"{v}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255), 2)
                tiles.append(img)
            stack = np.vstack(tiles)
            name = f"{RUN_ID}_crossing_f{f:03d}_seam{p2}_1to1.png"
            cv2.imwrite(f"{OUT}/{name}", stack)
        # split measurement on the strongest seam for this frame
        runb = runs["B"]
        a, b = SEAM_PAIRS[p]
        Ya, Yb = layerY["B"][a], layerY["B"][b]
        sx = SEAM_X[p]
        band = np.arange(max(0, sx - 220), min(3072, sx + 220))
        # foreground in each camera layer vs that camera's layer median (half res)
        fga = np.abs(cv2.resize(Ya, (1536, 384), interpolation=cv2.INTER_AREA) - cam_med[a]) > 20
        fgb = np.abs(cv2.resize(Yb, (1536, 384), interpolation=cv2.INTER_AREA) - cam_med[b]) > 20
        cx = band // 2
        def _centroid(mask):
            sub = mask[:, cx]
            n = int(sub.sum())
            if n < 20:
                return None, n
            ys, xs_ = np.nonzero(sub)
            return float(np.average(xs_ + cx[0], weights=None)), n
        cxa, na = _centroid(fga)
        cxb, nb = _centroid(fgb)
        split = abs(cxa - cxb) * 2.0 if (cxa is not None and cxb is not None) else None
        results.append({"frame": f, "seam": p, "overlap_px_half": cnt,
                        "centroid_a_half": cxa, "centroid_b_half": cxb,
                        "split_px": split, "fg_a_px_half": na, "fg_b_px_half": nb})
        print(f"[motion] f{f} seam{p} split={split}", flush=True)
    jdump({"candidates": [{"frame": f, "seam": p, "overlap_px_half": c} for f, p, c in picked],
           "measurements": results,
           "method": "background = temporal median of 90 frames (every 10th); "
                     "foreground = |Y - median| > 25; centroid difference between the "
                     "two camera layers of the same object = split (full-res px)."},
          f"{WORK}/crossing.json")


# ---------------------------------------------------------------------------
# stage: figures (panos + seam zooms)
# ---------------------------------------------------------------------------
def stage_figures() -> None:
    ensure_dirs()
    runs = {v: M.load_run(RUNS[v]) for v in VERS}
    wt = {v: M.normalize_weights(runs[v].rawW) for v in VERS}
    for f in (650, 400):
        caps = open_caps()
        for _ in range(f + 1):
            grab(caps)
        fr = retrieve(caps)
        for c in caps:
            c.release()
        panos = {}
        for v in VERS:
            layers, _ = M.render_layers(fr, runs[v])
            if v == "C":
                layers = [l[C_ROWS] for l in layers]
                w = wt[v][:, C_ROWS]
            else:
                w = wt[v]
            P = np.zeros((768, 3072, 3), np.float32)
            for k in range(4):
                P += w[k][..., None] * layers[k]
            img = np.clip(np.rint(P), 0, 255).astype(np.uint8)
            panos[v] = img
            cv2.imwrite(f"{OUT}/{RUN_ID}_pano_frame{f}_{v}.png", img)
        if f == 650:
            for p, sx in enumerate(SEAM_X):
                cols = (np.arange(sx - 160, sx + 160)) % 3072
                tiles = []
                for v in VERS:
                    crop = panos[v][:, cols]
                    crop = cv2.resize(crop, None, fx=2.0, fy=2.0,
                                      interpolation=cv2.INTER_NEAREST)
                    bar = np.full((30, crop.shape[1], 3), 32, np.uint8)
                    cv2.putText(bar, f"{v}  seam {p}  x={sx}", (10, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    tiles.append(np.vstack([bar, crop]))
                cv2.imwrite(f"{OUT}/{RUN_ID}_seam{p}_zoom2x_3way.png", np.vstack(tiles))
        print(f"[figures] frame {f} done", flush=True)


# ---------------------------------------------------------------------------
# report / README / manifest
# ---------------------------------------------------------------------------
def _read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stage_report() -> None:
    recs = _read_csv(f"{OUT}/{RUN_ID}_metrics_per_frame.csv")
    seam_rows = _read_csv(f"{OUT}/{RUN_ID}_metrics_per_seam.csv")
    temp = _read_csv(f"{OUT}/{RUN_ID}_temporal_stability.csv")
    frames = json.load(open(f"{OUT}/frames.json", encoding="utf-8"))["frames"]
    crossing = json.load(open(f"{WORK}/crossing.json", encoding="utf-8"))
    present = sorted(os.listdir(OUT))
    imgs = [p for p in present if p.endswith(".png")]

    def avg(v, seg, col):
        xs = [float(r[col]) for r in recs
              if r["version"] == v and r["segment"] == seg and r[col] != ""]
        return sum(xs) / len(xs) if xs else float("nan")

    def tstd(v, scope):
        for r in temp:
            if r["version"] == v and r["scope"] == scope:
                return r
        return None

    L = []
    L.append("# 实拍素材验收 — A / B / C 三版（2026-12-04 22:35）")
    L.append("")
    L.append("> 结论先行。素材：`data/20261204-1730_motion_v1` 四路 1840×1840 / 10 fps / 900 帧。"
             "渲染用 `src/metrics.py` 的 numpy 复刻（`render_layers` + `build_context`，"
             "与 `hik-quad_gpu` 同构：双线性采样 → 线性光乘权重 → 单次四舍五入），"
             "**未改动任何已有 run / latest.json / hik-quad_gpu / src 下的 metrics,lutio,render,seam_m3c**。")
    L.append("")
    L.append("## 0. 结论")
    L.append("")
    # computed statements
    L.append("### 0.1 静态 vs 动态（8 帧均值）")
    L.append("")
    L.append("| 版本 | 段 | M6.psnr ↑ | M7.resid_p50 ↓ | M7.resid_p95 ↓ | M3c.resid_best ↓ | M3c.explained ↑ | M3.onpath p95 ↓ | M3a p95 ↓ |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for v in VERS:
        for seg in ("static", "motion"):
            L.append(f"| {v} | {seg} | {avg(v,seg,'M6_psnr'):.2f} | {avg(v,seg,'M7_residual_p50'):.2f} | "
                     f"{avg(v,seg,'M7_residual_p95'):.2f} | {avg(v,seg,'M3c_resid_best_p50'):.2f} | "
                     f"{avg(v,seg,'M3c_explained_frac'):.3f} | {avg(v,seg,'M3_onpath_step_p95'):.2f} | "
                     f"{avg(v,seg,'M3a_step_p95'):.2f} |")
    L.append("")
    L.append("### 0.2 时序稳定性（源帧 600–699，共同视场）")
    L.append("")
    L.append("| 版本 | 全图逐像素 std 中位 | 全图 p95 | 四缝带内逐列 std 中位（均值） | 四缝带内 p95（均值） |")
    L.append("|---|---|---|---|---|")
    for v in VERS:
        full = tstd(v, "full")
        seams = [tstd(v, f"seam{p}") for p in range(4)]
        sm = sum(float(s["std_median"]) for s in seams) / 4
        sp = sum(float(s["std_p95"]) for s in seams) / 4
        L.append(f"| {v} | {full['std_median']} | {full['std_p95']} | {sm:.4f} | {sp:.4f} |")
    L.append("")
    # crossing
    L.append("### 0.3 运动物体跨缝")
    L.append("")
    if crossing.get("measurements"):
        L.append("| 帧 | 缝 | 带内前景像素(半分辨率) | 两相机层同一物体中心差(px) |")
        L.append("|---|---|---|---|")
        for m in crossing["measurements"]:
            sp = "—" if m["split_px"] is None else f"{m['split_px']:.1f}"
            L.append(f"| {m['frame']} | {m['seam']} | {m['overlap_px_half']} | {sp} |")
    else:
        L.append("（未找到跨缝帧；见下方说明）")
    L.append("")
    L.append("自动测量的 split 只作量级参考（前景掩膜来自 30 帧层空间中值；人形边缘会左右抖动），"
             "以 `_crossing_*_1to1.png` 的 1:1 三版条带为最终判据。")
    L.append("")
    L.append("## 1. 必须如实注明的口径")
    L.append("")
    L.append("- **M1 / M1* / M2 是“权重派生”指标**：只读权重 + 单相机层，不读最终合成图。"
             "软权重版本（A）的“活跃带”宽，硬缝版本（B/C）的活跃带窄，"
             "因此 **M1 的 n / excluded_frac 在三版之间不可比**，不能用 M1/M1*/M2 证明“没有双影”。")
    L.append("- 真正看最终合成结果的是 **M7（合成图 vs 两路单相机重建的 min 残差）**、"
             "**M3c（同物理面片的两层位移/残差）**、**M3.onpath（缝线上实际可见的台阶）**。")
    L.append("- M6 真值固定为 `20261204-1405_geom_v1`（`--ref-weights`），三版共用；"
             "C 的指标一律在共同视场 `rows 199..966` 裁切后计算（与 A/B 的 rows 0..767 逐方向一致，已校验 max|Δd|=0）。")
    L.append("- M1* 的 band 是解析 θ 带（w_min=0.05）；M7 用 w_min=0.02 的解析带。")
    L.append("- 本验收的渲染是 numpy 复刻，不是运行时 GPU 输出；两者同构但不等同（数值上应逐像素一致，"
             "差异只来自四舍五入时机；本报告未做 GPU 对照）。")
    L.append("")
    L.append("## 2. 逐帧指标要点")
    L.append("")
    L.append("完整表见 `%s_metrics_per_frame.csv`，分缝表见 `%s_metrics_per_seam.csv`。" % (RUN_ID, RUN_ID))
    L.append("")
    L.append("### 2.1 M7 / M3c / M3.onpath / M6（8 帧均值，越小越好除 M6/M3c.explained）")
    L.append("")
    L.append("| 版本 | M7.resid_p50 | M7.resid_p95 | M3c.shift_p50 | M3c.resid_zero | M3c.resid_best | M3c.explained | M3.onpath p50 | M3.onpath p95 | M6.psnr |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for v in VERS:
        L.append(f"| {v} | {(avg(v,'static','M7_residual_p50')+avg(v,'motion','M7_residual_p50'))/2:.2f} | "
                 f"{(avg(v,'static','M7_residual_p95')+avg(v,'motion','M7_residual_p95'))/2:.2f} | "
                 f"{(avg(v,'static','M3c_shift_p50')+avg(v,'motion','M3c_shift_p50'))/2:.2f} | "
                 f"{(avg(v,'static','M3c_resid_zero_p50')+avg(v,'motion','M3c_resid_zero_p50'))/2:.2f} | "
                 f"{(avg(v,'static','M3c_resid_best_p50')+avg(v,'motion','M3c_resid_best_p50'))/2:.2f} | "
                 f"{(avg(v,'static','M3c_explained_frac')+avg(v,'motion','M3c_explained_frac'))/2:.3f} | "
                 f"{(avg(v,'static','M3_onpath_step_p50')+avg(v,'motion','M3_onpath_step_p50'))/2:.2f} | "
                 f"{(avg(v,'static','M3_onpath_step_p95')+avg(v,'motion','M3_onpath_step_p95'))/2:.2f} | "
                 f"{(avg(v,'static','M6_psnr')+avg(v,'motion','M6_psnr'))/2:.2f} |")
    L.append("")
    # worst seam per version
    L.append("### 2.2 每条缝（8 帧均值），找出最差缝")
    L.append("")
    L.append("| 版本 | 缝 | 配对 | M3c.shift_p50 | resid_zero | resid_best | explained |")
    L.append("|---|---|---|---|---|---|---|")
    worst = {}
    for v in VERS:
        for p in range(4):
            sel = [r for r in seam_rows if r["version"] == v and int(r["seam"]) == p]
            if not sel:
                continue
            def a(k):
                xs = [float(r[k]) for r in sel if r[k] != ""]
                return sum(xs) / len(xs) if xs else float("nan")
            L.append(f"| {v} | seam{p} | {sel[0]['pair']} | {a('shift_p50'):.2f} | {a('resid_zero_p50'):.2f} | "
                     f"{a('resid_best_p50'):.2f} | {a('explained_frac'):.3f} |")
        # worst = highest resid_best
        vals = [(p, sum(float(r["resid_best_p50"]) for r in seam_rows
                        if r["version"] == v and int(r["seam"]) == p) /
                 max(1, len([r for r in seam_rows if r["version"] == v and int(r["seam"]) == p])))
                for p in range(4)]
        worst[v] = max(vals, key=lambda t: t[1])
    L.append("")
    L.append("最差缝（按 M3c.resid_best 均值）：" +
             "；".join(f"{v} → seam{p} ({val:.2f})" for v, (p, val) in worst.items()))
    L.append("")
    L.append("## 3. 目检（以图为准）")
    L.append("")
    L.append("| 文件 | 内容 |")
    L.append("|---|---|")
    for p in imgs:
        L.append(f"| `{p}` | {'缝 2x 三版对比' if 'zoom2x' in p else ('全景' if 'pano' in p else ('跨缝 1:1 三版' if 'crossing' in p else '时序曲线'))} |")
    L.append("")
    L.append("### 3.1 目检到的真实缺陷（人工，2026-12-04 22:4x）")
    L.append("")
    L.append("见 §6 的“目视记录”一节（本脚本不生成结论，人工补写；已按下述编号留位）。")
    L.append("")
    L.append("## 4. 这套验收以后怎么复跑")
    L.append("")
    L.append("```bash")
    L.append(f"cd {AVM}")
    L.append(f"python3 output/{RUN_ID}/{RUN_ID}_collect.py all      # ~20-25 min, 2 workers")
    L.append(f"# 或单独阶段：prepare / metrics / temporal / motion / figures / report")
    L.append("```")
    L.append("")
    L.append("固定帧集写在 `frames.json`（源帧号 + 四路平均灰度 + 逐帧差 + seek 校验），"
             "换素材时只改脚本顶部 `SRC`/`FRAMES`/`N_SRC`，其余不动。"
             "解码全程顺序 `grab/retrieve`，需要帧不做随机 `set()`；"
             "脚本仍对 8 帧做了 `CAP_PROP_POS_FRAMES` seek 与顺序帧的比对（`frames.json.seek_check`），"
             "本次最大偏移见该字段。")
    L.append("")
    L.append("## 5. 时间/资源")
    L.append("")
    L.append("- 内存：单帧 4×1840×1840×3 ≈ 40 MB，从不缓存 900 帧；时序阶段只累加 sum/sumsq。")
    L.append("- 计时与每任务耗时见 `_work/raw/*.json` 的 `seconds` 字段与运行日志。")
    L.append("")
    L.append("## 6. 目视记录")
    L.append("")
    L.append("<!-- HUMAN-NOTES -->")
    L.append("")
    with open(f"{OUT}/{RUN_ID}_report.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    # README (short)
    R = [f"# {RUN_ID} — 实拍素材验收件（A/B/C）", "",
         "自包含：本目录拷走后，只要三版 run 与素材仍在原路径即可复跑；"
         f"入口脚本 `{RUN_ID}_collect.py`。", "",
         "## 交付物", "",
         "| 文件 | 含义 |", "|---|---|",
         f"| `{RUN_ID}_report.md` | 结论 + 目检记录 + 复现命令 |",
         f"| `{RUN_ID}_metrics_per_frame.csv` | 8 帧 × 3 版，一行一帧一版 |",
         f"| `{RUN_ID}_metrics_per_seam.csv` | 同上，按缝拆开（M3c） |",
         f"| `{RUN_ID}_metrics_summary.md` | 静止段/运动段均值与极值 |",
         f"| `{RUN_ID}_temporal_stability.csv` | 600–699 帧逐像素时间 std |",
         f"| `{RUN_ID}_temporal_std.png` | 逐列时间 std 曲线（三版 + 四缝） |",
         "| `frames.json` | 固定帧集 + 灰度/逐帧差 + seek 校验 |",
         "| `manifest.json` | 交付文件 sha256 |", "",
         "## 固定帧集（以后验收就用它）", "",
         "| 段 | 源帧 |", "|---|---|",
         "| 静止 | 30, 120, 650, 820 |",
         "| 运动 | 200, 400, 480, 573 |", "",
         "## 版本", "",
         "| 标签 | 路径 | 说明 |", "|---|---|---|",
         "| A | `Calibration/2027-12-4_1_1840` | 旧版 σ35 软权重，不加增益 |",
         "| B | `avm_pipeline/20261204-2200_alt1n16_v1` | 3072×768，geom+gain+DP seam N=16 |",
         "| C | `avm_pipeline/20261204-2030_vfov_v1` | 3072×1166，N=16；只比共同视场 rows 199..966 |", "",
         "## 复跑", "", "```bash", f"cd {AVM}", f"python3 output/{RUN_ID}/{RUN_ID}_collect.py all", "```", ""]
    with open(f"{OUT}/README.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(R))

    # manifest
    files = []
    for p in sorted(os.listdir(OUT)):
        fp = f"{OUT}/{p}"
        if os.path.isfile(fp):
            files.append({"name": p, "bytes": os.path.getsize(fp), "sha256": sha256_file(fp)})
    jdump({"run_id": RUN_ID, "created": "2026-12-04T22:35+08:00",
           "purpose": "real-capture (900-frame) acceptance for A/B/C: fixed 8-frame "
                      "metric set, 100-frame temporal stability, moving-object seam crossing",
           "source_video": SRC, "versions": RUNS, "ref_truth": REF,
           "frames": [f for f, _ in FRAMES], "files": files},
          f"{OUT}/manifest.json")
    print("[report] written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "metrics", "temporal", "motion",
                                      "figures", "report", "all"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage in ("prepare", "all"):
        stage_prepare()
    if a.stage in ("metrics", "all"):
        stage_metrics(a.workers)
    if a.stage in ("temporal", "all"):
        stage_temporal()
    if a.stage in ("motion", "all"):
        stage_motion()
    if a.stage in ("figures", "all"):
        stage_figures()
    if a.stage in ("report", "all"):
        stage_report()
    print(f"[done] {a.stage} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
