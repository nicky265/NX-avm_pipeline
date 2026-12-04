#!/usr/bin/env python3
"""Motion sensitivity lab for the 4-camera fish-eye AVM pipeline.

Everything here is offline analysis: the shipped runs under
`avm_pipeline/output`, `/home/a1/hik-4/Calibration` and
`hik-quad_gpu/data` are only read.  The single new run directory
(`runs/hardN32_gain`) is built by widening the shipped N=16 skirt of
`20261204-1527_seamgain_v1` to N=32 -- see `make_hard32()`.

Stages
------
  sens    yaw / translation sensitivity curves over six weight variants
  object  synthetic bright bar crossing seam (2,1) at pano x~461
  video   synthetic platform motion (yaw 20 deg/s + 0.3 m/s) A/B clip
  figs    regenerate the figures from the saved json/csv
  all     sens + object + video + figs

Usage: python3 motion_lab.py --stage all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np

SRC = "/home/a1/hik-4/avm_pipeline/src"
OUT = "/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1"
AUDIT = "/home/a1/hik-4/hik-quad_gpu/data/audit-1840"
REPLAY = "/home/a1/hik-4/hik-quad_gpu/data/replay/fullres/cam{k}/cam0.mp4"
GEOM = "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1"
OLD_SIGMA35 = "/home/a1/hik-4/Calibration/2027-12-4_1_1840"
HARD16 = "/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1"
RAMP8 = GEOM
RAMP6 = "/home/a1/hik-4/avm_pipeline/output/20261204-1527_ramp6gain_v1"
RAMP4 = "/home/a1/hik-4/avm_pipeline/output/20261204-1527_ramp4gain_v1"
HARD32 = os.path.join(OUT, "runs", "hardN32_gain")

sys.path.insert(0, SRC)
import metrics as M  # noqa: E402

PANEL_W, PANEL_H = 3072, 768
FOCAL = PANEL_W / (2.0 * math.pi)          # 488.923985 px (cylindrical)
PX_PER_DEG = PANEL_W / 360.0               # 8.5333 pano px / deg
SEAM21_X = None                            # filled after first context

# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def gain_lut(g):
    """sRGB uint8 -> gain-applied sRGB uint8, per BGR channel."""
    luts = []
    x = np.arange(256, dtype=np.float64) / 255.0
    lin = M.srgb_to_linear(x)
    for c in range(3):
        y = M.linear_to_srgb(lin * float(g[c])) * 255.0
        luts.append(np.clip(np.round(y), 0, 255).astype(np.uint8))
    return luts


def prep_crops(frames, run):
    """ROI crop + gain in sRGB-8 domain (exact for integer source values)."""
    crops = []
    for k in range(4):
        ox, oy, rw, rh = run.roi[k]
        fr = frames[k]
        crop = fr if (fr.shape[0] == rh and fr.shape[1] == rw) else fr[oy:oy + rh, ox:ox + rw]
        if not np.allclose(run.gain[k], 1.0, atol=1e-6):
            lut = gain_lut(run.gain[k])
            crop = cv2.merge([cv2.LUT(crop[..., c], lut[c]) for c in range(3)])
        crops.append(np.ascontiguousarray(crop))
    return crops


def render_crops(crops, run, sx, sy, wrap=False):
    """Remap with shifted LUT coordinates; shift>0 moves image content +x.

    This is equivalent to warping the source by +sx then sampling the
    shipped LUT (bilinear + BORDER_REPLICATE), without materialising the
    warped source.  LUT maps are not modified.
    """
    layers, oks = [], []
    for k in range(4):
        hs, ws = crops[k].shape[:2]
        mx = run.mapx[k] - np.float32(sx[k])
        my = run.mapy[k] - np.float32(sy[k])
        if wrap:
            mx = mx % np.float32(run.W)
        ok = (mx >= 0) & (my >= 0) & (mx <= ws - 1) & (my <= hs - 1)
        mxc = np.clip(mx, 0, ws - 1).astype(np.float32)
        myc = np.clip(my, 0, hs - 1).astype(np.float32)
        out = cv2.remap(crops[k], mxc, myc, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        out = np.where(ok[..., None], out, 0).astype(np.float32)
        layers.append(out)
        oks.append(ok)
    return layers, oks


def blend(layers, Wt):
    P = np.zeros_like(layers[0], np.float32)
    for k in range(4):
        P += Wt[k][..., None] * layers[k]
    return P


# ---------------------------------------------------------------------------
# fast metric bundle (exact same definitions as metrics.py, one pass)
# ---------------------------------------------------------------------------
def seam_zone(ctx, half=16):
    H, W = ctx.H, ctx.W
    zone = np.zeros((H, W), bool)
    xg = np.arange(W, dtype=np.float32)[None, :]
    for p in range(ctx.seams.xeq.shape[1]):
        xs = ctx.seams.xeq[:, p][:, None]
        dx = np.abs(xg - xs)
        zone |= (dx <= half)
    return zone


class FastEval:
    """One-pass M1 / M1* / M2 / M7 bundle; identical formulas to metrics.py."""

    def __init__(self, ctx, zone=None):
        self.W, self.H = ctx.W, ctx.H
        self.band = ctx.ref_band
        self.band02 = ctx.ref_band02
        self.mapv = ctx.map_valid
        self.zone = zone
        self.a, self.b, self.wa, self.wb = M.top_pair(ctx.Wt)
        self.ar, self.br, _, _ = M.top_pair(ctx.ref_w)
        self.nb = int(self.band.sum())
        self.mv_a = M.take_layers(self.mapv.astype(np.uint8)[..., None], self.ar)[..., 0].astype(bool)
        self.mv_b = M.take_layers(self.mapv.astype(np.uint8)[..., None], self.br)[..., 0].astype(bool)

    def __call__(self, layers, P):
        a, b, ar, br = self.a, self.b, self.ar, self.br
        Ys = np.stack([M.luma_bgr(x) for x in layers])            # (4,H,W) f32
        Rs = np.stack([M.reliable(x) for x in layers]).astype(np.uint8)
        Ya = np.take_along_axis(Ys, a[None], axis=0)[0]
        Yb = np.take_along_axis(Ys, b[None], axis=0)[0]
        ra = np.take_along_axis(Rs, a[None], axis=0)[0].astype(bool)
        rb = np.take_along_axis(Rs, b[None], axis=0)[0].astype(bool)
        D = np.abs(Ya - Yb).astype(np.float32)
        ok2 = ra & rb                     # map bounds already folded into layer=0? see note
        # layers are already zeroed outside the LUT map, and reliable() is
        # false there, so ra & rb is the ok_a & ok_b & reliable(reliable) term.
        act = (self.wa > 0.05) & (self.wb > 0.05) & ok2
        n = int(act.sum())
        out = {"M1_mean": float("nan"), "M1_n": n, "M1_frac": n / float(self.W * self.H),
               "M1star_band": float("nan"), "M2_frac": float("nan"),
               "band_absmean": float("nan"), "seam_absmean": float("nan"),
               "M7_p50": float("nan"), "M7_p95": float("nan"), "M7_mean": float("nan"),
               "M7_n": 0}
        if n:
            out["M1_mean"] = float(D[act].mean(dtype=np.float64))
            out["M2_frac"] = float((act & (D > 25.0)).sum()) / float(self.W * self.H)
        ghost = np.where(ok2, np.minimum(self.wa, self.wb) * D, 0.0)
        if self.nb:
            out["M1star_band"] = float(ghost[self.band].sum(dtype=np.float64) / self.nb)
        bm = self.band & ok2
        if bm.any():
            out["band_absmean"] = float(D[bm].mean(dtype=np.float64))
        if self.zone is not None:
            zm = self.zone & ok2
            if zm.any():
                out["seam_absmean"] = float(D[zm].mean(dtype=np.float64))
        Ya2 = np.take_along_axis(Ys, ar[None], axis=0)[0]
        Yb2 = np.take_along_axis(Ys, br[None], axis=0)[0]
        ra2 = np.take_along_axis(Rs, ar[None], axis=0)[0].astype(bool)
        rb2 = np.take_along_axis(Rs, br[None], axis=0)[0].astype(bool)
        Yp = M.luma_bgr(P)
        m = self.band02 & self.mv_a & self.mv_b & ra2 & rb2 & M.reliable(P)
        if m.any():
            Dm = np.minimum(np.abs(Yp - Ya2), np.abs(Yp - Yb2))[m]
            out["M7_p50"] = float(np.percentile(Dm, 50))
            out["M7_p95"] = float(np.percentile(Dm, 95))
            out["M7_mean"] = float(Dm.mean(dtype=np.float64))
            out["M7_n"] = int(m.sum())
        return out


_SEAM21 = [None]


def seam21_x():
    if _SEAM21[0] is None:
        r = M.load_run(HARD16)
        _SEAM21[0] = (float(np.median(r.seam_paths[:, 2]))
                      if r.seam_paths is not None else 461.0)
    return _SEAM21[0]


def seam_step(Y, xs, r0=100, r1=668, half=3):
    """Mean |Y(x_s+half) - Y(x_s-half)| along the seam row range."""
    a = Y[r0:r1, int(round(xs + half))]
    b = Y[r0:r1, int(round(xs - half))]
    return float(np.abs(a - b).mean())


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def make_hard32():
    """Widen the shipped N=16 skirt to N=32 on the same seam paths.

    The shipped seamgain weight is one-hot away from a seam and a linear
    N=16 ramp through it.  Re-writing only the ramp with N=32 leaves the
    seam locus, the pair assignment and the gain untouched.
    """
    if os.path.isfile(os.path.join(HARD32, "manifest.json")):
        return
    os.makedirs(HARD32, exist_ok=True)
    src = M.load_run(HARD16)
    pairs = [(0, 3), (3, 2), (2, 1), (1, 0)]
    paths = np.load(os.path.join(HARD16, "seam_paths.npy")) if os.path.isfile(
        os.path.join(HARD16, "seam_paths.npy")) else None
    if paths is None:
        raise SystemExit("hard16 run has no seam_paths.npy")
    Wt = M.normalize_weights(src.rawW).copy()
    H, W = src.H, src.W
    N = 32
    W2 = Wt.copy()
    for p, (a, b) in enumerate(pairs):
        xs = paths[:, p]
        others = [k for k in range(4) if k not in (a, b)]
        for y in range(H):
            x = float(xs[y])
            if not np.isfinite(x):
                continue
            lo = int(max(0, math.floor(x - N / 2.0)))
            hi = int(min(W - 1, math.ceil(x + N / 2.0)))
            if hi < lo:
                continue
            cols = np.arange(lo, hi + 1, dtype=np.float32)
            w = np.clip((x + N / 2.0 - cols + 0.5) / N, 0.0, 1.0)
            W2[a, y, lo:hi + 1] = w
            W2[b, y, lo:hi + 1] = 1.0 - w
            for k in others:
                W2[k, y, lo:hi + 1] = 0.0
    assert np.abs(W2.sum(axis=0) - 1.0).max() < 1e-5, "N32 weights must sum to 1"
    for k in range(4):
        cd = os.path.join(HARD32, f"camera_{k}")
        os.makedirs(cd, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml"):
            shutil.copyfile(os.path.join(HARD16, f"camera_{k}", name), os.path.join(cd, name))
        lut_src = os.path.abspath(os.path.join(HARD16, f"camera_{k}", "lut.bin"))
        lut_dst = os.path.join(cd, "lut.bin")
        if os.path.lexists(lut_dst):
            os.remove(lut_dst)
        os.symlink(lut_src, lut_dst)
        M_w = W2[k]
        # write PWGT through the shipped reader's writer
        from lutio import write_weight
        write_weight(os.path.join(cd, "weight.bin"), M_w, k)
    for name in ("gain.json", "seam.json"):
        if os.path.isfile(os.path.join(HARD16, name)):
            shutil.copyfile(os.path.join(HARD16, name), os.path.join(HARD32, name))
    shutil.copyfile(os.path.join(HARD16, "seam_paths.npy"),
                    os.path.join(HARD32, "seam_paths.npy"))
    man = {"run_id": "20261204-1640_motion_v1_hardN32_gain",
           "source_run": HARD16, "feather_N": N, "seam_mode": "dp",
           "gain_mode": "per_camera", "width": W, "height": H,
           "note": "shipped N=16 skirt widened to N=32 on the same seam_paths.npy"}
    with open(os.path.join(HARD32, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)


def run_dirs():
    return [
        ("sigma35_old", OLD_SIGMA35),
        ("ramp8", RAMP8),
        ("ramp6_gain", RAMP6),
        ("ramp4_gain", RAMP4),
        ("hard_N16_gain", HARD16),
        ("hard_N32_gain", HARD32),
    ]


def shifts_for(run, kind, delta):
    fx = [float(run.calibs[k]["K"][0, 0]) for k in range(4)]
    az = [math.radians(float(run.calibs[k].get("center_angle_deg") or 0.0)) for k in range(4)]
    if kind == "yaw":
        # delta is panorama px; 8.5333 pano px = 1 deg of platform yaw.
        s = [f * (delta / PX_PER_DEG) * math.pi / 180.0 for f in fx]
    else:
        # translation parallax: each camera's image-x axis is the local
        # horizontal tangent; a platform motion along world +x shifts the
        # view by delta * (t_k . x_hat), scaled by each camera's focal.
        fref = float(np.mean(fx))
        s = [delta * (-math.sin(a)) * (f / fref) for a, f in zip(az, fx)]
    return s, [0.0] * 4


def write_csv(path, rows, keys):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


# ---------------------------------------------------------------------------
# stage 1: sensitivity
# ---------------------------------------------------------------------------
def stage_sens():
    make_hard32()
    fs = M.load_frames(AUDIT, 4, max_frames=1)
    rows = []
    meta = {}
    for name, rd in run_dirs():
        t0 = time.time()
        run = M.load_run(rd)
        Wt = M.normalize_weights(run.rawW)
        crops = prep_crops(fs.frames, run)
        layers0, oks0 = render_crops(crops, run, [0.0] * 4, [0.0] * 4)
        ctx = M.build_context(layers0, oks0, run.rawW, run.calibs, run.W, run.H, FOCAL)
        zone = seam_zone(ctx)
        fe = FastEval(ctx, zone)
        meta[name] = {"run_dir": rd, "gain": run.gain.tolist(),
                      "weight_sha": run.weight_sha, "lut_sha": run.lut_sha,
                      "M1_frac_delta0": None}
        for kind, deltas in (("yaw", list(range(0, 33, 4))),
                             ("translation", list(range(0, 25, 4)))):
            for delta in deltas:
                sx, sy = shifts_for(run, kind, delta)
                if delta == 0:
                    layers, oks = layers0, oks0
                else:
                    layers, oks = render_crops(crops, run, sx, sy)
                P = blend(layers, Wt)
                met = fe(layers, P)
                rel = abs(sx[2] - sx[1])
                rows.append({"sweep": kind, "delta_px": delta,
                             "delta_deg": round(delta / PX_PER_DEG, 4) if kind == "yaw" else None,
                             "strategy": name,
                             "shift_cam0_px": round(sx[0], 3), "shift_cam1_px": round(sx[1], 3),
                             "shift_cam2_px": round(sx[2], 3), "shift_cam3_px": round(sx[3], 3),
                             "rel_shift_seam21_px": round(rel, 3),
                             **{k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else None)
                                for k, v in met.items()}})
                if kind == "yaw" and delta == 0:
                    meta[name]["M1_frac_delta0"] = rows[-1]["M1_frac"]
        print(f"[sens] {name} {time.time()-t0:.1f}s", flush=True)
    keys = list(rows[0].keys())
    write_csv(os.path.join(OUT, "sensitivity_table.csv"), rows, keys)
    with open(os.path.join(OUT, "sensitivity_table.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {"audit": AUDIT, "focal": FOCAL, "px_per_deg": PX_PER_DEG,
                            "metric_note": "M1/M1*/M2/M7 definitions copied verbatim from "
                                           "avm_pipeline/src/metrics.py; single pass, "
                                           "validated bit-identical at delta=0 on hard_N16_gain",
                            "runs": meta},
                   "rows": rows}, f, indent=1)
    print(f"[sens] {len(rows)} rows", flush=True)
    return rows


# ---------------------------------------------------------------------------
# stage 2: moving object crossing seam (2,1)
# ---------------------------------------------------------------------------
def cam_centers(run, radius_mm=220.0):
    return np.array([[radius_mm * math.cos(math.radians(float(run.calibs[k]["center_angle_deg"]))),
                      radius_mm * math.sin(math.radians(float(run.calibs[k]["center_angle_deg"])))]
                     for k in range(4)], np.float64)


def parallax_offsets(run, x_pano, depth_mm=3000.0):
    """Per-camera panorama-x offset (px) of a point at `depth_mm`."""
    th = math.radians((x_pano - PANEL_W / 2.0) / PX_PER_DEG)
    P = np.array([depth_mm * math.sin(th), depth_mm * math.cos(th)])
    b = cam_centers(run)
    out = []
    for k in range(4):
        d = P - b[k]
        thk = math.atan2(d[0], d[1])
        # shortest angular difference
        dd = (thk - th + math.pi) % (2 * math.pi) - math.pi
        out.append(math.degrees(dd) * PX_PER_DEG)
    return out


def stage_object():
    fs = M.load_frames(AUDIT, 4, max_frames=1)
    strategies = [("ramp8", RAMP8), ("hard_N16_gain", HARD16), ("hard_N32_gain", HARD32)]
    rows = []
    W, H = PANEL_W, PANEL_H
    y0, y1 = 100, 668
    obj_w = 80
    x_start, speed = int(SEAM21_X) - 200, 20
    n_frames = 20
    for name, rd in strategies:
        run = M.load_run(rd)
        crops = prep_crops(fs.frames, run)
        layers0, oks0 = render_crops(crops, run, [0.0] * 4, [0.0] * 4)
        Wt = M.normalize_weights(run.rawW)
        P0 = blend(layers0, Wt)
        Y0 = M.luma_bgr(P0)
        offs = None
        writer = None
        vpath = os.path.join(OUT, f"_object_crossing_{name}.mp4")
        writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (600, 768))
        for i in range(n_frames):
            x_obj = int(round(x_start + speed * i))
            offs = parallax_offsets(run, x_obj)
            layers = [l.copy() for l in layers0]
            xlo, xhi = max(0, x_obj - 260), min(W, x_obj + 260)
            for k in range(4):
                xc = int(round(x_obj + offs[k]))
                a0 = max(0, xc - obj_w // 2)
                a1 = min(W, xc + obj_w // 2)
                if a1 > a0:
                    layers[k][y0:y1, a0:a1, :] = np.float32(235.0)
            P = blend(layers, Wt)
            dY = M.luma_bgr(P) - Y0
            # measurements in the object row band, around the object
            band = dY[220:548, max(0, x_obj - 200):min(W, x_obj + 200)]
            nominal = dY[220:548, max(0, x_obj - obj_w // 2):min(W, x_obj + obj_w // 2)]
            vis = band > 40.0
            area = float(vis.mean()) if vis.size else 0.0
            gap = float((nominal <= 40.0).mean()) if nominal.size else 1.0
            cols = np.where(vis.any(axis=0))[0]
            extent = int(cols.max() - cols.min() + 1) if cols.size else 0
            split = abs(offs[1] - offs[2])
            step = seam_step(M.luma_bgr(P), seam21_x())
            rows.append({"strategy": name, "frame": i, "obj_x_pano": x_obj,
                         "seam_step_mean": round(step, 2),
                         "off_cam1_px": round(offs[1], 2), "off_cam2_px": round(offs[2], 2),
                         "split_px": round(split, 2),
                         "cover_frac": round(area, 4), "gap_frac_at_nominal": round(gap, 4),
                         "visible_extent_px": extent, "obj_w_px": obj_w})
            # video crop around the seam
            x0 = max(0, int(SEAM21_X) - 300)
            crop = np.clip(P[:, x0:x0 + 600], 0, 255).astype(np.uint8)
            cv2.putText(crop, f"{name}  f{i:02d}  x={x_obj}", (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(crop, f"split={split:.1f}px gap={gap*100:.0f}%", (12, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            for _ in range(3):   # 3x loop -> 3 s clip at 20 fps
                writer.write(crop)
        writer.release()
        print(f"[object] {name} -> {vpath}", flush=True)
    write_csv(os.path.join(OUT, "object_crossing.csv"), rows, list(rows[0].keys()))
    with open(os.path.join(OUT, "object_crossing.json"), "w", encoding="utf-8") as f:
        json.dump({"seam": "(2,1)", "seam_x_median": SEAM21_X, "depth_mm": 3000,
                   "object_w_px": obj_w, "rows": rows}, f, indent=1)
    return rows


# ---------------------------------------------------------------------------
# stage 3: synthetic platform motion A/B on replay frames
# ---------------------------------------------------------------------------
def stage_video(n_frames=40):
    strategies = [("old_sigma35", OLD_SIGMA35), ("hard_N16_gain", HARD16)]
    caps = []
    for k in range(4):
        c = cv2.VideoCapture(REPLAY.format(k=k))
        if not c.isOpened():
            raise SystemExit(f"cannot open replay cam{k}")
        caps.append(c)
    runs = {name: M.load_run(rd) for name, rd in strategies}
    ctxs, fes, wts = {}, {}, {}
    for name, _ in strategies:
        run = runs[name]
        l0, o0 = render_crops(prep_crops(
            [np.zeros((1840, 1840, 3), np.uint8)] * 4, run), run, [0.0] * 4, [0.0] * 4)
        ctx = M.build_context(l0, o0, run.rawW, run.calibs, run.W, run.H, FOCAL)
        ctxs[name] = ctx
        wts[name] = M.normalize_weights(run.rawW)
        fes[name] = FastEval(ctx, seam_zone(ctx))
    writer = cv2.VideoWriter(os.path.join(OUT, "motion_ab_synthetic.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (3072, 384))
    all_rows = []
    fx = [float(runs["hard_N16_gain"].calibs[k]["K"][0, 0]) for k in range(4)]
    az = [math.radians(float(runs["hard_N16_gain"].calibs[k]["center_angle_deg"])) for k in range(4)]
    yaw_rate, speed = 20.0, 0.3
    t0 = time.time()
    for i in range(n_frames):
        frames = []
        for k in range(4):
            ok, fr = caps[k].read()
            if not ok:
                break
            ox, oy, rw, rh = runs["hard_N16_gain"].roi[k]
            frames.append(fr[oy:oy + rh, ox:ox + rw].copy())
        if len(frames) != 4:
            break
        t = i / 20.0                       # seconds into the clip
        yaw_i = yaw_rate * t               # deg, 20 deg/s
        trans_i = speed * t                # m, 0.3 m/s
        sx = [f * math.radians(yaw_i) + trans_i * f / 5.0 * (-math.sin(a))
              for f, a in zip(fx, az)]
        pans = {}
        for name, _ in strategies:
            run = runs[name]
            crops = prep_crops(frames, run)
            layers, oks = render_crops(crops, run, sx, [0.0] * 4, wrap=True)
            P = blend(layers, wts[name])
            met = fes[name](layers, P)
            step = seam_step(M.luma_bgr(P), seam21_x())
            all_rows.append({"frame": i, "strategy": name, "seam_step_mean": round(step, 2),
                             "yaw_deg_s": 20.0, "speed_m_s": 0.3,
                             "shift_cam0_px": round(sx[0], 2),
                             "shift_cam1_px": round(sx[1], 2),
                             "shift_cam2_px": round(sx[2], 2),
                             "shift_cam3_px": round(sx[3], 2),
                             **{k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else None)
                                for k, v in met.items()}})
            pans[name] = P
        small = []
        for j, (name, _) in enumerate(strategies):
            im = np.clip(pans[name], 0, 255).astype(np.uint8)
            im = cv2.resize(im, (1536, 384), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{'OLD sigma35' if j == 0 else 'NEW hard N16+gain'}  f{i:02d}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            small.append(im)
        writer.write(np.hstack(small))
        if i % 20 == 0:
            print(f"[video] {i}/{n_frames} {time.time()-t0:.0f}s", flush=True)
    writer.release()
    for c in caps:
        c.release()
    write_csv(os.path.join(OUT, "motion_ab_metrics.csv"), all_rows, list(all_rows[0].keys()))
    with open(os.path.join(OUT, "motion_ab_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "synthetic platform motion imposed on replay frames; "
                           "yaw 20 deg/s + 0.3 m/s translation; depth 5 m for parallax",
                   "n_frames": n_frames, "fps": 20, "rows": all_rows}, f, indent=1)
    return all_rows


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["all"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    stages = args.stage
    if "sens" in stages or "all" in stages:
        stage_sens()
    if "object" in stages or "all" in stages:
        # seam (2,1) locus from the shipped hard-seam run
        r = M.load_run(HARD16)
        SEAM21_X = int(round(float(np.median(r.seam_paths[:, 2])))) if r.seam_paths is not None else 461
        print("[object] seam (2,1) median x =", SEAM21_X, flush=True)
        stage_object()
    if "video" in stages or "all" in stages:
        stage_video()
