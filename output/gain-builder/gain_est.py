#!/usr/bin/env python3
"""Estimate per-camera photometric gains from the bright static frame set (audit-1840).

Pipeline: geom_v1 LUT -> per-camera panorama -> far-field block disparity field
(phase correlation, 32px blocks / stride 16) -> gain.estimate_gain (luma LS with
closure gate) -> per-channel BGR LS on the same masks -> chroma clamp -> gain.json.
"""
import json, os, sys, time
import numpy as np

AVM = "/home/a1/hik-4/avm_pipeline"
sys.path.insert(0, os.path.join(AVM, "src"))
import cv2
from common import sha256_file, atomic_write_text, timestamp_compact
from lutio import read_weight
from render import render
import gain as gainmod
import metrics

WORK = os.path.join(AVM, "output", "gain-builder")
CAL = os.path.join(AVM, "20261204-1405_geom_v1")
AUDIT = "/home/a1/hik-4/hik-quad_gpu/data/audit-1840"
FULLRES = "/home/a1/hik-4/hik-quad_gpu/data/replay/fullres_frames"
RING = ((0, 1), (1, 2), (2, 3), (3, 0))
BLOCK, STRIDE = 32, 16


def luma(bgr):
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return 0.114 * b.astype(np.float64) + 0.587 * g + 0.299 * r


def panoramas_per_camera(frames, run):
    panos, oks = [], []
    for k in range(4):
        mask = (run.rawW[k] > 0.0).astype(np.float32)
        wl = [np.zeros_like(mask) for _ in range(4)]
        wl[k] = mask
        pano = render(frames, list(zip(run.mapx, run.mapy)), wl, gains=None, dtype=np.uint8)
        panos.append(pano)
        oks.append(mask > 0)
        print(f"  pano cam{k}: mean={pano[oks[-1]].mean():.2f} valid={oks[-1].mean():.4f}", flush=True)
    return panos, oks


def block_disparity(panos, oks, Wt, band_w_min=0.02):
    """Phase-correlation block shift for every ring pair, mapped to a full-res field."""
    H, W = Wt[0].shape
    field = np.zeros((H, W), dtype=np.float32)
    ys = [luma(p) for p in panos]
    hann = np.outer(np.hanning(BLOCK), np.hanning(BLOCK)).astype(np.float32)
    stats = []
    for (a, b) in RING:
        band = (Wt[a] >= band_w_min) & (Wt[b] >= band_w_min) & oks[a] & oks[b]
        rel_a = (np.max(panos[a], axis=2) < 250)
        rel_b = (np.max(panos[b], axis=2) < 250)
        good = band & rel_a & rel_b & (ys[a] >= 8) & (ys[b] >= 8)
        nb = 0
        near = 0
        for r0 in range(0, H - BLOCK + 1, STRIDE):
            for c0 in range(0, W - BLOCK + 1, STRIDE):
                g = good[r0:r0 + BLOCK, c0:c0 + BLOCK]
                if g.mean() < 0.60:
                    continue
                ya = ys[a][r0:r0 + BLOCK, c0:c0 + BLOCK]
                yb = ys[b][r0:r0 + BLOCK, c0:c0 + BLOCK]
                if ya.std() < 8 or yb.std() < 8:
                    continue
                if np.abs(np.diff(ya, axis=0)).max() < 12 or np.abs(np.diff(ya, axis=1)).max() < 12:
                    continue
                if np.abs(np.diff(yb, axis=0)).max() < 12 or np.abs(np.diff(yb, axis=1)).max() < 12:
                    continue
                fa = (ya - ya.mean()).astype(np.float32)
                fb = (yb - yb.mean()).astype(np.float32)
                (sx, sy), resp = cv2.phaseCorrelate(fa * hann, fb * hann)
                if not np.isfinite(resp) or resp < 0.10:
                    continue
                d = float(np.hypot(sx, sy))
                np.maximum(field[r0:r0 + BLOCK, c0:c0 + BLOCK], np.float32(d),
                           out=field[r0:r0 + BLOCK, c0:c0 + BLOCK])
                nb += 1
                if d > 1.0:
                    near += 1
        stats.append({"pair": [a, b], "blocks": nb, "near_gt1px": near})
        print(f"  disparity pair{a},{b}: blocks={nb} near={near}", flush=True)
    return field, stats


def main():
    t0 = time.time()
    run = metrics.load_run(CAL)
    frameset = metrics.load_frames(AUDIT)
    frames = frameset.frames
    print("frames", [f.shape for f in frames], "sha", frameset.sha256, flush=True)
    panos, oks = panoramas_per_camera(frames, run)
    np.savez_compressed(os.path.join(WORK, "panos_audit1840.npz"),
                        **{f"cam{k}": panos[k] for k in range(4)})
    field, dstats = block_disparity(panos, oks, run.rawW)
    np.save(os.path.join(WORK, "disparity_audit1840.npy"), field)
    print("disparity field: frac>1px = %.4f" % float((field > 1.0).mean()), flush=True)

    gains, diag = gainmod.estimate_gain(panos, run.rawW, ramp_deg=8.0,
                                        disparity=field, band_w_min=0.02)
    print("\n=== estimate_gain diag ===")
    print("status", diag["status"], "accepted", diag["accepted"],
          "closure", round(diag["closure_residual"], 6),
          "closure_luma", round(diag["closure_residual_luma"], 6),
          "closure_bgr", [round(v, 6) for v in diag["closure_residual_bgr"]])
    print("gmax", diag["overexposure"])
    for p in diag["pairs"]:
        print(f"  pair {p['i']},{p['j']} count={p['count']} inliers={p['inliers']} "
              f"bY={p['b_luma']:+.5f} madY={p['mad_luma']:.5f} usable={p['usable']} "
              f"bBGR={[round(v,5) for v in p['b_bgr']]}")
    print("gains_luma", [round(g, 5) for g in diag["gains_luma_linear"]])
    print("elapsed", round(time.time() - t0, 1), "s", flush=True)

    # ---- per-channel solve on the exact same masks --------------------------
    srgb = [np.asarray(f, dtype=np.float64).clip(0, 255) for f in panos]
    linear = [gainmod._srgb_to_linear(x / 255.0) for x in srgb]
    pairs = gainmod._build_pair_masks(linear, srgb, run.rawW, field, 0.02)
    for pair in pairs:
        pair["channels"] = [gainmod._pair_channel_stats(
            linear[pair["a"]][..., c], linear[pair["b"]][..., c], pair["mask"]) for c in range(3)]
    chan_gains, chan_used, chan_cond = [], [], []
    for c in range(3):
        g, u, cond = gainmod._solve_channel(pairs, c, 4)
        chan_gains.append(g); chan_used.append(u); chan_cond.append(cond)
    chan_gains = np.stack(chan_gains, axis=1)          # (K,3) B,G,R
    chan_closure = [gainmod._closure(pairs, c) for c in range(3)]
    print("\n=== per-channel LS ===")
    print("closure per channel", [round(v, 6) for v in chan_closure], "used", chan_used,
          "cond", [round(v, 2) for v in chan_cond])
    print("channel gains BGR:\n", np.round(chan_gains, 5))

    gy = np.asarray(diag["gains_luma_linear"])            # (K,)
    chroma = chan_gains / gy[:, None]
    chroma_cl = np.clip(chroma, 0.9, 1.1)
    chroma_cl[np.abs(chroma_cl - 1.0) < 0.02] = 1.0
    final = gy[:, None] * chroma_cl
    print("chroma c=g/gY:\n", np.round(chroma, 5))
    print("clamped chroma:\n", np.round(chroma_cl, 5))
    print("final BGR gains:\n", np.round(final, 6))

    payload = gainmod.write_gain_json(
        os.path.join(WORK, "gain.json"), final, diag,
        inputs={
            "calibration": "20261204-1405_geom_v1",
            "lut_bin": {f"camera_{k}": sha256_file(os.path.join(CAL, f"camera_{k}", "lut.bin")) for k in range(4)},
            "weight_bin": {f"camera_{k}": sha256_file(os.path.join(CAL, f"camera_{k}", "weight.bin")) for k in range(4)},
            "frames_dir": AUDIT,
            "frames_sha256": {f"cam{k}": sha256_file(os.path.join(AUDIT, f"cam{k}.png")) for k in range(4)},
            "frames_stack_sha256": frameset.sha256,
            "frames_mode": frameset.mode,
            "band_ramp_deg": 8.0,
            "band_w_min": 0.02,
            "far_field": "phase-correlate 32px/stride16, |d|<=1 px",
            "disparity_blocks": dstats,
            "per_channel_raw_bgr": chan_gains.tolist(),
            "chroma_ratio_bgr": chroma.tolist(),
            "chroma_ratio_clamped_bgr": chroma_cl.tolist(),
        })
    print("\nwrote", os.path.join(WORK, "gain.json"), "checksum", payload["checksum"])
    atomic_write_text(os.path.join(WORK, "gain_est_report.json"), json.dumps(
        {"diag": diag, "per_channel_raw_bgr": chan_gains.tolist(),
         "per_channel_closure": chan_closure, "per_channel_used": chan_used,
         "chroma_ratio_bgr": chroma.tolist(), "chroma_clamped_bgr": chroma_cl.tolist(),
         "final_bgr": final.tolist(), "disparity_blocks": dstats,
         "frames_stack_sha256": frameset.sha256,
         "frames_sha256": {f"cam{k}": sha256_file(os.path.join(AUDIT, f"cam{k}.png")) for k in range(4)},
         "created": timestamp_compact()}, ensure_ascii=False, indent=2) + "\n")
    print("total elapsed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
