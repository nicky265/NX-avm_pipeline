#!/usr/bin/env python3
"""Ghosting metric.

For each frame and each version A/B:
    dev = |panorama - reference|              per-pixel mean over B,G,R
    p95 = 95th percentile of dev              (spec metric)
Reference = per-pixel single-camera panorama rendered by ref_render
(argmax weight, one camera sampled at each output pixel, no blending).

Also aggregates: mean/median p95 per version, worst 3 frames, and the
per-column mean improvement (A dev - B dev) used to pick the video crop.
"""
import json
import sys

import cv2
import numpy as np

PANOS = {"A": "/tmp/video_ab/pano/A", "B": "/tmp/video_ab/pano/B"}
REFS = {"A": "/tmp/video_ab/ref_A", "B": "/tmp/video_ab/ref_B"}
N = 120


def load(v, f):
    p = cv2.imread(f"{PANOS[v]}/f{f:04d}.png", cv2.IMREAD_COLOR)
    r = cv2.imread(f"{REFS[v]}/f{f:04d}.png", cv2.IMREAD_COLOR)
    if p is None or r is None:
        raise SystemExit(f"missing frame {v} {f}")
    return np.abs(p.astype(np.int16) - r).mean(axis=2), p


def main():
    out = {"frames": [], "colsA": None, "colsB": None}
    colA = np.zeros(3072, np.float64)
    colB = np.zeros(3072, np.float64)
    for f in range(N):
        da, _ = load("A", f)
        db, _ = load("B", f)
        colA += da.mean(axis=0)
        colB += db.mean(axis=0)
        out["frames"].append({
            "frame": f,
            "A_p95": round(float(np.percentile(da, 95)), 3),
            "B_p95": round(float(np.percentile(db, 95)), 3),
            "A_mean": round(float(da.mean()), 3),
            "B_mean": round(float(db.mean()), 3),
            "B_frac_gt4": round(float((db > 4).mean() * 100.0), 3),
        })
        if f % 20 == 0:
            print("metric", f, flush=True)
    colA /= N
    colB /= N
    out["colsA"] = [round(float(x), 3) for x in colA]
    out["colsB"] = [round(float(x), 3) for x in colB]
    json.dump(out, open("/tmp/video_ab/metrics.json", "w"))
    for v in ("A", "B"):
        arr = np.array([fr[f"{v}_p95"] for fr in out["frames"]])
        worst = np.argsort(arr)[-3:][::-1]
        print(v, "p95 mean %.2f median %.2f max %.2f" % (arr.mean(), np.median(arr), arr.max()),
              "worst3", [(int(w), float(arr[w])) for w in worst], flush=True)


if __name__ == "__main__":
    main()
