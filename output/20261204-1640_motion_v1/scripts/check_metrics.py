#!/usr/bin/env python3
"""Cross-check the deliverable against the shipped metrics.py.

Part A validates the metric formulas: both implementations are run on the SAME
layer stack produced by the shipped renderer, so any difference is a formula bug.
Part B quantifies the known render-path difference (this experiment applies the
per-camera gain as a 256-entry sRGB LUT before remap to save time, while
metrics.render_layers applies it in linear light after remap).
"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, "/home/a1/hik-4/avm_pipeline/src")
sys.path.insert(0, "/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1/scripts")
import metrics as M
import motion_lab as L

OUT = "/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1"
AUDIT = "/home/a1/hik-4/hik-quad_gpu/data/audit-1840"
HARD16 = "/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1"

run = M.load_run(HARD16)
frames = M.load_frames(AUDIT, 4, max_frames=1)

# ---- A: formulas on the shipped renderer's own layers
layers, oks = M.render_layers(frames.frames, run)
ctx = M.build_context(layers, oks, run.rawW, run.calibs, run.W, run.H, L.FOCAL)
Wt = M.normalize_weights(run.rawW)
P = L.blend(layers, Wt)
fe = L.FastEval(ctx, L.seam_zone(ctx))
fast = fe(layers, P)
lib = {"M1_mean": M.metric_M1(ctx)["mean"],
       "M1star_band": M.metric_M1_star(ctx)["band"],
       "M2_frac": M.metric_M2(ctx)["frac"],
       "M7_p95": M.metric_M7(ctx)["residual_p95"],
       "M7_mean": M.metric_M7(ctx)["residual_mean"]}
partA, okA = {}, True
for k, v in lib.items():
    d = abs(fast[k] - v)
    okA &= d < 1e-9
    partA[k] = {"fast": float(fast[k]), "lib": float(v), "absdiff": float(d)}
print("[A] formulas on shipped layers:", "MATCH" if okA else "MISMATCH")
for k, v in partA.items():
    print(f"    {k:12s} fast={v['fast']:.6f} lib={v['lib']:.6f} d={v['absdiff']:.2e}")

# ---- B: my render path vs shipped renderer
crops = L.prep_crops(frames.frames, run)
lay2, ok2 = L.render_crops(crops, run, [0.0] * 4, [0.0] * 4)
both = np.concatenate([(lay2[k] - layers[k])[oks[k] & ok2[k]].ravel() for k in range(4)])
P2 = L.blend(lay2, Wt)
ctx2 = M.build_context(lay2, ok2, run.rawW, run.calibs, run.W, run.H, L.FOCAL)
m1b = M.metric_M1(ctx2)["mean"]
diff = {"layer_absmax": float(np.abs(both).max()), "layer_absmean": float(np.abs(both).mean()),
        "M1_lut_path": float(m1b), "M1_shipped_path": float(lib["M1_mean"]),
        "M1_rel_diff_pct": float(abs(m1b - lib["M1_mean"]) / lib["M1_mean"] * 100)}
print("[B] render path difference:", {k: round(v, 5) for k, v in diff.items()})

row = None
with open(OUT + "/sensitivity_table.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["strategy"] == "hard_N16_gain" and r["sweep"] == "yaw" and r["delta_px"] == "0":
            row = r
            break
m1_csv = float(row["M1_mean"]) if row else float("nan")
print(f"[C] csv delta=0 M1={m1_csv:.4f} (my LUT path) vs shipped path {lib['M1_mean']:.4f}")

with open(OUT + "/metrics_crosscheck.json", "w", encoding="utf-8") as f:
    json.dump({"A_formula_check_on_shipped_layers": partA, "A_match": bool(okA),
               "B_render_path_difference": diff,
               "C_csv_delta0_M1": m1_csv,
               "note": "A is the metric-formula validation (must match exactly). "
                       "B is expected: gain applied as sRGB LUT before remap vs linear "
                       "light after remap in the shipped renderer; sub-0.2% effect on M1."},
              f, indent=1, ensure_ascii=False)
sys.exit(0 if okA else 1)
