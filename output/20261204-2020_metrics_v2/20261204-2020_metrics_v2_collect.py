#!/usr/bin/env python3
"""Collect M3c / M3a-b / B numbers for the five existing runs (read-only).

Never writes into a run directory: metrics.evaluate(write_json=False).
Frames: hik-quad_gpu/data/audit-1840 (static, frozen).
Extra: a same-seam comparison (geom_v1 vs N=32 both evaluated on the N=32
seam lines) so the M3a/M3b delta is not confounded by the 52.7 px seam shift.
"""
import json, os, sys, time
sys.path.insert(0, "/home/a1/hik-4/avm_pipeline/src")
import numpy as np
import metrics as M

FRAMES = "/home/a1/hik-4/hik-quad_gpu/data/audit-1840"
OUT = os.path.dirname(os.path.abspath(__file__))
N32 = "/home/a1/hik-4/avm_pipeline/output/20261204-1725_seamgain32_v1"
RUNS = [
    ("base_v1", "/home/a1/hik-4/Calibration/2027-12-4_1_1840"),
    ("geom_v1_ramp8", "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1"),
    ("seam_v1", "/home/a1/hik-4/avm_pipeline/output/20261204-1505_seam_v1"),
    ("seamgain_v1", "/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1"),
    ("seamgain32_v1", N32),
]

def main():
    raw = {}
    for name, d in RUNS:
        t = time.time()
        res = M.evaluate(FRAMES, d, None, None, n_cam=4, write_json=False,
                         ref_weights_dir=None)
        raw[name] = {"run_dir": d, "metrics": res["metrics"],
                     "out": {k: res.get(k) for k in ("out", "frames", "band")},
                     "seconds": round(time.time() - t, 1)}
        print("%-16s %6.1f s  M3c.shift_p50=%.2f explained=%.3f B.gap=%.3f B.M1=%.2f"
              % (name, time.time() - t, res["metrics"]["M3c"].get("shift_p50", float("nan")),
                 res["metrics"]["M3c"].get("explained_frac", float("nan")),
                 res["metrics"]["B"].get("gap_frac", float("nan")),
                 res["metrics"]["B"].get("inband_M1", float("nan"))), flush=True)

    # --- same-seam comparison (both runs on the delivered seam lines) ------
    sp = np.load(os.path.join(N32, "seam_paths.npy"))
    same = {}
    for name, d in (("geom_v1_ramp8", RUNS[1][1]), ("seamgain32_v1", N32)):
        run = M.load_run(d)
        fs = M.load_frames(FRAMES)
        layers, oks = M.render_layers(fs.frames, run)
        ctx = M.build_context(layers, oks, run.rawW, run.calibs, run.W, run.H,
                              run.W / (2 * np.pi), seam_paths=sp,
                              map_valid=M.strict_map_valid(run))
        m3 = M.metric_M3(ctx)
        m3c = M.metric_M3c(ctx)
        same[name] = {"M3a": m3, "M3c": m3c}
        print("same-seam %-14s M3a.step_p50=%.3f M3b.step_p50=%.3f "
              "M3c.shift_p50=%.2f dy=%.2f expl=%.3f"
              % (name, m3["a_step_p50"], m3["b_step_p50"],
                 m3c["shift_p50"], m3c["dy_p50"], m3c["explained_frac"]), flush=True)

    json.dump({"runs": raw, "same_seam": same},
              open(os.path.join(OUT, "20261204-2020_metrics_v2_raw.json"), "w"),
              indent=1)
    print("wrote raw json")

if __name__ == "__main__":
    main()
