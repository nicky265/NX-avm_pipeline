"""Helpers: stage a run dir (hardlinked geometry + chosen ramp weights + gain) and evaluate."""
import json, os, sys, shutil
import numpy as np

AVM = "/home/a1/hik-4/avm_pipeline"
sys.path.insert(0, os.path.join(AVM, "src"))
from common import atomic_write_text, sha256_file
from lutio import read_weight, theta_field, write_weight
from weights import softmax_weights
import metrics

GEOM = os.path.join(AVM, "20261204-1405_geom_v1")
AUDIT = "/home/a1/hik-4/hik-quad_gpu/data/audit-1840"
FULLRES = "/home/a1/hik-4/hik-quad_gpu/data/replay/fullres_frames"
BASE_SIGMA35 = "/home/a1/hik-4/Calibration/2027-12-4_1_1840"
_THETA_CACHE = os.path.join(AVM, "output", "gain-builder", "theta_geom_v1.npz")


def load_theta():
    if os.path.isfile(_THETA_CACHE):
        d = np.load(_THETA_CACHE)
        return [d[f"c{k}"] for k in range(4)]
    th = theta_field(GEOM, 3072, 768)
    np.savez_compressed(_THETA_CACHE, **{f"c{k}": th[k] for k in range(4)})
    return th


def stage_run(out_dir, ramp, gain_path=None, base=GEOM, force=True):
    if force and os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    theta = load_theta() if base == GEOM else theta_field(base, 3072, 768)
    ws, stats = softmax_weights(theta, ramp_deg=float(ramp), trunc=1e-3)
    for k in range(4):
        d = os.path.join(out_dir, f"camera_{k}")
        os.makedirs(d, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin"):
            src = os.path.join(base, f"camera_{k}", name)
            dst = os.path.join(d, name)
            if not os.path.isfile(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        write_weight(os.path.join(d, "weight.bin"), ws[k], k)
    if gain_path:
        gj = json.load(open(gain_path, "r", encoding="utf-8"))
        shutil.copy2(gain_path, os.path.join(out_dir, "gain.json"))
        for k in range(4):
            shutil.copy2(gain_path, os.path.join(out_dir, f"camera_{k}", "gain.json"))
    return stats


def eval_run(run_dir, frames_dir, baseline_dir=None, tag=""):
    res = metrics.evaluate(frames_dir, run_dir,
                           baseline_dir=baseline_dir, write_json=False)
    mm = res["metrics"]
    line = {
        "tag": tag, "run": os.path.basename(run_dir),
        "M1.mean": mm["M1"]["mean"], "M1.p90": mm["M1"]["p90"],
        "M1s.band": mm["M1_star"]["band"], "M1s.pano": mm["M1_star"]["pano"],
        "M2": mm["M2"]["frac"], "M2s": mm["M2_star"]["frac"],
        "M3a": mm["M3"]["a_step_p50"], "M3a_dE": mm["M3"]["a_dE_p50"],
        "M3b": mm["M3"]["b_step_p50"], "M3b_dE": mm["M3"]["b_dE_p50"],
        "M4.med_far": mm["M4"]["med_far"], "M4.p90_far": mm["M4"]["p90_far"],
        "M5.band25": mm["M5"]["band25"], "M5.support": mm["M5"]["support"],
        "M6.psnr": mm["M6"]["psnr"], "M6.psnr_far": mm["M6"].get("psnr_far"),
        "frames": res["frames"]["dir"], "flags": res["flags"],
    }
    return line, res
