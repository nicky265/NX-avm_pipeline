"""Build the L2 seam run: strict-valid DP + feathered weights, then pack.

Usage:
    python3 build_seam.py --N 16 --version 1 [--no-pack] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path("/home/a1/hik-4/avm_pipeline/src")
sys.path.insert(0, str(SRC))
WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seam_work")
GEOM_RUN = Path("/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1")
CALIB = Path("/home/a1/hik-4/Calibration/2027-12-4_1_1840")
AUDIT = Path("/home/a1/hik-4/hik-quad_gpu/data/audit-1840")
OUT_ROOT = Path("/home/a1/hik-4/avm_pipeline/output")

import seam_core as core  # noqa: E402
from common import SEAM_PAIRS, atomic_write_json, sha256_file  # noqa: E402
from geom import load_calib, seam_eq_locus_all  # noqa: E402
from lutio import read_lut, read_weight, write_weight  # noqa: E402
from pack import pack_run  # noqa: E402

W, H = 3072, 768
BAND_W_MIN = 0.05
CORRIDOR = 96
LAM = 0.05
KAPPA = 0.05
SIGMA_D = 24.0


def load_frames(directory: Path) -> list[np.ndarray]:
    frames = []
    for camera in range(4):
        image = cv2.imread(str(directory / f"cam{camera}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(directory / f"cam{camera}.png")
        frames.append(image)
    return frames


def load_geometry():
    theta = np.load(WORK / "theta.npz")["theta"]
    strict = np.stack([np.load(WORK / f"strict_{c}.npy") for c in range(4)])
    recs = load_calib(str(CALIB))
    x_eq, tilt = seam_eq_locus_all([r["intr"] for r in recs], [r["extr"] for r in recs],
                                   W, H, 360.0)
    base = [read_weight(str(GEOM_RUN / f"camera_{c}/weight.bin")) for c in range(4)]
    maps = []
    for camera in range(4):
        mapx, mapy, _header, _dtype = read_lut(str(GEOM_RUN / f"camera_{camera}/lut.bin"))
        maps.append((mapx, mapy))
    return theta, strict, recs, x_eq, tilt, base, maps


def build_energy_cache(maps, strict, base):
    path = WORK / "energy_audit.npz"
    if path.is_file():
        data = np.load(path)
        return {key: data[key] for key in data.files}
    frames = load_frames(AUDIT)
    layers = [core.sample_gray_layer(frames[c], maps[c][0], maps[c][1], strict[c])
              for c in range(4)]
    cache = {"layers": np.stack(layers)}
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        band = (base[camera_a] >= BAND_W_MIN) & (base[camera_b] >= BAND_W_MIN)
        terms = core.seam_energy(layers[camera_a], layers[camera_b], band,
                                 strict[camera_a], strict[camera_b])
        for key in ("ec", "eg", "ed", "energy", "disparity"):
            cache[f"{key}_{index}"] = terms[key]
        cache[f"P_{index}"] = np.array(terms["P_pixels"])
        cache[f"dstat_{index}"] = np.array(json.dumps(terms["disparity_stats"]))
    np.savez_compressed(path, **cache)
    return {key: cache[key] for key in cache}


def excluded_stats(band: np.ndarray, strict_a: np.ndarray, strict_b: np.ndarray) -> dict:
    band_valid = band & strict_a & strict_b
    allowed = band
    dropped = allowed & ~band_valid
    rows = int(np.count_nonzero(dropped.any(axis=1)))
    # rows where the strict run does not cover the whole soft band
    inset_rows = 0
    for row in np.flatnonzero(band.any(axis=1)):
        idx = np.flatnonzero(band[row])
        vidx = np.flatnonzero(band_valid[row])
        if vidx.size == 0 or vidx[0] > idx[0] or vidx[-1] < idx[-1]:
            inset_rows += 1
    return {"excluded_pixels": int(np.count_nonzero(dropped)),
            "excluded_rows": rows,
            "rows_with_inset_run": inset_rows,
            "band_pixels": int(np.count_nonzero(band)),
            "band_valid_pixels": int(np.count_nonzero(band_valid))}


def build(N: int, run_id: str | None, version: int, pack: bool, force: bool) -> dict:
    t_start = time.time()
    theta, strict, recs, x_eq, tilt, base, maps = load_geometry()
    cache = build_energy_cache(maps, strict, base)

    paths = np.full((H, 4), np.nan, np.float32)
    diags = []
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        energy = cache[f"energy_{index}"]
        band = (base[camera_a] >= BAND_W_MIN) & (base[camera_b] >= BAND_W_MIN)
        path, diag = core.solve_path(energy, band, x_eq[:, index],
                                     strict[camera_a], strict[camera_b],
                                     N=N, lam=LAM, kappa=KAPPA, corridor=CORRIDOR)
        paths[:, index] = path
        band = (base[camera_a] >= BAND_W_MIN) & (base[camera_b] >= BAND_W_MIN)
        diag.update(excluded_stats(band, strict[camera_a], strict[camera_b]))
        diag["pair"] = list(SEAM_PAIRS[index])
        finite_dev = path[np.isfinite(path)] - x_eq[np.isfinite(path), index]
        diag["mean_offset_px"] = float(np.mean(finite_dev))
        diag["mean_abs_dev_px"] = float(np.mean(np.abs(finite_dev)))
        diag["finite_rows"] = int(np.count_nonzero(np.isfinite(path)))
        finite = np.isfinite(path)
        if finite.any():
            diag["path_min"] = float(np.min(path[finite]))
            diag["path_max"] = float(np.max(path[finite]))
            diag["path_median"] = float(np.median(path[finite]))
            diag["x_eq_min"] = float(np.nanmin(x_eq[:, index]))
            diag["x_eq_max"] = float(np.nanmax(x_eq[:, index]))
        diags.append(diag)

    verify = core.check_paths_on_valid(paths, strict)
    if verify["invalid_rows"]:
        raise AssertionError(f"path leaves strict-valid columns: {verify}")

    weights, wstats = core.synthesize_weights(base, paths, strict, theta, N, x_eq)
    core.assert_weights(weights, f"N={N}")

    # order for the evaluator (cyclic panorama order starting at cam0)
    target_pairs = core.metrics_pair_order()
    paths_eval = core.to_metrics_order(paths, target_pairs)
    x_eq_eval = core.to_metrics_order(x_eq, target_pairs)
    diag_eval = [diags[[tuple(p) for p in SEAM_PAIRS].index(p)] for p in target_pairs]

    stage = WORK / f"stage_N{N}"
    if stage.exists():
        shutil.rmtree(stage)
    for camera in range(4):
        target = stage / f"camera_{camera}"
        target.mkdir(parents=True)
        for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin"):
            shutil.copy2(GEOM_RUN / f"camera_{camera}/{name}", target / name)
        write_weight(target / "weight.bin", weights[camera], camera)

    seam_payload = {
        "version": 1,
        "out_width": W,
        "out_height": H,
        "feather_px": int(N),
        "column_order": {
            "pairs": [list(p) for p in target_pairs],
            "source": "metrics.compute_seams cyclic panorama order (starts at cam0); "
                      "matches the evaluator's seam_paths handling",
        },
        "dp": {
            "lambda": LAM,
            "kappa": KAPPA,
            "corridor_px": CORRIDOR,
            "sigma_d_px": SIGMA_D,
            "weights": list(core.ENERGY_WEIGHTS),
            "band_w_min": BAND_W_MIN,
            "disparity_block_px": 16,
            "path_source": "strict-valid DP; fold-back and map-invalid columns removed",
        },
        "seams": [
            {
                "pair": list(pair),
                "camera_a_side": "lower x (left)",
                "x_eq_top": float(x_eq_eval[0, i]),
                "x_eq_bottom": float(x_eq_eval[-1, i]),
                "path_npy": "seam_paths.npy",
                "path_row": int(i),
                "path_min": float(diag_eval[i]["path_min"]),
                "path_max": float(diag_eval[i]["path_max"]),
                "path_median": float(diag_eval[i]["path_median"]),
                "swing_px": float(diag_eval[i]["path_max"] - diag_eval[i]["path_min"]),
                "mean_offset_px": float(diag_eval[i]["mean_offset_px"]),
                "mean_abs_dev_px": float(diag_eval[i]["mean_abs_dev_px"]),
                "excluded_rows": int(diag_eval[i]["excluded_rows"]),
                "excluded_pixels": int(diag_eval[i]["excluded_pixels"]),
                "rows_with_inset_run": int(diag_eval[i]["rows_with_inset_run"]),
            }
            for i, pair in enumerate(target_pairs)
        ],
        "diagnostics": {
            "paths": [{k: v for k, v in d.items() if k != "runs"} for d in diag_eval],
            "weights": wstats,
            "path_validity_check": verify,
        },
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_write_json(stage / "seam.json", seam_payload)
    np.save(stage / "seam_paths.npy", paths_eval.astype(np.float32))

    report = {
        "N": N,
        "run_id": run_id,
        "stage": str(stage),
        "paths_internal_order": [list(p) for p in SEAM_PAIRS],
        "paths_eval_order": [list(p) for p in target_pairs],
        "x_eq_top": {str(p): float(x_eq[0, i]) for i, p in enumerate(SEAM_PAIRS)},
        "x_eq_bottom": {str(p): float(x_eq[-1, i]) for i, p in enumerate(SEAM_PAIRS)},
        "path_top": {str(p): (float(paths[0, i]) if np.isfinite(paths[0, i]) else None)
                     for i, p in enumerate(SEAM_PAIRS)},
        "path_bottom": {str(p): (float(paths[-1, i]) if np.isfinite(paths[-1, i]) else None)
                        for i, p in enumerate(SEAM_PAIRS)},
        "path_median": {str(p): float(np.nanmedian(paths[:, i]))
                        for i, p in enumerate(SEAM_PAIRS)},
        "diagnostics": [{k: v for k, v in d.items() if k != "runs"} for d in diags],
        "weight_stats": wstats,
        "path_validity_check": verify,
        "N_scan_seconds": time.time() - t_start,
    }
    atomic_write_json(WORK / f"build_N{N}.json", report)

    if pack:
        if run_id is None:
            from common import make_run_id
            run_id = make_run_id(tech="seam", version=version)
        destination = pack_run(str(stage), str(OUT_ROOT), run_id=run_id, tech="seam",
                               version=version, ramp=8.0, feather_n=N,
                               calibration_src=str(CALIB), force=force)
        # extend the manifest with the seam contract (manifest itself is not
        # covered by its own checksums)
        manifest_path = Path(destination) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["seam"] = {
            "mode": "dp",
            "feather_N": int(N),
            "band_w_min": BAND_W_MIN,
            "corridor_px": CORRIDOR,
            "lambda": LAM,
            "kappa": KAPPA,
            "sigma_d_px": SIGMA_D,
            "energy_weights": list(core.ENERGY_WEIGHTS),
            "column_order_pairs": [list(p) for p in target_pairs],
            "seams": seam_payload["seams"],
            "excluded_rows_per_seam": {str(p): int(diag_eval[i]["excluded_rows"])
                                       for i, p in enumerate(target_pairs)},
            "path_validity_check": verify,
        }
        manifest["geometry"] = {
            "lut_source_run": str(GEOM_RUN),
            "lut_sha256": {
                f"camera_{c}/lut.bin": sha256_file(str(GEOM_RUN / f"camera_{c}/lut.bin"))
                for c in range(4)
            },
            "geometry_unchanged": True,
            "note": "lut.bin copied byte-for-byte from the geom_v1 run; only weight.bin "
                    "was regenerated.",
        }
        atomic_write_json(manifest_path, manifest)
        report["run_dir"] = str(destination)
        atomic_write_json(WORK / f"build_N{N}.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=16)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-pack", action="store_true")
    parser.add_argument("--scan", action="store_true",
                        help="pack as a scan run (tech seam-scanN)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id
    if args.scan and run_id is None:
        stamp = time.strftime("%Y%m%d-%H%M")
        run_id = f"{stamp}_seam-scan{args.N}_v1"
    report = build(args.N, run_id, args.version, not args.no_pack, args.force)
    print(json.dumps({k: report[k] for k in ("N", "path_top", "path_bottom",
                                            "path_median", "weight_stats")},
                     indent=1))
    for d in report["diagnostics"]:
        print(d["pair"], "rows", d["band_rows"], "missing", d["missing_rows"],
              "narrow", d["narrow_rows"], "fallback_run", d["fallback_run_rows"],
              "excluded_rows", d["excluded_rows"], "swing", round(d["swing_px"], 2),
              "dev", round(d["mean_abs_dev_px"], 2), "endpoints", d["endpoints"])
    print("seconds", round(report["N_scan_seconds"], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
