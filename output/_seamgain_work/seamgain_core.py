"""Seam + gain synthesis work product (combiner agent).

Only *imports* the public library in ``avm_pipeline/src``; geometry (lut.bin)
and the calibrated gain values are never modified.  ``seam_core.py`` is a
local copy of the L2 seam builder helper (sha256 recorded in the manifest) so
that re-running this work is reproducible.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path("/home/a1/hik-4/avm_pipeline/src")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from common import SEAM_PAIRS, atomic_write_json, sha256_file, timestamp_iso  # noqa: E402
from energy import ec_term, ed_term, eg_term  # noqa: E402
from geom import load_calib, seam_eq_locus_all, theta_field  # noqa: E402
from lutio import read_lut, read_weight, write_weight  # noqa: E402
from pack import pack_run  # noqa: E402
from render import render, save_panorama  # noqa: E402
from weights import softmax_weights  # noqa: E402

import seam_core as core  # noqa: E402

W, H = 3072, 768
GEOM = Path("/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1")
GAIN_RUN = Path("/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1")
CALIB = Path("/home/a1/hik-4/Calibration/2027-12-4_1_1840")
AUDIT = Path("/home/a1/hik-4/hik-quad_gpu/data/audit-1840")
OUT_ROOT = Path("/home/a1/hik-4/avm_pipeline/output")
BAND_W_MIN = 0.05
LAM = 0.05
KAPPA = 0.05
SIGMA_D = 24.0
ENERGY_W = (0.4, 0.4, 0.2)
CORRIDORS = (96, 128)
FEATHERS = (8, 16)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def load_frames(directory: Path = AUDIT) -> list[np.ndarray]:
    frames = []
    for camera in range(4):
        image = cv2.imread(str(directory / f"cam{camera}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(directory / f"cam{camera}.png")
        frames.append(image)
    return frames


def gain_payload() -> dict:
    return json.loads((GAIN_RUN / "gain.json").read_text(encoding="utf-8"))


def load_geometry(recompute: bool = False) -> dict:
    """theta (4,H,W), strict masks, maps, base ramp8 weights, x_eq."""
    cache = WORK / "geom_gain.npz"
    if cache.is_file() and not recompute:
        data = np.load(cache)
        return {
            "theta": data["theta"],
            "strict": data["strict"],
            "maps": [(data["mapx"][c], data["mapy"][c]) for c in range(4)],
            "base": [data["base"][c] for c in range(4)],
            "x_eq": data["x_eq"],
        }
    records = load_calib(str(CALIB))
    theta = np.stack([
        theta_field(record["intr"], record["extr"], W, H, 360.0, chunk_rows=128)
        for record in records
    ]).astype(np.float32)
    maps = []
    for camera in range(4):
        mapx, mapy, _header, _dtype = read_lut(str(GEOM / f"camera_{camera}/lut.bin"))
        maps.append((mapx.astype(np.float32), mapy.astype(np.float32)))
    strict = np.stack([np.isfinite(theta[c]) & (maps[c][0] >= 0.0) for c in range(4)])
    base = np.stack([read_weight(str(GEOM / f"camera_{camera}/weight.bin"))
                     for camera in range(4)]).astype(np.float32)
    x_eq, _tilt = seam_eq_locus_all([r["intr"] for r in records],
                                    [r["extr"] for r in records], W, H, 360.0)
    np.savez_compressed(cache, theta=theta, strict=strict,
                        mapx=np.stack([m[0] for m in maps]),
                        mapy=np.stack([m[1] for m in maps]), base=base,
                        x_eq=x_eq.astype(np.float32))
    return {"theta": theta, "strict": strict, "maps": maps, "base": base,
            "x_eq": x_eq.astype(np.float32)}


def onehot_weights(maps, strict) -> list[np.ndarray]:
    return [strict[c].astype(np.float32) for c in range(4)]


def render_camera_panoramas(frames, maps, strict, gains) -> list[np.ndarray]:
    zeros = np.zeros((H, W), np.float32)
    out = []
    for camera in range(4):
        weights = [(strict[camera].astype(np.float32) if k == camera else zeros)
                   for k in range(4)]
        out.append(render(frames, maps, weights, gains=gains))
    return out


def gray_layers(panoramas, strict) -> list[np.ndarray]:
    layers = []
    for camera, pano in enumerate(panoramas):
        gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray[~strict[camera]] = np.nan
        layers.append(gray)
    return layers


# ---------------------------------------------------------------------------
# energy in the gain-applied photometric domain
# ---------------------------------------------------------------------------
def build_energy(gain_layers, strict, base, recompute: bool = False) -> dict:
    cache = WORK / "energy_gain.npz"
    if cache.is_file() and not recompute:
        data = np.load(cache)
        return {key: data[key] for key in data.files}
    out = {}
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        band = (base[camera_a] >= BAND_W_MIN) & (base[camera_b] >= BAND_W_MIN)
        region = band & strict[camera_a] & strict[camera_b]
        layer_a, layer_b = gain_layers[camera_a], gain_layers[camera_b]
        ec = ec_term(layer_a, layer_b)
        eg = eg_term(np.nan_to_num(layer_a, nan=0.0), np.nan_to_num(layer_b, nan=0.0))
        disparity, dstat = core.block_disparity(
            np.nan_to_num(layer_a, nan=0.0), np.nan_to_num(layer_b, nan=0.0),
            region, block=16)
        ed = ed_term(disparity, 2.0, SIGMA_D, target_shape=(H, W))
        ec_n = core._norm_in_mask(ec, region)
        eg_n = core._norm_in_mask(eg, region)
        ed_n = core._norm_in_mask(ed, region)
        energy = (ENERGY_W[0] * ec_n + ENERGY_W[1] * eg_n
                  + ENERGY_W[2] * ed_n).astype(np.float32)
        energy[~region] = 1.0
        out[f"ec_{index}"] = ec_n
        out[f"eg_{index}"] = eg_n
        out[f"ed_{index}"] = ed_n
        out[f"energy_{index}"] = energy
        out[f"region_{index}"] = region
        out[f"band_{index}"] = band
        out[f"disparity_{index}"] = disparity
        out[f"P_{index}"] = np.array(int(np.count_nonzero(
            (np.abs(disparity) > 2.0) & region)))
        out[f"dstat_{index}"] = np.array(json.dumps(dstat))
    np.savez_compressed(cache, **out)
    return out


def solve_variant(energy, band, x_eq, strict, corridor: int, N: int) -> tuple[np.ndarray, list[dict]]:
    paths = np.full((H, 4), np.nan, np.float32)
    diags = []
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        path, diag = core.solve_path(
            energy[f"energy_{index}"], band[f"band_{index}"], x_eq[:, index],
            strict[camera_a], strict[camera_b],
            N=N, lam=LAM, kappa=KAPPA, corridor=corridor)
        paths[:, index] = path.astype(np.float32)
        finite = np.isfinite(path)
        dev = path[finite] - x_eq[finite, index]
        diag.update({
            "pair": list(SEAM_PAIRS[index]),
            "x_eq_top": float(x_eq[0, index]),
            "x_eq_bottom": float(x_eq[-1, index]),
            "path_top": float(path[0]) if np.isfinite(path[0]) else None,
            "path_bottom": float(path[-1]) if np.isfinite(path[-1]) else None,
            "path_median": float(np.nanmedian(path)),
            "path_min": float(np.min(path[finite])) if finite.any() else None,
            "path_max": float(np.max(path[finite])) if finite.any() else None,
            "mean_offset_px": float(np.mean(dev)) if dev.size else 0.0,
            "mean_abs_dev_px": float(np.mean(np.abs(dev))) if dev.size else 0.0,
            "finite_rows": int(np.count_nonzero(finite)),
            "excluded_rows": int(H - np.count_nonzero(finite)),
        })
        diags.append(diag)
    verify = core.check_paths_on_valid(paths, strict)
    if verify["invalid_rows"]:
        raise AssertionError(f"path leaves strict-valid columns: {verify}")
    return paths, diags


# ---------------------------------------------------------------------------
# knife-edge statistics along a seam path
# ---------------------------------------------------------------------------
def knife_stats(paths: np.ndarray, layers: list[np.ndarray], strict: np.ndarray,
                N: int, x_eq: np.ndarray | None = None) -> dict:
    """Per-row |I_a - I_b| across a seam path.

    Two readings are reported, both in *nearest integer columns*:

    ``near``  the nearest columns on each side of the seam centre:
              ``xl = round(x_s) - 1``, ``xr = round(x_s) + 1``.  This is the
              raw knife-edge residual independent of the feather width, so it
              is the fair basis for comparing N=8 vs N=16.
    ``cut``   the nearest *pure-camera* columns just outside the N-px feather:
              ``xl = floor(x_s - N/2) - 1``, ``xr = ceil(x_s + N/2) + 1``.
              This is the step the feather has to reconcile.
    """
    per_seam = []
    pooled = {"near": [], "cut": []}
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        steps_near, steps_cut = [], []
        rows = 0
        for row in range(H):
            value = float(paths[row, index])
            if not math.isfinite(value):
                continue
            centre = int(round(value))
            left_near = min(max(centre - 1, 0), W - 1)
            right_near = min(max(centre + 1, 0), W - 1)
            left_cut = min(max(int(math.floor(value - N / 2.0)) - 1, 0), W - 1)
            right_cut = min(max(int(math.ceil(value + N / 2.0)) + 1, 0), W - 1)
            if not (strict[camera_a, row, left_near] and strict[camera_b, row, right_near]):
                continue
            step_near = abs(float(layers[camera_a][row, left_near])
                            - float(layers[camera_b][row, right_near]))
            step_cut = abs(float(layers[camera_a][row, left_cut])
                           - float(layers[camera_b][row, right_cut]))
            if math.isfinite(step_near) and math.isfinite(step_cut):
                steps_near.append(step_near)
                steps_cut.append(step_cut)
                rows += 1
        near = np.asarray(steps_near, np.float64)
        cut = np.asarray(steps_cut, np.float64)
        pooled["near"].append(near)
        pooled["cut"].append(cut)

        def _sum(values):
            return {
                "p50": float(np.percentile(values, 50)) if values.size else None,
                "p95": float(np.percentile(values, 95)) if values.size else None,
                "max": float(values.max()) if values.size else None,
                "rows_gt30": int(np.count_nonzero(values > 30.0)),
                "rows_gt60": int(np.count_nonzero(values > 60.0)),
            }

        per_seam.append({"pair": list(SEAM_PAIRS[index]), "rows": int(rows),
                         "near": _sum(near), "cut": _sum(cut)})
    out = {"per_seam": per_seam}
    for key in ("near", "cut"):
        values = np.concatenate(pooled[key]) if pooled[key] else np.zeros(0)
        out[key] = {
            "N": int(N),
            "rows": int(values.size),
            "p50": float(np.percentile(values, 50)) if values.size else None,
            "p95": float(np.percentile(values, 95)) if values.size else None,
            "max": float(values.max()) if values.size else None,
            "rows_gt30": int(np.count_nonzero(values > 30.0)),
            "rows_gt60": int(np.count_nonzero(values > 60.0)),
            "seam_p95": [float(np.percentile(v, 95)) if v.size else None
                         for v in pooled[key]],
        }
    return out


def hard3_p95(panorama: np.ndarray, paths: np.ndarray) -> dict:
    """|Y(x_s+3)-Y(x_s-3)| p95 on a *rendered* panorama, per seam."""
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY).astype(np.float32)
    per_seam = []
    pooled = []
    for index in range(4):
        diffs = []
        for row in range(H):
            value = float(paths[row, index])
            if not math.isfinite(value):
                continue
            left = min(max(int(round(value)) - 3, 0), W - 1)
            right = min(max(int(round(value)) + 3, 0), W - 1)
            diffs.append(abs(float(gray[row, right]) - float(gray[row, left])))
        values = np.asarray(diffs, np.float64)
        pooled.append(values)
        per_seam.append({"pair": list(SEAM_PAIRS[index]),
                         "p50": float(np.percentile(values, 50)) if values.size else None,
                         "p95": float(np.percentile(values, 95)) if values.size else None,
                         "max": float(values.max()) if values.size else None})
    allv = np.concatenate(pooled)
    return {"per_seam": per_seam,
            "summary": {"p50": float(np.percentile(allv, 50)),
                        "p95": float(np.percentile(allv, 95)),
                        "max": float(allv.max())}}


# ---------------------------------------------------------------------------
# weights / packing
# ---------------------------------------------------------------------------
def build_seam_weights(paths, strict, theta, base, x_eq, N) -> tuple[list[np.ndarray], dict]:
    weights, stats = core.synthesize_weights(base, paths, strict, theta, N, x_eq)
    core.assert_weights(weights, f"seamgain N={N}")
    return weights, stats


def weight_assertions(weights, maps) -> dict:
    stack = np.stack(weights).astype(np.float64)
    total = stack.sum(axis=0)
    positive = total > 1e-12
    map_valid = np.stack([(maps[c][0] >= 0.0) & (maps[c][1] >= 0.0) for c in range(4)])
    violations = int(np.count_nonzero((stack > 1e-7) & ~map_valid))
    holes = int(np.count_nonzero(positive & (total < 1.0 - 1e-4)))
    return {
        "sum_min": float(total.min()),
        "sum_max": float(total.max()),
        "max_abs_sum_error": float(np.max(np.abs(total[positive] - 1.0))) if positive.any() else 0.0,
        "holes": holes,
        "negative_pixels": int(np.count_nonzero(stack < -1e-7)),
        "weight_gt_one_pixels": int(np.count_nonzero(stack > 1.0 + 1e-6)),
        "map_invalid_where_weight_positive": violations,
        "zero_coverage_pixels": int(np.count_nonzero(~positive)),
        "weight_sha256": [("sha256:" + sha256_file_bytes(w.astype(np.float32).tobytes()))
                          for w in weights],
    }


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def copy_calibration(stage: Path) -> None:
    import shutil
    for camera in range(4):
        target = stage / f"camera_{camera}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin"):
            shutil.copy2(GEOM / f"camera_{camera}" / name, target / name)


def attach_gain(stage: Path, payload: dict) -> None:
    import shutil
    shutil.copy2(GAIN_RUN / "gain.json", stage / "gain.json")
    for camera in range(4):
        shutil.copy2(GAIN_RUN / "gain.json", stage / f"camera_{camera}" / "gain.json")


def finalize_manifest(run_dir: Path, extras: dict) -> dict:
    """Recompute checksums of every payload file, then merge ``extras``."""
    import hashlib

    root = Path(run_dir)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        checksums[path.relative_to(root).as_posix()] = "sha256:" + digest.hexdigest()
    manifest["checksums"] = checksums
    manifest["file_count"] = len(checksums) + 1
    for key, value in extras.items():
        manifest[key] = value
    atomic_write_json(manifest_path, manifest)
    return manifest


def measurement_table(run_ids: list[str], metrics_by_run: dict) -> list[dict]:
    rows = []
    for run_id in run_ids:
        record = metrics_by_run[run_id]
        metrics = record["metrics"]
        rows.append({
            "variant": run_id,
            "M1.mean": metrics["M1"]["mean"],
            "M1.p90": metrics["M1"]["p90"],
            "M1_star.band": metrics["M1_star"]["band"],
            "M2.frac": metrics["M2"]["frac"],
            "M3a.step_p50": metrics["M3"]["a_step_p50"],
            "M3b.step_p50": metrics["M3"]["b_step_p50"],
            "M3.hard_p95": metrics["M3"]["hard_p95"],
            "M6.psnr": metrics["M6"]["psnr"],
            "M5.band05": metrics["M5"]["band05"],
            "knife_p95": record.get("knife_p95"),
            "knife_rows_gt30": record.get("knife_rows_gt30"),
            "seam_path_source": record.get("seam_path_source"),
        })
    return rows
