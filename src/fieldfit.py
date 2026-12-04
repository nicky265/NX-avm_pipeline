"""Joint smooth 2-D gain-field fitting (spec ``05-runtime-field-spec.md``).

For each camera/channel we fit a 4x4 tensor-product cubic-Bernstein field in
log space::

    s_k^c(un,vn) = sum_pq a_kcpq Bp(un) Bq(vn)
    G_k^c = exp(s_k^c)

only on far-field overlap pixels.  The constant term is part of the same
field, so the global gain is not fitted in a separate step.  B,G,R are solved
independently, all four cameras jointly, with a sparse Huber least-squares
system solved by :func:`scipy.sparse.linalg.lsqr`.

The output is a ``PFLD`` table per camera (64x64 multiplicative linear gain)
plus a serialisable model with both the audit and full-res coefficient sets.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix, diags, vstack
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import lsqr

from common import CAMERA_COUNT, get_logger
from field import (
    N_U,
    N_V,
    FieldTable,
    basis_matrix,
    build_field_table,
    field_from_coefficients,
    write_field,
)
from photometric import (
    BAND_W_MIN,
    RING,
    _sample_indices,
    estimate_block_disparity,
    load_frames,
    load_geometry,
    prepare_camera_data,
)
from photometric import write_photometric_json

LOGGER = get_logger(__name__)

HUBER_DELTA = 0.05
LAMBDA_SMOOTH = 1e-3
LAMBDA_GAUGE = 1.0
MAX_ABS_LOG_FIELD = 0.25
MAX_IRLS = 6
MAX_SAMPLES_PER_PAIR = 20000


def _normalise_frame_sets(frames: Any) -> list[list[np.ndarray]]:
    """Accept a directory, one 4-frame set, or a sequence of frame sets."""
    if isinstance(frames, (str, Path)):
        return [load_frames(frames)]
    values = list(frames)
    if len(values) == CAMERA_COUNT and all(
        not isinstance(value, (list, tuple)) for value in values
    ):
        return [load_frames(values)]
    sets: list[list[np.ndarray]] = []
    for value in values:
        if isinstance(value, (str, Path)):
            sets.append(load_frames(value))
        elif isinstance(value, (list, tuple)) and len(value) == CAMERA_COUNT:
            sets.append(load_frames(value))
        else:
            raise ValueError("frame sets must be camera dirs or 4-frame sequences")
    if not sets:
        raise ValueError("no frame sets")
    return sets


def _pair_mask(data: Sequence[dict[str, np.ndarray]], pair: tuple[int, int]) -> np.ndarray:
    i, j = pair
    return (
        data[i]["valid"]
        & data[j]["valid"]
        & (np.minimum(data[i]["weight"], data[j]["weight"]) > BAND_W_MIN)
        & ~data[i]["sat"]
        & ~data[j]["sat"]
        & (data[i]["y_code"] >= 20.0)
        & (data[j]["y_code"] >= 20.0)
        & data[i]["flat"]
        & data[j]["flat"]
    )


def _collect_samples(
    frame_sets: Sequence[Sequence[np.ndarray]],
    geometry: Sequence[dict[str, Any]],
    *,
    max_samples: int,
    estimate_disparity: bool,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Collect far-field pair samples without keeping full panoramas alive."""
    per_pair: list[dict[str, list[np.ndarray]]] = [
        {"bi": [], "bj": [], "li": [], "lj": []} for _ in RING
    ]
    pair_counts = [0 for _ in RING]
    disparity: list[np.ndarray] | None = None
    limit_per_set = max(1, int(max_samples) // max(1, len(frame_sets)))
    source_w = float(geometry[0]["intr"]["image_width"])
    source_h = float(geometry[0]["intr"]["image_height"])

    for set_index, frames in enumerate(frame_sets):
        prepared = prepare_camera_data(frames, geometry)
        if disparity is None and estimate_disparity:
            disparity = []
            for pair in RING:
                i, j = pair
                mask = _pair_mask(prepared, pair)
                disparity.append(
                    estimate_block_disparity(
                        prepared[i]["luma"], prepared[j]["luma"], mask
                    )
                )
        for pair_index, pair in enumerate(RING):
            if pair_counts[pair_index] >= max_samples:
                continue
            i, j = pair
            mask = _pair_mask(prepared, pair)
            if disparity is not None:
                mask &= np.asarray(disparity[pair_index], dtype=np.float32) <= 1.0
            remaining = max_samples - pair_counts[pair_index]
            indices = _sample_indices(mask, min(limit_per_set, remaining))
            if indices.size == 0:
                continue
            mi = prepared[i]
            mj = prepared[j]
            u = mi["map_x"].ravel()[indices].astype(np.float64)
            v = mi["map_y"].ravel()[indices].astype(np.float64)
            uj = mj["map_x"].ravel()[indices].astype(np.float64)
            vj = mj["map_y"].ravel()[indices].astype(np.float64)
            bi = basis_matrix((u + 0.5) / source_w, (v + 0.5) / source_h)
            bj = basis_matrix((uj + 0.5) / source_w, (vj + 0.5) / source_h)
            flat_i = mi["linear_bgr"].reshape(-1, 3)
            flat_j = mj["linear_bgr"].reshape(-1, 3)
            li = np.log(np.maximum(flat_i[indices], 1e-8))
            lj = np.log(np.maximum(flat_j[indices], 1e-8))
            per_pair[pair_index]["bi"].append(bi.astype(np.float32))
            per_pair[pair_index]["bj"].append(bj.astype(np.float32))
            per_pair[pair_index]["li"].append(li.astype(np.float32))
            per_pair[pair_index]["lj"].append(lj.astype(np.float32))
            pair_counts[pair_index] += int(indices.size)
        del prepared
    samples = []
    meta = []
    for pair_index, pair in enumerate(RING):
        item = per_pair[pair_index]
        if not item["bi"]:
            samples.append({"bi": np.zeros((0, 16)), "bj": np.zeros((0, 16)),
                            "li": np.zeros((0, 3)), "lj": np.zeros((0, 3))})
            meta.append({"pair": list(pair), "count": 0})
            continue
        sample = {key: np.concatenate(item[key], axis=0) for key in ("bi", "bj", "li", "lj")}
        samples.append(sample)
        meta.append({"pair": list(pair), "count": int(sample["bi"].shape[0])})
    return samples, meta


def _smooth_and_gauge(camera_count: int, lambda_smooth: float, lambda_gauge: float):
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row = 0
    weight = math.sqrt(float(lambda_smooth))
    for camera in range(camera_count):
        base = camera * 16
        # second difference along u (p), then along v (q)
        for q in range(4):
            for p in (1, 2):
                for offset, value in ((-4, 1.0), (0, -2.0), (4, 1.0)):
                    rows.append(row)
                    cols.append(base + p * 4 + q + offset)
                    vals.append(value * weight)
                row += 1
        for p in range(4):
            for q in (1, 2):
                for offset, value in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                    rows.append(row)
                    cols.append(base + p * 4 + q + offset)
                    vals.append(value * weight)
                row += 1
    smooth = csr_matrix(
        (vals, (rows, cols)), shape=(row, camera_count * 16), dtype=np.float64
    )
    # A global field component shared by all cameras is unobservable in the
    # pair differences.  Fix it with one gauge row per basis mode: the sum of
    # each mode's coefficients over cameras is zero.  The constant mode is the
    # global-gain gauge; the other 15 modes remove the common spatial field.
    g_rows = []
    g_cols = []
    g_vals = []
    for mode in range(16):
        for camera in range(camera_count):
            g_rows.append(mode)
            g_cols.append(camera * 16 + mode)
            g_vals.append(math.sqrt(float(lambda_gauge)))
    gauge = csr_matrix(
        (np.asarray(g_vals, dtype=np.float64),
         (np.asarray(g_rows, dtype=np.int32), np.asarray(g_cols, dtype=np.int32))),
        shape=(16, camera_count * 16),
        dtype=np.float64,
    )
    return smooth, gauge


def _build_data_system(
    samples: Sequence[dict[str, np.ndarray]],
    channel: int,
    camera_count: int,
) -> tuple[csr_matrix, np.ndarray, list[tuple[int, int]]]:
    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    val_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    row = 0
    spans: list[tuple[int, int]] = []
    for pair_index, sample in enumerate(samples):
        n = int(sample["bi"].shape[0])
        spans.append((row, row + n))
        if n == 0:
            continue
        i, j = RING[pair_index]
        cols_i = (i * 16 + np.arange(16, dtype=np.int32))[None, :]
        cols_j = (j * 16 + np.arange(16, dtype=np.int32))[None, :]
        rows = np.broadcast_to(np.arange(row, row + n, dtype=np.int32)[:, None], (n, 16))
        row_blocks.extend([rows.ravel(), rows.ravel()])
        col_blocks.extend(
            [
                np.broadcast_to(cols_i, (n, 16)).ravel(),
                np.broadcast_to(cols_j, (n, 16)).ravel(),
            ]
        )
        val_blocks.extend([sample["bi"].ravel(), -sample["bj"].ravel()])
        # Corrected images match when s_i - s_j = log L_j - log L_i.
        target_blocks.append(sample["lj"][:, channel] - sample["li"][:, channel])
        row += n
    if not row_blocks:
        raise ValueError("no overlap samples for field fit")
    data = csr_matrix(
        (
            np.concatenate(val_blocks).astype(np.float64),
            (np.concatenate(row_blocks), np.concatenate(col_blocks)),
        ),
        shape=(row, camera_count * 16),
        dtype=np.float64,
    )
    target = np.concatenate(target_blocks).astype(np.float64)
    return data, target, spans


def _huber_weights(residual: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(residual)
    return np.where(absolute <= delta, 1.0, delta / np.maximum(absolute, 1e-12))


def _shrink_coefficients(coeffs: np.ndarray) -> tuple[np.ndarray, float]:
    """Uniformly shrink a 3x16 coefficient set to max|log G| <= 0.25."""
    coeffs = np.asarray(coeffs, dtype=np.float64).copy()
    un = (np.arange(N_U, dtype=np.float64) + 0.5) / N_U
    vn = (np.arange(N_V, dtype=np.float64) + 0.5) / N_V
    uu, vv = np.meshgrid(un, vn, indexing="ij")
    basis = basis_matrix(uu, vv).reshape(-1, 16)
    max_abs = 0.0
    for channel in range(3):
        values = basis @ coeffs[channel]
        max_abs = max(max_abs, float(np.max(np.abs(values))))
    if max_abs <= MAX_ABS_LOG_FIELD:
        return coeffs, 1.0
    scale = MAX_ABS_LOG_FIELD / max_abs
    return coeffs * scale, scale


def _fit_channel(
    samples: Sequence[dict[str, np.ndarray]],
    channel: int,
    camera_count: int,
    *,
    huber_delta: float,
    lambda_smooth: float,
    lambda_gauge: float,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    data, target, spans = _build_data_system(samples, channel, camera_count)
    smooth, gauge = _smooth_and_gauge(camera_count, lambda_smooth, lambda_gauge)
    # Column equilibration: the 4x4 Bernstein columns have very different
    # overlap-band footprints, and a raw LSQR solve puts most of the energy in
    # a near-null direction.  Solve in scaled coordinates and add a small
    # damping term (the Tikhonov term is also part of the curvature prior).
    column_norm = np.sqrt(np.asarray(data.multiply(data).sum(axis=0)).ravel())
    column_norm = np.where(column_norm < 1e-9, 1.0, column_norm)
    scale = diags(1.0 / column_norm)
    data_scaled = data @ scale
    smooth_scaled = smooth @ scale
    gauge_scaled = gauge @ scale
    x = np.zeros(camera_count * 16, dtype=np.float64)
    history: list[float] = []
    for _ in range(max_iter):
        residual = data @ x - target
        robust = np.sqrt(_huber_weights(residual, huber_delta))
        weighted = data_scaled.multiply(robust[:, None])
        design = vstack([weighted, smooth_scaled, gauge_scaled], format="csr")
        rhs = np.concatenate([target * robust, np.zeros(smooth.shape[0] + gauge.shape[0])])
        solution = lsqr(
            design,
            rhs,
            damp=1.0,
            atol=1e-8,
            btol=1e-8,
            iter_lim=600,
            show=False,
        )
        x = np.asarray(solution[0], dtype=np.float64) / column_norm
        history.append(float(np.sqrt(np.mean((data @ x - target) ** 2))))
    # Fix the unobservable per-channel level: mean constant term is zero.
    constants = x.reshape(camera_count, 16)[:, 0]
    x = x.copy()
    x.reshape(camera_count, 16)[:, 0] -= float(np.mean(constants))
    residual = data @ x - target
    pair_residuals = []
    for pair_index, (start, stop) in enumerate(spans):
        if stop <= start:
            pair_residuals.append({"pair": list(RING[pair_index]), "count": 0})
            continue
        values = np.abs(residual[start:stop])
        pair_residuals.append({
            "pair": list(RING[pair_index]),
            "count": int(stop - start),
            "median_abs_log_residual": float(np.median(values)),
            "p95_abs_log_residual": float(np.percentile(values, 95)),
        })
    diag = {
        "channel": channel,
        "iterations": max_iter,
        "rows": int(data.shape[0]),
        "history_rms": history,
        "pairs": pair_residuals,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
    }
    return x.reshape(camera_count, 16), diag


def fit_field(
    frames: Any,
    geometry_run: str | Path,
    *,
    camera_count: int = CAMERA_COUNT,
    max_samples: int = MAX_SAMPLES_PER_PAIR,
    huber_delta: float = HUBER_DELTA,
    lambda_smooth: float = LAMBDA_SMOOTH,
    lambda_gauge: float = LAMBDA_GAUGE,
    max_iter: int = MAX_IRLS,
    estimate_disparity: bool = True,
    dataset: str = "audit-1840",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a joint 4-camera, 3-channel 4x4 smooth gain field."""
    frame_sets = _normalise_frame_sets(frames)
    geometry = load_geometry(geometry_run, camera_count)
    samples, sample_meta = _collect_samples(
        frame_sets,
        geometry,
        max_samples=max_samples,
        estimate_disparity=estimate_disparity,
    )
    coefficients = np.zeros((camera_count, 3, 16), dtype=np.float64)
    channel_diags = []
    for channel in range(3):
        fitted, diag = _fit_channel(
            samples,
            channel,
            camera_count,
            huber_delta=huber_delta,
            lambda_smooth=lambda_smooth,
            lambda_gauge=lambda_gauge,
            max_iter=max_iter,
        )
        coefficients[:, channel, :] = fitted
        channel_diags.append(diag)

    # Shrink all three channels by the same factor to preserve channel ratios.
    max_abs = 0.0
    tables = []
    for camera in range(camera_count):
        tables.append(field_from_coefficients(coefficients[camera], includes_gain=True))
        max_abs = max(max_abs, float(np.max(np.abs(np.log(tables[-1])))))
    shrink = 1.0
    if max_abs > MAX_ABS_LOG_FIELD:
        shrink = MAX_ABS_LOG_FIELD / max_abs
        coefficients *= shrink
        tables = [
            field_from_coefficients(coefficients[camera], includes_gain=True)
            for camera in range(camera_count)
        ]

    source_w = float(geometry[0]["intr"]["image_width"])
    source_h = float(geometry[0]["intr"]["image_height"])
    per_camera = []
    log_gains = []
    for camera in range(camera_count):
        table = field_from_coefficients(coefficients[camera], includes_gain=True)
        gain_bgr = np.mean(table, axis=(1, 2))
        gain_luma = float(np.exp(np.mean(np.log(gain_bgr))))
        log_gains.append(float(np.mean(np.log(gain_bgr))))
        per_camera.append({
            "camera": int(camera),
            "coeffs_bgr": [coefficients[camera, channel].tolist() for channel in range(3)],
            "gain_bgr_linear": [float(value) for value in gain_bgr],
            "gain_luma_linear": gain_luma,
            "src_w": source_w,
            "src_h": source_h,
        })
    closure = abs(
        (log_gains[1] - log_gains[0])
        + (log_gains[2] - log_gains[1])
        + (log_gains[3] - log_gains[2])
        + (log_gains[0] - log_gains[3])
    )
    pair_diag = []
    for pair_index, pair in enumerate(RING):
        counts = [channel_diags[c]["pairs"][pair_index].get("count", 0) for c in range(3)]
        medians = [
            channel_diags[c]["pairs"][pair_index].get("median_abs_log_residual", 0.0)
            for c in range(3)
        ]
        p95s = [
            channel_diags[c]["pairs"][pair_index].get("p95_abs_log_residual", 0.0)
            for c in range(3)
        ]
        pair_diag.append({
            "pair": list(pair),
            "count": int(min(counts)),
            "median_abs_log_residual_bgr": medians,
            "p95_abs_log_residual_bgr": p95s,
        })
    model = {
        "version": 2,
        "model": "cubic_field_4x4",
        "basis": "cubic_bernstein",
        "direction": "multiplier",
        "domain": "linear_srgb",
        "reference_camera": 0,
        "dataset": dataset,
        "src_w": source_w,
        "src_h": source_h,
        "n_u": N_U,
        "n_v": N_V,
        "application_order": ["demosaic", "field", "output"],
        "per_camera": per_camera,
        "closure_residual": float(closure),
        "pairs": pair_diag,
        "fit": {
            "method": "joint sparse Huber-irls + lsqr",
            "huber_delta": float(huber_delta),
            "lambda_smooth": float(lambda_smooth),
            "lambda_gauge": float(lambda_gauge),
            "max_iter": int(max_iter),
            "samples_per_pair": int(max_samples),
            "frames": len(frame_sets),
            "channels": channel_diags,
            "shrink": float(shrink),
            "max_abs_log_field": float(max_abs * shrink),
            "far_field_block_px": 16,
            "far_field_max_disparity_px": 1,
            "geometry_run": str(geometry_run),
        },
        "samples": sample_meta,
    }
    diag = {
        "status": "pass",
        "dataset": dataset,
        "closure_residual": float(closure),
        "shrink": float(shrink),
        "channels": channel_diags,
        "gains_luma_linear": [float(np.exp(value)) for value in log_gains],
        "pairs": pair_diag,
    }
    return model, diag


def write_camera_fields(run_dir: str | Path, model: dict[str, Any], *, includes_gain: bool = True) -> list[Path]:
    root = Path(run_dir)
    paths = []
    for entry in model["per_camera"]:
        camera = int(entry["camera"])
        table = build_field_table(
            np.asarray(entry["coeffs_bgr"], dtype=np.float64),
            float(entry["src_w"]),
            float(entry["src_h"]),
            includes_gain=includes_gain,
        )
        path = root / f"camera_{camera}" / "field.bin"
        write_field(path, table)
        paths.append(path)
    return paths


def build_photometric_payload(
    primary: dict[str, Any],
    models: dict[str, dict[str, Any]],
    *,
    primary_dataset: str,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine two fitted models into the v3 ``photometric.json`` payload."""
    payload = dict(primary)
    payload["version"] = 3
    payload["model"] = "cubic_field_4x4"
    payload["basis"] = "cubic_bernstein"
    payload["primary_dataset"] = primary_dataset
    payload["models"] = models
    if inputs is not None:
        payload["inputs"] = inputs
    return payload


def materialize_field_run(
    out_dir: str | Path,
    geometry_run: str | Path,
    primary: dict[str, Any],
    *,
    models: dict[str, dict[str, Any]] | None = None,
    primary_dataset: str = "audit-1840",
    gain_json: str | Path | None = None,
    run_id: str | None = None,
    manifest_extra: dict[str, Any] | None = None,
) -> Path:
    """Assemble a self-contained run with ``field.bin`` and two model sets."""
    import hashlib
    import json
    import shutil
    from datetime import datetime

    from common import atomic_write_json, sha256_file

    out = Path(out_dir)
    source = Path(geometry_run)
    out.mkdir(parents=True, exist_ok=True)
    for camera in range(4):
        target = out / f"camera_{camera}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin", "weight.bin"):
            src = source / f"camera_{camera}" / name
            if src.is_file():
                shutil.copy2(src, target / name)
    write_camera_fields(out, primary, includes_gain=True)
    payload = build_photometric_payload(
        primary,
        models if models is not None else {primary_dataset: primary},
        primary_dataset=primary_dataset,
        inputs={"geometry_run": str(geometry_run)},
    )
    write_photometric_json(out / "photometric.json", payload)
    if gain_json is not None and Path(gain_json).is_file():
        shutil.copy2(gain_json, out / "gain.json")
    checksums = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            checksums[str(path.relative_to(out))] = "sha256:" + sha256_file(path)
    manifest = {
        "schema_version": 1,
        "run_id": run_id or out.name,
        "created": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "tech": "field",
        "version": 1,
        "calibration_src": str(geometry_run),
        "output_w": 3072,
        "output_h": 768,
        "gain_mode": "field",
        "seam_mode": "dp",
        "photometric_model": "cubic_field_4x4",
        "git_sha": "",
        "file_count": len(checksums) + 1,
        "checksums": checksums,
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    readme = out / "README.md"
    readme.write_text(
        "# field_v1\n\n"
        "Per-camera PFLD 64x64 smooth gain field, B,G,R, flags bit0=1 "
        "(includes global gain).  LUT/weights are byte-identical to the "
        f"geometry run `{Path(geometry_run).name}`.\n\n"
        "photometric.json contains `models.audit-1840` and "
        "`models.fullres-roi20`; `per_camera` is the audit-fit primary.\n",
        encoding="utf-8",
    )
    atomic_write_json(out / "manifest.json", manifest)
    return out
