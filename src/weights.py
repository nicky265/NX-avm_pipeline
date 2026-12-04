"""Seam-blend weight construction.

Two families are provided:

``softmax_weights``
    The v1 production scheme: ``w_k = exp(-theta_k / ramp)`` followed by the
    exact seven-step order required by the spec.  Step 3 (normalise) **must**
    happen before step 4 (truncate at 1e-3); reversing them creates black
    holes at the edge of the footprint.

``gauss_weights``
    The legacy baseline: ``exp(-0.5 (theta/sigma)^2)`` with a per-camera max
    normalisation, truncated at 1e-6.  This mirrors the C++ weight builder and
    leaves weights per camera (the runtime performs the cross-camera
    partition of unity at load time).

Both functions are chunked over rows so a 3072x768 panorama never needs four
full ``float64`` stacks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from common import (
    CAMERA_COUNT,
    DEFAULT_RAMP_DEG,
    DEFAULT_SIGMA_DEG,
    DEFAULT_TRUNC,
    get_logger,
)
from geom import load_calib, theta_field

LOGGER = get_logger(__name__)

CHUNK_ROWS = 128


def _as_fields(theta_fields: Sequence[Any]) -> list[np.ndarray]:
    fields = [np.asarray(field, dtype=np.float32) for field in theta_fields]
    if not fields:
        raise ValueError("theta_fields is empty")
    shape = fields[0].shape
    if len(shape) != 2:
        raise ValueError("theta_fields must be 2-D HxW arrays")
    for field in fields:
        if field.shape != shape:
            raise ValueError("all theta fields must share one shape")
    return fields


def _pack_stats(
    sum_min: float,
    sum_max: float,
    max_error: float,
    holes: int,
    rescue: int,
    band025: int,
    band005: int,
    count: int,
) -> dict[str, float | int]:
    return {
        "pixels": int(count),
        "sum_min": float(sum_min),
        "sum_max": float(sum_max),
        "max_sum_error": float(max_error),
        "holes": int(holes),
        "rescue": int(rescue),
        "band25_pixels": int(band025),
        "band05_pixels": int(band005),
        "band25_ratio": float(band025 / count) if count else 0.0,
        "band05_ratio": float(band005 / count) if count else 0.0,
    }


def softmax_weights(
    theta_fields: Sequence[Any],
    ramp_deg: float = DEFAULT_RAMP_DEG,
    trunc: float = DEFAULT_TRUNC,
    chunk_rows: int = CHUNK_ROWS,
    *,
    valid: Sequence[Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, float | int]]:
    """Build the v1 softmax blend weights.

    Parameters
    ----------
    theta_fields:
        Four (or more) ``H x W`` fields of the angle to each camera's optical
        axis in degrees.  ``NaN``/``Inf`` means invalid.
    ramp_deg:
        Exponential ramp in degrees.  Must be positive.
    trunc:
        Weights below this value are zeroed *after* the first normalisation.
    chunk_rows:
        Row block size for the intermediate ``(K, rows, W)`` stack.
    valid:
        Optional per-camera boolean footprints (``mapx >= 0 & mapy >= 0``).
        Invalid samples get zero raw weight *before* the first normalisation,
        so truncation/rescue/renormalisation cannot leak weight outside the
        source footprint.

    Returns
    -------
    weights, stats:
        ``weights`` is a list of ``float32`` ``H x W`` arrays with
        ``sum_k w_k == 1`` wherever at least one camera is valid, and all zeros
        where none is.  ``stats`` records holes, rescue pixels and band ratios.
    """
    if ramp_deg <= 0.0:
        raise ValueError("ramp_deg must be positive")
    if not 0.0 <= trunc < 1.0:
        raise ValueError("trunc must be in [0, 1)")
    fields = _as_fields(theta_fields)
    height, width = fields[0].shape
    footprints = None
    if valid is not None:
        footprints = [np.asarray(item, dtype=bool) for item in valid]
        if len(footprints) != len(fields):
            raise ValueError("valid must have one mask per theta field")
        for mask in footprints:
            if mask.shape != (height, width):
                raise ValueError("valid mask shape does not match theta field")
    weights = [np.zeros((height, width), dtype=np.float32) for _ in fields]
    sum_min = np.inf
    sum_max = -np.inf
    max_error = 0.0
    holes = 0
    rescue = 0
    band025 = 0
    band005 = 0
    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        angles = np.stack(
            [field[row_start:row_stop] for field in fields], axis=0
        ).astype(np.float64, copy=False)
        finite = np.isfinite(angles)
        safe_angles = np.where(finite, angles, np.inf)
        if footprints is not None:
            # Step 2.5: enforce the source footprint before any normalisation.
            # This is deliberately before the first divide: a camera that
            # cannot see a pixel must be exactly zero, not a truncated 1e-3.
            invalid = np.stack(
                [~mask[row_start:row_stop] for mask in footprints], axis=0
            )
            safe_angles = np.where(invalid, np.inf, safe_angles)
            finite &= ~invalid
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            raw = np.exp(-safe_angles / float(ramp_deg))
        raw[~finite] = 0.0

        total = raw.sum(axis=0)
        positive = total > 1e-12
        normalized = np.zeros_like(raw)
        np.divide(raw, total, out=normalized, where=positive[None, :, :])
        normalized[normalized < trunc] = 0.0

        total = normalized.sum(axis=0)
        zero = total <= 1e-12
        # Rescue a pixel that has at least one valid camera but lost every
        # weight to truncation: give the smallest-angle camera weight one.
        needs_rescue = zero & np.isfinite(safe_angles).any(axis=0)
        if np.any(needs_rescue):
            rescue += int(np.count_nonzero(needs_rescue))
            chosen = np.argmin(safe_angles, axis=0)
            for camera in range(len(fields)):
                selected = needs_rescue & (chosen == camera)
                normalized[camera][selected] = 1.0
        total = normalized.sum(axis=0)
        positive = total > 1e-12
        np.divide(normalized, total, out=normalized, where=positive[None, :, :])

        local_holes = int(np.count_nonzero(~positive))
        holes += local_holes
        if positive.any():
            # Measure the sum *after* the final renormalisation, not the
            # pre-divide total (otherwise truncation shows up as ~2e-3 error).
            final_sum = normalized.sum(axis=0)[positive]
            sum_min = min(sum_min, float(final_sum.min()))
            sum_max = max(sum_max, float(final_sum.max()))
            max_error = max(max_error, float(np.abs(final_sum - 1.0).max()))
        counts025 = np.count_nonzero(normalized >= 0.25, axis=0)
        counts005 = np.count_nonzero(normalized >= 0.05, axis=0)
        band025 += int(np.count_nonzero(counts025 >= 2))
        band005 += int(np.count_nonzero(counts005 >= 2))

        for camera in range(len(fields)):
            weights[camera][row_start:row_stop] = normalized[camera].astype(
                np.float32, copy=False
            )
        del angles, raw, normalized, total, positive, counts025, counts005

    if not np.isfinite(sum_min):
        sum_min = 0.0
    if not np.isfinite(sum_max):
        sum_max = 0.0
    stats = _pack_stats(
        sum_min,
        sum_max,
        max_error,
        holes,
        rescue,
        band025,
        band005,
        height * width,
    )
    stats.update({"ramp_deg": float(ramp_deg), "trunc": float(trunc), "scheme": "softmax"})
    return weights, stats


def gauss_weights(
    theta_fields: Sequence[Any],
    sigma_deg: float = DEFAULT_SIGMA_DEG,
    chunk_rows: int = CHUNK_ROWS,
    *,
    valid: Sequence[Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, float | int]]:
    """Legacy Gaussian weights, per-camera max-normalised (C++ baseline).

    ``w_k = exp(-0.5 (theta_k/sigma)^2)``; every camera's largest weight is
    normalised to 1, values below 1e-6 are dropped.  The caller is responsible
    for the cross-camera partition of unity if it writes a self-contained run.
    """
    if sigma_deg <= 0.0:
        raise ValueError("sigma_deg must be positive")
    fields = _as_fields(theta_fields)
    height, width = fields[0].shape
    footprints = None
    if valid is not None:
        footprints = [np.asarray(item, dtype=bool) for item in valid]
        if len(footprints) != len(fields):
            raise ValueError("valid must have one mask per theta field")
        for mask in footprints:
            if mask.shape != (height, width):
                raise ValueError("valid mask shape does not match theta field")
    maxima = []
    for index, field in enumerate(fields):
        usable = np.isfinite(field)
        if footprints is not None:
            usable &= footprints[index]
        finite = field[usable]
        maxima.append(float(finite.max()) if finite.size else 0.0)
    weights = [np.zeros((height, width), dtype=np.float32) for _ in fields]
    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        angles = np.stack(
            [field[row_start:row_stop] for field in fields], axis=0
        ).astype(np.float64, copy=False)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            block = np.exp(-0.5 * np.square(angles / float(sigma_deg)))
        block[~np.isfinite(block)] = 0.0
        if footprints is not None:
            for camera in range(len(fields)):
                block[camera][~footprints[camera][row_start:row_stop]] = 0.0
        for camera in range(len(fields)):
            if maxima[camera] > 0.0:
                block[camera] /= maxima[camera]
            block[camera][block[camera] < 1e-6] = 0.0
            weights[camera][row_start:row_stop] = block[camera].astype(
                np.float32, copy=False
            )
        del angles, block
    total = np.zeros((height, width), dtype=np.float64)
    for weight in weights:
        total += weight
    stats = _pack_stats(
        float(total[total > 0].min()) if np.any(total > 0) else 0.0,
        float(total.max()) if total.size else 0.0,
        0.0,
        int(np.count_nonzero(total <= 1e-12)),
        0,
        0,
        0,
        height * width,
    )
    stats.update({"sigma_deg": float(sigma_deg), "scheme": "gauss"})
    return weights, stats


def assert_weights_within_footprint(
    weights: Sequence[Any],
    valid: Sequence[Any],
    tol: float = 1e-6,
) -> int:
    """Raise if any weight above *tol* lies outside its camera footprint.

    Returns the number of offending pixels (zero on success).  This is the
    hard gate used before ``weight.bin`` is written: the runtime rejects a
    calibration where ``weight > 1e-6`` at a pixel with ``mapx/mapy < 0``.
    """
    fields = _as_fields(weights)
    masks = [np.asarray(mask, dtype=bool) for mask in valid]
    if len(fields) != len(masks):
        raise ValueError("weights and valid must have one entry per camera")
    total = 0
    details: list[int] = []
    for index, (field, mask) in enumerate(zip(fields, masks)):
        if mask.shape != field.shape:
            raise ValueError(f"camera {index}: valid mask shape mismatch")
        bad = int(np.count_nonzero((field > float(tol)) & ~mask))
        details.append(bad)
        total += bad
    if total:
        raise ValueError(
            "weight leaks outside source footprint: "
            + ", ".join(f"camera{i}={n}" for i, n in enumerate(details) if n)
        )
    return 0


def normalize_weights(
    weights: Sequence[Any],
    chunk_rows: int = CHUNK_ROWS,
) -> list[np.ndarray]:
    """Divide by the per-pixel sum across cameras (partition of unity).

    Pixels where every camera is zero stay zero.  Input arrays are not
    modified; the returned list contains new ``float32`` arrays.
    """
    fields = _as_fields(weights)
    height, width = fields[0].shape
    result = [np.zeros((height, width), dtype=np.float32) for _ in fields]
    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        total = np.zeros((row_stop - row_start, width), dtype=np.float64)
        for field in fields:
            total += field[row_start:row_stop]
        positive = total > 1e-12
        for camera, field in enumerate(fields):
            block = field[row_start:row_stop].astype(np.float64, copy=False)
            np.divide(block, total, out=block, where=positive)
            result[camera][row_start:row_stop] = block.astype(np.float32, copy=False)
    return result


def weight_stats(weights: Sequence[Any]) -> dict[str, float | int]:
    """Summarise a finished weight set (sum error, holes, bands, maxima)."""
    fields = _as_fields(weights)
    height, width = fields[0].shape
    total = np.zeros((height, width), dtype=np.float64)
    for field in fields:
        total += field
    holes = int(np.count_nonzero(total <= 1e-12))
    positive = total > 1e-12
    sum_error = (
        float(np.abs(total[positive] - 1.0).max()) if np.any(positive) else 0.0
    )
    # Band statistics on the largest two weights per pixel.
    stack = np.stack(fields, axis=0)
    counts025 = np.count_nonzero(stack >= 0.25, axis=0)
    counts005 = np.count_nonzero(stack >= 0.05, axis=0)
    return {
        "pixels": int(height * width),
        "holes": holes,
        "max_sum_error": sum_error,
        "sum_min": float(total.min()) if total.size else 0.0,
        "sum_max": float(total.max()) if total.size else 0.0,
        "band25_ratio": float(np.count_nonzero(counts025 >= 2) / (height * width)),
        "band05_ratio": float(np.count_nonzero(counts005 >= 2) / (height * width)),
        "max_per_camera": [float(field.max()) for field in fields],
    }


def theta_fields_from_calib(
    calib_dir: str | Path,
    width: int,
    height: int,
    fov_h_deg: float = 360.0,
    chunk_rows: int = CHUNK_ROWS,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Load a calibration directory and compute the four angle fields."""
    records = load_calib(calib_dir)
    fields = [
        theta_field(
            record["intr"],
            record["extr"],
            width,
            height,
            fov_h_deg=fov_h_deg,
            chunk_rows=chunk_rows,
        )
        for record in records
    ]
    return fields, records
