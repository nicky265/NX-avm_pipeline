"""Seam placement with a Viterbi/DP shortest path and weight synthesis.

The DP follows spec §2.c: integer column nodes inside the overlap band, a
first-order smoothness penalty ``lambda`` for a one-pixel move, and a soft
prior towards the equal-weight locus ``x_eq``.  A row without a usable band
gets a NaN path value; the soft weights are retained there.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from common import (
    CAMERA_COUNT,
    DEFAULT_CORRIDOR_PX,
    DEFAULT_KAPPA,
    DEFAULT_LAMBDA,
    DEFAULT_FEATHER_N,
    PAIR_TO_SEAM,
    SEAM_PAIRS,
    get_logger,
)
from energy import DEFAULT_WEIGHTS

LOGGER = get_logger(__name__)

_BIG = 1e6


def _as_seam_list(value: Any, count: int = CAMERA_COUNT) -> list[Any]:
    if isinstance(value, np.ndarray) and value.ndim == 2:
        return [value]
    values = list(value)
    if len(values) == 1 and count != 1:
        return values * count
    return values


def _median_filter_1d(path: np.ndarray, width: int = 9) -> np.ndarray:
    if width <= 1:
        return path
    pad = width // 2
    padded = np.pad(path, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=-1)


def _moving_average_1d(path: np.ndarray, width: int = 9) -> np.ndarray:
    if width <= 1:
        return path
    pad = width // 2
    kernel = np.ones(width, dtype=np.float64) / float(width)
    padded = np.pad(path, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _solve_single(
    energy: np.ndarray,
    band: np.ndarray,
    x_eq: np.ndarray,
    feather_n: int,
    lam: float,
    kappa: float,
    corridor: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = energy.shape
    if band.shape != energy.shape:
        raise ValueError("band and energy must share shape")
    path = np.full(height, np.nan, dtype=np.float64)
    back_pointer = np.full((height, width), 127, dtype=np.int8)
    parent_row = np.full(height, -1, dtype=np.int32)
    row_lo = np.full(height, -1, dtype=np.int32)
    row_hi = np.full(height, -1, dtype=np.int32)
    valid_rows = np.zeros(height, dtype=bool)
    previous_cost: np.ndarray | None = None
    previous_lo = 0
    previous_hi = -1
    previous_row = -1
    half = feather_n / 2.0

    for row in range(height):
        band_indices = np.flatnonzero(band[row])
        if band_indices.size == 0:
            continue
        band_lo = int(band_indices[0])
        band_hi = int(band_indices[-1])
        center = x_eq[row]
        low = int(np.ceil(band_lo + half))
        high = int(np.floor(band_hi - half))
        if np.isfinite(center):
            low = max(low, int(np.ceil(center - corridor)))
            high = min(high, int(np.floor(center + corridor)))
        low = max(low, 0)
        high = min(high, width - 1)
        if low > high:
            low = max(band_lo + 1, 0)
            high = min(band_hi - 1, width - 1)
            if np.isfinite(center):
                low = max(low, int(np.ceil(center - corridor)))
                high = min(high, int(np.floor(center + corridor)))
        if low > high:
            continue

        columns = np.arange(low, high + 1, dtype=np.int32)
        costs = energy[row, low : high + 1].astype(np.float64, copy=True)
        costs = np.where(band[row, low : high + 1], costs, _BIG)
        if not np.isfinite(costs).all():
            costs = np.where(np.isfinite(costs), costs, _BIG)
        if previous_cost is None:
            prior = kappa * np.abs(columns - center) / float(max(corridor, 1)) if np.isfinite(center) else 0.0
            costs = costs + prior
            back_pointer[row, low : high + 1] = 0
        else:
            best = np.full(columns.size, np.inf, dtype=np.float64)
            choice = np.zeros(columns.size, dtype=np.int8)
            for shift, penalty in ((-1, lam), (0, 0.0), (1, lam)):
                parent_columns = columns + shift
                inside = (parent_columns >= previous_lo) & (parent_columns <= previous_hi)
                if not inside.any():
                    continue
                indices = np.clip(parent_columns - previous_lo, 0, previous_cost.size - 1)
                candidate = previous_cost[indices] + penalty
                candidate = np.where(inside, candidate, np.inf)
                better = candidate < best
                best[better] = candidate[better]
                choice[better] = shift
            costs = costs + best
            back_pointer[row, low : high + 1] = choice
        previous_cost = costs
        previous_lo, previous_hi = low, high
        previous_row = row
        row_lo[row], row_hi[row] = low, high
        parent_row[row] = previous_row if row > 0 else -1
        valid_rows[row] = True
        # parent_row must point at the row that actually supplied previous_cost.
        if row > 0:
            parent_row[row] = _last_valid_row(valid_rows, row - 1)

    if previous_cost is None:
        return path, {
            "band_rows": 0,
            "missing_rows": int(height),
            "path": path,
        }
    column = previous_lo + int(np.argmin(previous_cost))
    row = previous_row
    guard = 0
    while row >= 0 and guard < height + 1:
        guard += 1
        path[row] = float(column)
        if row == 0:
            break
        parent = int(parent_row[row])
        if parent < 0:
            break
        offset = column - int(row_lo[row])
        shift = int(back_pointer[row, int(row_lo[row]) + offset])
        column = column + shift
        row = parent

    valid_path = valid_rows.copy()
    if np.any(valid_path):
        indices = np.arange(height)
        interpolated = np.interp(indices, indices[valid_path], path[valid_path])
        filtered = _median_filter_1d(interpolated, 9)
        filtered = _moving_average_1d(filtered, 9)
        finite_center = np.isfinite(x_eq)
        filtered[finite_center] = np.clip(
            filtered[finite_center],
            x_eq[finite_center] - corridor,
            x_eq[finite_center] + corridor,
        )
        filtered = np.clip(filtered, 0.0, width - 1.0)
        path = np.where(valid_path, filtered, np.nan)
    return path, {
        "band_rows": int(np.count_nonzero(valid_rows)),
        "missing_rows": int(np.count_nonzero(~valid_rows)),
        "path": path,
    }


def _last_valid_row(valid_rows: np.ndarray, start: int) -> int:
    for index in range(start, -1, -1):
        if valid_rows[index]:
            return index
    return -1


def solve_seam(
    energy_terms: Any,
    band: Any,
    x_eq: Any,
    N: int = DEFAULT_FEATHER_N,
    lam: float = DEFAULT_LAMBDA,
    kappa: float = DEFAULT_KAPPA,
    corridor: int = DEFAULT_CORRIDOR_PX,
    return_diag: bool = False,
) -> Any:
    """Solve one or four seam paths.

    Parameters
    ----------
    energy_terms:
        ``H x W`` cost for one seam, or a sequence of four costs in
        ``SEAM_PAIRS`` order.
    band:
        Boolean ``H x W`` overlap mask (or a sequence of four).
    x_eq:
        Equal-weight column prior, shape ``(H,)`` (or a sequence of four).
    N, lam, kappa, corridor:
        Feather width, smoothness weight, prior weight and hard corridor.

    Returns
    -------
    np.ndarray or (np.ndarray, list[dict])
        ``float32`` paths of shape ``(H, 4)`` when given four seams (or
        ``(H,)`` for a single seam).  NaN marks a row without a usable band.
    """
    if N < 2:
        raise ValueError("N must be at least 2")
    if isinstance(energy_terms, np.ndarray) and energy_terms.ndim == 2:
        energies = [energy_terms]
    else:
        energies = list(energy_terms)
    if isinstance(band, np.ndarray) and band.ndim == 2:
        bands = [band]
    else:
        bands = list(band)
    center_array = np.asarray(x_eq)
    if center_array.ndim == 1:
        centers = [center_array]
    elif center_array.ndim == 2:
        if center_array.shape[0] == 4 and center_array.shape[1] != 4:
            centers = [center_array[index] for index in range(center_array.shape[0])]
        else:
            centers = [
                center_array[:, index] for index in range(center_array.shape[1])
            ]
    else:
        raise ValueError("x_eq must be 1-D or 2-D")
    if len(energies) not in (1, 4):
        raise ValueError("energy_terms must contain one or four seams")
    count = len(energies)
    if len(bands) != count:
        raise ValueError("band and energy must have matching lengths")
    if len(centers) == 1 and count > 1:
        centers = centers * count
    if len(centers) != count:
        raise ValueError("x_eq and energy must have matching lengths")
    paths = []
    diagnostics: list[dict[str, Any]] = []
    for index in range(count):
        path, diag = _solve_single(
            np.asarray(energies[index], dtype=np.float32),
            np.asarray(bands[index], dtype=bool),
            np.asarray(centers[index], dtype=np.float32),
            int(N),
            float(lam),
            float(kappa),
            int(corridor),
        )
        paths.append(path)
        center = np.asarray(centers[index], dtype=np.float32)
        finite = np.isfinite(path)
        deviation = (
            np.abs(path[finite] - center[finite]) if finite.any() else np.array([0.0])
        )
        diag.update(
            {
                "seam": index,
                "swing_px": float(np.nanmax(path) - np.nanmin(path))
                if finite.any()
                else 0.0,
                "max_deviation_px": float(np.nanmax(deviation)),
                "mean_deviation_px": float(np.nanmean(deviation)),
            }
        )
        diagnostics.append(diag)
    result = np.stack(paths, axis=1).astype(np.float32)
    if count == 1:
        result = result[:, 0]
    if return_diag:
        return result, diagnostics
    return result


def _seam_index_for_pair(camera_a: int, camera_b: int) -> int | None:
    direct = PAIR_TO_SEAM.get((camera_a, camera_b))
    if direct is not None:
        return direct
    return PAIR_TO_SEAM.get((camera_b, camera_a))


def weights_from_seam(
    base_weights: Sequence[np.ndarray],
    paths: np.ndarray,
    N: int = DEFAULT_FEATHER_N,
    valid: Sequence[np.ndarray] | None = None,
    theta_fields: Sequence[np.ndarray] | None = None,
    return_diag: bool = False,
) -> Any:
    """Synthesise per-camera blend weights from seam paths.

    Per pixel, ``V`` is the set of geometrically valid cameras:

    * ``|V|=1`` -> that camera gets weight 1;
    * ``|V|=2`` -> the pair blend ``t=(x-(x_s-N/2))/N`` inside the seam band,
      the normalised soft weights outside it;
    * ``|V|>=3`` -> one-hot for the smallest-angle camera away from a seam,
      pair blend inside a seam band (the spec's expected count is zero, but
      this keeps the function total).

    The implementation is per-pixel (not per-row), so a camera that is valid
    on only part of a row is handled correctly.
    """
    base = [np.asarray(weight, dtype=np.float32) for weight in base_weights]
    if len(base) != CAMERA_COUNT:
        raise ValueError("base_weights must contain four cameras")
    height, width = base[0].shape
    path_array = np.asarray(paths, dtype=np.float32)
    if path_array.ndim == 1:
        path_array = path_array[:, None]
    if path_array.shape[0] != height:
        raise ValueError("path height mismatch")
    if valid is None:
        valid_masks = [weight > 0.0 for weight in base]
    else:
        valid_masks = [np.asarray(mask, dtype=bool) for mask in valid]
    valid_stack = np.stack(valid_masks, axis=0)
    valid_count = valid_stack.sum(axis=0)

    # Start from the normalised soft weights; every special case below
    # overrides the relevant pixels.
    base_stack = np.stack(base, axis=0)
    base_total = base_stack.sum(axis=0)
    result_stack = np.zeros_like(base_stack)
    np.divide(
        base_stack,
        base_total,
        out=result_stack,
        where=base_total > 1e-12,
    )

    # |V| == 1: one-hot.
    for camera in range(CAMERA_COUNT):
        selected = (valid_count == 1) & valid_masks[camera]
        for other in range(CAMERA_COUNT):
            result_stack[other][selected] = 1.0 if other == camera else 0.0

    # |V| >= 3: smallest-angle camera away from a seam.
    if theta_fields is not None:
        theta_stack = np.stack(
            [np.asarray(field, dtype=np.float32) for field in theta_fields], axis=0
        )
        angles = np.where(valid_stack, theta_stack, np.inf)
        chosen = np.argmin(angles, axis=0)
        many = valid_count >= 3
        for camera in range(CAMERA_COUNT):
            selected = many & (chosen == camera)
            for other in range(CAMERA_COUNT):
                result_stack[other][selected] = 1.0 if other == camera else 0.0
    angles = None

    # Pair blend inside the seam band for every pixel with both cameras valid.
    columns = np.arange(width, dtype=np.float32)
    for seam_index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        if seam_index >= path_array.shape[1]:
            break
        pair_valid = valid_masks[camera_a] & valid_masks[camera_b] & (valid_count >= 2)
        for row in np.flatnonzero(pair_valid.any(axis=1)):
            seam_path = float(path_array[row, seam_index])
            if not np.isfinite(seam_path):
                continue
            left = seam_path - N / 2.0
            right = seam_path + N / 2.0
            inside = pair_valid[row] & (columns >= left) & (columns <= right)
            if not inside.any():
                continue
            t = np.clip((columns[inside] - left) / float(N), 0.0, 1.0)
            result_stack[camera_a][row, inside] = 1.0 - t
            result_stack[camera_b][row, inside] = t

    total = result_stack.sum(axis=0)
    positive = total > 1e-12
    np.divide(result_stack, total, out=result_stack, where=positive[None, :, :])
    bad = np.count_nonzero(np.abs(total[positive] - 1.0) > 1e-5)
    diagnostics = {
        "rows": height,
        "pixels_one": int(np.count_nonzero(valid_count == 1)),
        "pixels_two": int(np.count_nonzero(valid_count == 2)),
        "pixels_many": int(np.count_nonzero(valid_count >= 3)),
        "pixels_zero": int(np.count_nonzero(valid_count == 0)),
        "uncovered_pixels": int(np.count_nonzero(~positive)),
        "sum_error_pixels": int(bad),
        "seam_rows": int(np.count_nonzero(np.isfinite(path_array))),
        "missing_path_rows": int(np.count_nonzero(~np.isfinite(path_array))),
    }
    result = [
        np.ascontiguousarray(result_stack[camera], dtype=np.float32)
        for camera in range(CAMERA_COUNT)
    ]
    if return_diag:
        return result, diagnostics
    return result


def band_from_weights(
    weights: Sequence[np.ndarray],
    pair_index: int,
    w_min: float,
) -> np.ndarray:
    """Boolean overlap band for one seam, from the pair's soft weights."""
    camera_a, camera_b = SEAM_PAIRS[pair_index]
    return (np.asarray(weights[camera_a]) >= w_min) & (
        np.asarray(weights[camera_b]) >= w_min
    )
