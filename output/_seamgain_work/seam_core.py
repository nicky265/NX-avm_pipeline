"""Seam (L2) construction: strict-valid DP, per-pixel weight synthesis.

This module is the seam-builder work product; it only *imports* the public
library in ``avm_pipeline/src``.  Geometry (lut.bin / maps) is never modified.

Conventions
-----------
* Internal seam order is ``common.SEAM_PAIRS`` = ((1,0),(0,3),(3,2),(2,1)).
* The evaluator (``metrics.compute_seams``) uses the cyclic panorama order
  starting at cam0: ((0,3),(3,2),(2,1),(1,0)).  ``to_metrics_order`` maps the
  internal arrays to that order for ``seam_paths.npy`` / ``seam.json``.
* ``strict_valid`` = geom projection valid (fold-angle + image bounds) AND the
  LUT map is in range.  Pixels that the C++ LUT accepts behind the 90 deg fold
  are excluded, exactly as the task demands.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from common import SEAM_PAIRS
from lutio import read_lut, read_weight

BIG = 1.0e6          # DP cost for a column outside the strict band
ENERGY_WEIGHTS = (0.4, 0.4, 0.2)
SIGMA_D = 24.0


# ---------------------------------------------------------------------------
# geometry / validity
# ---------------------------------------------------------------------------
def strict_valid_mask(mapx: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    """Hard footprint: LUT coordinate in range AND not behind the fold angle."""
    return np.isfinite(theta_deg) & (mapx >= 0.0)


def load_geom_run(run_dir: str) -> dict[str, Any]:
    """Load the (frozen) geometry of a run: maps, weights, valid masks."""
    maps, weights, luts, valid = [], [], [], []
    for camera in range(4):
        mapx, mapy, header, _dtype = read_lut(f"{run_dir}/camera_{camera}/lut.bin")
        weight = read_weight(f"{run_dir}/camera_{camera}/weight.bin")
        maps.append((mapx, mapy))
        luts.append(header)
        weights.append(weight)
        valid.append(mapx >= 0.0)
    return {"maps": maps, "weights": weights, "luts": luts, "valid": valid}


# ---------------------------------------------------------------------------
# energy
# ---------------------------------------------------------------------------
def sample_gray_layer(crop_bgr: np.ndarray, mapx: np.ndarray, mapy: np.ndarray,
                      valid: np.ndarray) -> np.ndarray:
    """Panorama-space grey layer for one camera (NaN outside the footprint)."""
    gray = cv2.cvtColor(np.asarray(crop_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32)
    height, width = valid.shape
    mx = np.where(valid, mapx, 0.0).astype(np.float32)
    my = np.where(valid, mapy, 0.0).astype(np.float32)
    out = cv2.remap(gray, mx, my, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    out = np.asarray(out, np.float32)
    out[~valid] = np.nan
    return out


def _norm_in_mask(term: np.ndarray, mask: np.ndarray,
                  p5: float = 5.0, p95: float = 95.0) -> np.ndarray:
    """p5/p95 normalisation computed only over ``mask`` (spec: 'in band')."""
    values = np.asarray(term, np.float64)
    sel = mask & np.isfinite(values)
    if not sel.any():
        return np.zeros_like(values, np.float32)
    low = float(np.percentile(values[sel], p5))
    high = float(np.percentile(values[sel], p95))
    if high <= low + 1e-12:
        return np.zeros_like(values, np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _hann(win: int) -> np.ndarray:
    return cv2.createHanningWindow((win, win), cv2.CV_32F)


def block_disparity(gray_a: np.ndarray, gray_b: np.ndarray, valid: np.ndarray,
                    block: int = 16, win: int | None = None,
                    min_resp: float = 0.10) -> tuple[np.ndarray, dict[str, Any]]:
    """16x16 phase-correlation block displacement (M4 algorithm, small blocks).

    Returns ``(field, stats)`` where ``field`` is ``[H, W]`` float32 at block
    resolution pasted back at block centres (then meant to be nearest-resized).
    ``d = hypot(dx, dy)``; blocks without a trustworthy estimate are 0.
    """
    height, width = valid.shape
    win = block if win is None else win
    hann = _hann(win)
    ha = np.nan_to_num(gray_a, nan=0.0)
    hb = np.nan_to_num(gray_b, nan=0.0)
    field = np.zeros((height, width), np.float32)
    nb = 0
    skipped = {"valid": 0, "texture": 0, "resp": 0}
    for row in range(0, height - block + 1, block):
        for col in range(0, width - block + 1, block):
            vblk = valid[row:row + block, col:col + block]
            if vblk.mean() < 0.60:
                skipped["valid"] += 1
                continue
            ya = ha[row:row + block, col:col + block]
            yb = hb[row:row + block, col:col + block]
            if ya.std() < 8.0 or yb.std() < 8.0:
                skipped["texture"] += 1
                continue
            fa = ya - float(ya.mean())
            fb = yb - float(yb.mean())
            try:
                (sx, sy), resp = cv2.phaseCorrelate(fa * hann, fb * hann)
            except cv2.error:
                skipped["resp"] += 1
                continue
            if not np.isfinite(resp) or resp < min_resp:
                skipped["resp"] += 1
                continue
            d = float(math.hypot(sx, sy))
            field[row:row + block, col:col + block] = d
            nb += 1
    stats = {"blocks": nb, "skipped": skipped, "block": block}
    return field, stats


def seam_energy(layer_a: np.ndarray, layer_b: np.ndarray, band: np.ndarray,
                strict_a: np.ndarray, strict_b: np.ndarray,
                disparity_block: int = 16) -> dict[str, np.ndarray]:
    """Ec / Eg / Ed / combined energy for one seam (normalised inside band)."""
    region = band & strict_a & strict_b
    ec = np.abs(layer_a - layer_b)
    # Sobel on each layer (NaN -> 0), then mask.
    ga = np.nan_to_num(layer_a, nan=0.0)
    gb = np.nan_to_num(layer_b, nan=0.0)
    ax = cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)
    ay = cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3)
    bx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    eg = (ax - bx) ** 2 + (ay - by) ** 2
    disparity, dstat = block_disparity(ga, gb, region, block=disparity_block)
    ed = _ed_from_field(disparity, region.shape, SIGMA_D)
    ec_n = _norm_in_mask(np.abs(ec), region)
    eg_n = _norm_in_mask(eg, region)
    ed_n = _norm_in_mask(ed, region)
    combined = (ENERGY_WEIGHTS[0] * ec_n + ENERGY_WEIGHTS[1] * eg_n
                + ENERGY_WEIGHTS[2] * ed_n).astype(np.float32)
    combined[~region] = 1.0
    return {"ec": ec_n, "eg": eg_n, "ed": ed_n, "energy": combined,
            "region": region, "disparity": disparity, "disparity_stats": dstat,
            "P_pixels": int(np.count_nonzero((np.abs(disparity) > 2.0) & region))}


def _ed_from_field(disparity: np.ndarray, shape: tuple[int, int],
                   sigma_d: float) -> np.ndarray:
    """Ed from a block-resolution field, nearest-upsampled to the full grid."""
    height, width = shape
    high = np.abs(disparity) > 2.0
    if not high.any():
        return np.zeros((height, width), np.float32)
    free = (~high).astype(np.uint8)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    resized = cv2.resize(distance, (width, height), interpolation=cv2.INTER_NEAREST)
    exponent = -(resized.astype(np.float64) ** 2) / (2.0 * sigma_d ** 2)
    return (1.0 - np.exp(exponent)).astype(np.float32)


# ---------------------------------------------------------------------------
# DP with hard per-row camera validity
# ---------------------------------------------------------------------------
def _row_runs(mask_row: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask_row)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def _median_1d(path: np.ndarray, width: int) -> np.ndarray:
    pad = width // 2
    padded = np.pad(path, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1)


def _mean_1d(path: np.ndarray, width: int) -> np.ndarray:
    pad = width // 2
    padded = np.pad(path, pad, mode="edge")
    kernel = np.ones(width, np.float64) / width
    return np.convolve(padded, kernel, mode="valid")


def solve_path(energy: np.ndarray, band: np.ndarray, x_eq: np.ndarray,
               strict_a: np.ndarray, strict_b: np.ndarray,
               N: int, lam: float = 0.05, kappa: float = 0.05,
               corridor: int = 96) -> tuple[np.ndarray, dict[str, Any]]:
    """One seam path.  Nodes are restricted to *strictly valid* columns only."""
    height, width = energy.shape
    half = N / 2.0
    band_valid = band & strict_a & strict_b
    path = np.full(height, np.nan, np.float64)
    back = np.full((height, width), 127, np.int8)
    row_lo = np.full(height, -1, np.int32)
    row_hi = np.full(height, -1, np.int32)
    prev_cost: np.ndarray | None = None
    prev_lo = prev_hi = 0
    valid_rows = np.zeros(height, bool)
    diag: dict[str, Any] = {
        "band_rows": 0, "missing_rows": 0, "narrow_rows": 0,
        "fallback_run_rows": 0, "runs": [], "lo_h": [], "hi_h": [],
        "paths": [], "corridor_hits": 0,
    }
    run_bounds = np.full((height, 2), -1, np.int32)
    last_valid = -1

    for row in range(height):
        runs = _row_runs(band_valid[row])
        if not runs:
            diag["missing_rows"] += 1
            continue
        center = float(x_eq[row]) if np.isfinite(x_eq[row]) else math.nan
        if math.isfinite(center):
            chosen = None
            for lo_r, hi_r in runs:
                if lo_r - 0.5 <= center <= hi_r + 0.5:
                    chosen = (lo_r, hi_r)
                    break
            if chosen is None:
                chosen = min(runs, key=lambda r: min(abs(r[0] - center), abs(r[1] - center)))
                diag["fallback_run_rows"] += 1
        else:
            chosen = max(runs, key=lambda r: r[1] - r[0])
        run_lo, run_hi = chosen
        run_bounds[row] = (run_lo, run_hi)
        low = int(math.ceil(run_lo + half))
        high = int(math.floor(run_hi - half))
        if low > high:
            low, high = run_lo + 1, run_hi - 1
            diag["narrow_rows"] += 1
        if math.isfinite(center):
            low = max(low, int(math.ceil(center - corridor)))
            high = min(high, int(math.floor(center + corridor)))
        if low > high:
            diag["narrow_rows"] += 1
            if not math.isfinite(center):
                continue
            low = max(run_lo + 1, int(math.ceil(center - corridor)))
            high = min(run_hi - 1, int(math.floor(center + corridor)))
            if low > high:
                continue
        low = max(low, 0)
        high = min(high, width - 1)
        columns = np.arange(low, high + 1, dtype=np.int32)
        costs = energy[row, low:high + 1].astype(np.float64, copy=True)
        costs = np.where(band_valid[row, low:high + 1], costs, BIG)
        costs = np.where(np.isfinite(costs), costs, BIG)
        if prev_cost is None:
            prior = (kappa * np.abs(columns - center) / float(max(corridor, 1))
                     if math.isfinite(center) else 0.0)
            costs = costs + prior
            back[row, low:high + 1] = 0
        else:
            best = np.full(columns.size, np.inf)
            choice = np.zeros(columns.size, np.int8)
            for shift, penalty in ((-1, lam), (0, 0.0), (1, lam)):
                parent = columns + shift
                inside = (parent >= prev_lo) & (parent <= prev_hi)
                if not inside.any():
                    continue
                idx = np.clip(parent - prev_lo, 0, prev_cost.size - 1)
                cand = prev_cost[idx] + penalty
                cand = np.where(inside, cand, np.inf)
                better = cand < best
                best[better] = cand[better]
                choice[better] = shift
            costs = costs + best
            back[row, low:high + 1] = choice
        prev_cost = costs
        prev_lo, prev_hi = low, high
        row_lo[row], row_hi[row] = low, high
        valid_rows[row] = True
        last_valid = row

    diag["band_rows"] = int(valid_rows.sum())
    if prev_cost is None:
        diag["swing_px"] = 0.0
        diag["mean_abs_dev_px"] = 0.0
        return path, diag

    column = prev_lo + int(np.argmin(prev_cost))
    row = last_valid
    guard = 0
    while row >= 0 and guard < height + 1:
        guard += 1
        path[row] = float(column)
        if row == 0:
            break
        parent = row - 1
        while parent >= 0 and not valid_rows[parent]:
            parent -= 1
        if parent < 0:
            break
        offset = int(column) - int(row_lo[row])
        if 0 <= offset < back.shape[1] - row_lo[row]:
            shift = int(back[row, int(row_lo[row]) + offset])
        else:
            shift = 0
        column += shift
        row = parent

    if np.any(valid_rows):
        indices = np.arange(height)
        interpolated = np.interp(indices, indices[valid_rows], path[valid_rows])
        filtered = _median_1d(interpolated, 9)
        filtered = _mean_1d(filtered, 9)
        finite_center = np.isfinite(x_eq)
        filtered[finite_center] = np.clip(
            filtered[finite_center],
            x_eq[finite_center] - corridor,
            x_eq[finite_center] + corridor,
        )
        filtered = np.clip(filtered, 0.0, width - 1.0)
        # hard guarantee: the shipped path sits on a column valid for BOTH
        # cameras of the pair on this row.
        for r in np.flatnonzero(valid_rows):
            lo_r, hi_r = int(run_bounds[r, 0]), int(run_bounds[r, 1])
            filtered[r] = np.clip(filtered[r], lo_r + 1, hi_r - 1)
        path = np.where(valid_rows, filtered, np.nan)

    finite = np.isfinite(path)
    if finite.any():
        dev = np.abs(path[finite] - x_eq[finite]) if np.isfinite(x_eq[finite]).any() else np.zeros(1)
        dev = dev[np.isfinite(dev)]
        diag["swing_px"] = float(np.max(path[finite]) - np.min(path[finite]))
        diag["mean_abs_dev_px"] = float(np.mean(dev)) if dev.size else 0.0
        diag["corridor_hits"] = int(np.count_nonzero(
            np.abs(path[finite] - x_eq[finite]) > corridor - 0.5))
    else:
        diag["swing_px"] = 0.0
        diag["mean_abs_dev_px"] = 0.0
    diag["endpoints"] = [float(path[0]) if finite[0] else None,
                        float(path[-1]) if finite[-1] else None,
                        float(np.nanmedian(path))]
    diag["x_eq_endpoints"] = [float(x_eq[0]), float(x_eq[-1])]
    return path, diag


# ---------------------------------------------------------------------------
# weights from paths
# ---------------------------------------------------------------------------
def synthesize_weights(base: list[np.ndarray], paths: np.ndarray,
                       strict: np.ndarray, theta: np.ndarray, N: int,
                       x_eq: np.ndarray | None = None) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Per-pixel weights from seam paths (spec §2.c step 1-6).

    ``paths`` is ``[H, 4]`` in ``SEAM_PAIRS`` order; ``strict`` ``[4,H,W]``.
    """
    height, width = base[0].shape
    valid = np.asarray(strict, bool)
    count = valid.sum(axis=0)
    base_stack = np.stack([np.asarray(b, np.float32) for b in base], axis=0)
    total = base_stack.sum(axis=0)
    soft = np.divide(base_stack, np.maximum(total, 1e-12)[None],
                     out=np.zeros_like(base_stack), where=(total > 1e-12)[None])
    result = soft.copy()

    # |V| == 1
    for camera in range(4):
        selected = (count == 1) & valid[camera]
        result[:, selected] = 0.0
        result[camera, selected] = 1.0

    # |V| >= 3 -> smallest field angle wins
    angles = np.where(valid, np.asarray(theta, np.float32), np.inf)
    chosen = np.argmin(angles, axis=0)
    many = count >= 3
    for camera in range(4):
        selected = many & (chosen == camera)
        result[:, selected] = 0.0
        result[camera, selected] = 1.0

    # |V| == 2 -> seam pair feather (t is global in x, spec formula)
    pair_index = np.full((height, width), -1, np.int16)
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        selected = valid[camera_a] & valid[camera_b] & (count == 2)
        pair_index[selected] = index
    pair_pixels = {int(i): int(np.count_nonzero(pair_index == i)) for i in range(4)}
    xgrid = np.arange(width, dtype=np.float32)[None, :]
    stats = {
        "pixels_one": int(np.count_nonzero(count == 1)),
        "pixels_two": int(np.count_nonzero(count == 2)),
        "pixels_many": int(np.count_nonzero(count >= 3)),
        "pixels_zero": int(np.count_nonzero(count == 0)),
        "pair_pixels": pair_pixels,
        "non_adjacent_pair_pixels": int(np.count_nonzero(
            (count == 2) & (pair_index < 0))),
        "soft_rows_missing_path": 0,
        "path_rows_missing": 0,
        "seam_replaced_pixels": 0,
    }
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        mask = pair_index == index
        if not mask.any():
            continue
        seam_path = np.asarray(paths[:, index], np.float32)
        finite = np.isfinite(seam_path)
        stats["path_rows_missing"] += int(np.count_nonzero(~finite))
        center = (np.asarray(x_eq[:, index], np.float32) if x_eq is not None
                  else np.full(height, 0.5 * width, np.float32))
        fallback = np.where(finite, seam_path, center)
        transition = np.clip((xgrid - (fallback[:, None] - N / 2.0)) / float(N), 0.0, 1.0)
        use = mask & finite[:, None]
        result[camera_a] = np.where(use, 1.0 - transition, result[camera_a])
        result[camera_b] = np.where(use, transition, result[camera_b])
        kept = mask & ~finite[:, None]
        if kept.any():
            stats["soft_rows_missing_path"] += int(np.count_nonzero(kept.any(axis=1)))
            stats["seam_replaced_pixels"] += int(np.count_nonzero(kept))

    # footprint hard mask + renormalise
    result *= valid
    total = result.sum(axis=0)
    positive = total > 1e-12
    result = np.divide(result, np.maximum(total, 1e-12)[None],
                       out=np.zeros_like(result), where=positive[None])
    stats["uncovered_pixels"] = int(np.count_nonzero(~positive & (count > 0)))
    stats["zero_camera_pixels"] = int(np.count_nonzero(count == 0))
    stats["sum_error_pixels"] = int(np.count_nonzero(
        np.abs(total[positive] - 1.0) > 1e-5))
    weights = [np.ascontiguousarray(result[c], np.float32) for c in range(4)]
    return weights, stats


def assert_weights(weights: list[np.ndarray], label: str = "") -> None:
    stack = np.stack(weights)
    total = stack.sum(axis=0)
    if not np.isfinite(stack).all():
        raise AssertionError(f"{label}: NaN/Inf in weights")
    if float(stack.min()) < -1e-7:
        raise AssertionError(f"{label}: negative weight")
    if float(stack.max()) > 1.0 + 1e-6:
        raise AssertionError(f"{label}: weight > 1")
    if np.any(np.abs(total - 1.0) > 1e-4):
        raise AssertionError(f"{label}: sum(w) != 1 at "
                             f"{int(np.count_nonzero(np.abs(total - 1.0) > 1e-4))} px")
    if np.any(np.abs(total) > 1e-6) and np.any(np.abs(total - 1.0) > 1e-4):
        raise AssertionError(f"{label}: partial coverage")


def check_paths_on_valid(paths: np.ndarray, strict: np.ndarray) -> dict[str, int]:
    """Every finite path column must be strictly valid for both pair cameras."""
    height = paths.shape[0]
    out = {"checked_rows": 0, "invalid_rows": 0, "detail": {}}
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        bad = 0
        checked = 0
        for row in range(height):
            value = paths[row, index]
            if not np.isfinite(value):
                continue
            column = int(round(float(value)))
            column = min(max(column, 0), strict.shape[2] - 1)
            checked += 1
            if not (bool(strict[camera_a, row, column]) and
                    bool(strict[camera_b, row, column])):
                bad += 1
        out["checked_rows"] += checked
        out["invalid_rows"] += bad
        out["detail"][index] = {"checked": checked, "invalid": bad}
    return out


# ---------------------------------------------------------------------------
# order conversion
# ---------------------------------------------------------------------------
def metrics_pair_order() -> list[tuple[int, int]]:
    """The cyclic panorama order used by ``metrics.compute_seams``."""
    from metrics import compute_seams
    from geom import load_calib
    calib_dir = "/home/a1/hik-4/Calibration/2027-12-4_1_1840"
    records = load_calib(calib_dir)
    calibs = [{**r["intr"], **r["extr"]} for r in records]
    seams = compute_seams(calibs, 3072, 768, 3072.0 / math.pi)
    return [tuple(int(c) for c in pair) for pair in seams.pairs]


def to_metrics_order(array: np.ndarray, target_pairs: list[tuple[int, int]]) -> np.ndarray:
    """Reorder ``[H,4]`` from ``SEAM_PAIRS`` columns to ``target_pairs``."""
    source = [tuple(p) for p in SEAM_PAIRS]
    index = [source.index(tuple(p)) for p in target_pairs]
    return np.ascontiguousarray(array[:, index])
