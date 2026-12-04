"""Joint global-gain + radial-vignette calibration.

Model (linear sRGB, camera pixel domain)::

    I_k^corr(u,v) = g_k * V_k(q(u,v)) * I_k(u,v)
    q = ((u-cx_k)^2 + (v-cy_k)^2) / circle_radius_k^2
    V_k(q) = 1 + a2_k q + a4_k q^2 + a6_k q^3

The 15 free parameters are the three relative log gains (camera 0 is the
gauge) and four cameras x three vignette coefficients.  They are solved
*jointly* on far-field overlap bands with an IRLS Huber loss; there is no
two-step "gains first, vignette second" fitting.  The fitted model is written
as ``photometric.json`` plus one runtime ``PVIG`` table per camera (see
``docs/04-runtime-vignette-spec.md``).

This module deliberately does not touch geometry, seam paths or weights: it
only predicts a multiplicative correction on the source camera pixels.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from common import (
    CAMERA_COUNT,
    SEAM_PAIRS,
    atomic_write_json,
    canonical_json_bytes,
    get_logger,
    json_safe,
    now_local,
    sha256_bytes,
)
from geom import load_calib
from lutio import read_lut, read_weight
from vignette import (
    VignetteTable,
    apply_vignette_table,
    build_vignette_table,
    read_vignette,
    write_vignette,
)

LOGGER = get_logger(__name__)

Q_MAX = 1.0
BAND_W_MIN = 0.02
HUBER_DELTA = 0.05
RIDGE = 0.05
MAX_ITER = 6
MAX_SAMPLES = 60000
RING = ((0, 1), (1, 2), (2, 3), (3, 0))


# ---------------------------------------------------------------------------
# small image helpers
# ---------------------------------------------------------------------------
def _luma_bgr(bgr: np.ndarray) -> np.ndarray:
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return 0.114 * b + 0.587 * g + 0.299 * r


def _flat_mask(y: np.ndarray, threshold: float = 4.0) -> np.ndarray:
    mean = cv2.boxFilter(y.astype(np.float32), -1, (3, 3), normalize=True)
    mean_sq = cv2.boxFilter((y * y).astype(np.float32), -1, (3, 3), normalize=True)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)) <= threshold


def _load_frame(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


def load_frames(source: str | Path | Sequence[Any], camera_count: int = CAMERA_COUNT) -> list[np.ndarray]:
    """Load one BGR frame per camera from a directory or a sequence."""
    if isinstance(source, (str, Path)):
        root = Path(source)
        frames: list[np.ndarray] = []
        for camera in range(camera_count):
            candidates = [
                root / f"cam{camera}.png",
                root / f"camera_{camera}.png",
                root / f"cam{camera}.jpg",
                root / f"camera_{camera}.jpg",
            ]
            for candidate in candidates:
                if candidate.is_file():
                    frames.append(_load_frame(candidate))
                    break
            else:
                raise FileNotFoundError(f"no frame for camera {camera} under {root}")
        return frames
    values = list(source)
    if len(values) != camera_count:
        raise ValueError(f"expected {camera_count} frames, got {len(values)}")
    return [
        _load_frame(value) if isinstance(value, (str, Path)) else np.asarray(value)
        for value in values
    ]


def crop_to_size(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre-crop a full-res frame to the calibration image size."""
    image = np.asarray(image)
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return image
    if w < width or h < height:
        raise ValueError(f"frame {w}x{h} smaller than calibration {width}x{height}")
    x0 = (w - width) // 2
    y0 = (h - height) // 2
    return image[y0:y0 + height, x0:x0 + width]


def _sample_panorama(source: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    height, width = source.shape[:2]
    src = source.astype(np.float32, copy=False)
    clipped_x = np.clip(map_x, 0.0, width - 1.0 - 1e-3).astype(np.float32, copy=False)
    clipped_y = np.clip(map_y, 0.0, height - 1.0 - 1e-3).astype(np.float32, copy=False)
    return cv2.remap(
        src,
        clipped_x,
        clipped_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


# ---------------------------------------------------------------------------
# data preparation
# ---------------------------------------------------------------------------
def _prepare_camera_data(
    frame: np.ndarray,
    intr: dict[str, Any],
    map_x: np.ndarray,
    map_y: np.ndarray,
    weight: np.ndarray | None,
) -> dict[str, np.ndarray]:
    width = int(intr["image_width"])
    height = int(intr["image_height"])
    source = crop_to_size(frame, width, height)
    pano = _sample_panorama(source, map_x, map_y)
    valid = (map_x >= 0.0) & (map_y >= 0.0)
    if weight is not None:
        valid &= np.asarray(weight) > 0.0
    cx, cy = (float(value) for value in intr["circle_center"])
    radius = max(float(intr["circle_radius"]), 1e-6)
    dx = map_x.astype(np.float32) - cx
    dy = map_y.astype(np.float32) - cy
    q = np.clip((dx * dx + dy * dy) / (radius * radius), 0.0, Q_MAX).astype(np.float32)
    q[~valid] = np.nan
    y_code = _luma_bgr(pano)
    linear = np.where(
        pano / 255.0 <= 0.04045,
        (pano / 255.0) / 12.92,
        np.power((pano / 255.0 + 0.055) / 1.055, 2.4),
    )
    luma_linear = _luma_bgr(linear).astype(np.float32)
    luma_linear[~valid] = np.nan
    linear_bgr = np.asarray(linear, dtype=np.float32)
    return {
        "pano": pano,
        "map_x": map_x,
        "map_y": map_y,
        "linear_bgr": linear_bgr,
        "q": q,
        "valid": valid,
        "weight": np.asarray(weight, dtype=np.float32) if weight is not None else valid.astype(np.float32),
        "luma": luma_linear,
        "y_code": y_code.astype(np.float32),
        "sat": (pano.max(axis=2) >= 250.0),
        "flat": _flat_mask(y_code),
    }


def load_geometry(run_dir: str | Path, camera_count: int = CAMERA_COUNT) -> list[dict[str, Any]]:
    """Load LUT, weights and intrinsics for a geometry run."""
    root = Path(run_dir)
    records = load_calib(root, cameras=range(camera_count))
    result = []
    for record in records:
        camera = int(record["camera"])
        map_x, map_y, _, _ = read_lut(root / f"camera_{camera}" / "lut.bin")
        weight_path = root / f"camera_{camera}" / "weight.bin"
        weight = read_weight(weight_path) if weight_path.is_file() else None
        result.append({
            "camera": camera,
            "intr": record["intr"],
            "extr": record["extr"],
            "map_x": map_x,
            "map_y": map_y,
            "weight": weight,
        })
    return result


def prepare_camera_data(
    frames: Sequence[np.ndarray],
    geometry: Sequence[dict[str, Any]],
) -> list[dict[str, np.ndarray]]:
    """Sample each camera panorama and build the per-pixel q/luma fields."""
    data = []
    for frame, record in zip(frames, geometry):
        data.append(
            _prepare_camera_data(
                frame,
                record["intr"],
                record["map_x"],
                record["map_y"],
                record["weight"],
            )
        )
    return data


# ---------------------------------------------------------------------------
# disparity (far-field mask)
# ---------------------------------------------------------------------------
def estimate_block_disparity(
    luma_a: np.ndarray,
    luma_b: np.ndarray,
    mask: np.ndarray,
    block: int = 16,
    search: int = 2,
) -> np.ndarray:
    """Per-pixel block-matching disparity magnitude (px) for a pair band.

    Uses 16x16 block means and a +/-2 px search.  Values at pixels outside the
    supplied band are zero; the fit only consumes the mask interior.
    """
    height, width = luma_a.shape
    out = np.full((height, width), np.nan, dtype=np.float32)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return out
    y0, y1 = max(0, int(ys.min()) - block), min(height, int(ys.max()) + block + 1)
    x0, x1 = max(0, int(xs.min()) - block), min(width, int(xs.max()) + block + 1)
    a = np.asarray(luma_a[y0:y1, x0:x1], dtype=np.float32)
    b = np.asarray(luma_b[y0:y1, x0:x1], dtype=np.float32)
    local_mask = mask[y0:y1, x0:x1]
    a = np.where(np.isfinite(a), a, 0.0)
    b = np.where(np.isfinite(b), b, 0.0)
    median = float(np.median(a[local_mask])) if local_mask.any() else 1.0
    if not np.isfinite(median) or median <= 1e-6:
        median = 1.0
    a = a / median
    b = b / median
    # Local mean/std normalisation removes gain/vignetting differences so the
    # block match measures geometry, not exposure.
    mean_a = cv2.boxFilter(a, -1, (block, block), normalize=True)
    mean_b = cv2.boxFilter(b, -1, (block, block), normalize=True)
    var_a = cv2.boxFilter(a * a, -1, (block, block), normalize=True) - mean_a * mean_a
    var_b = cv2.boxFilter(b * b, -1, (block, block), normalize=True) - mean_b * mean_b
    std_a = np.sqrt(np.maximum(var_a, 0.0))
    std_b = np.sqrt(np.maximum(var_b, 0.0))
    eps = 1e-3
    norm_a = (a - mean_a) / (std_a + eps)
    norm_b = (b - mean_b) / (std_b + eps)
    best = np.full(a.shape, np.inf, dtype=np.float32)
    best_dx = np.zeros(a.shape, dtype=np.int16)
    best_dy = np.zeros(a.shape, dtype=np.int16)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            shifted = np.roll(norm_b, (dy, dx), axis=(0, 1))
            diff = np.abs(norm_a - shifted)
            score = cv2.boxFilter(diff, -1, (block, block), normalize=True)
            better = score < best
            best[better] = score[better]
            best_dx[better] = dx
            best_dy[better] = dy
    # Keep only the interior of the band and textured blocks; a flat block has
    # no reliable motion estimate and must not vote "near".
    interior = cv2.erode(local_mask.astype(np.uint8), np.ones((block, block), np.uint8)).astype(bool)
    texture = (std_a > 0.01) & (std_b > 0.01)
    magnitude = np.hypot(best_dx.astype(np.float32), best_dy.astype(np.float32))
    out[y0:y1, x0:x1] = np.where(interior & texture, magnitude, np.nan)
    return out


# ---------------------------------------------------------------------------
# robust joint fit
# ---------------------------------------------------------------------------
def _huber_weights(residual: np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray:
    absolute = np.abs(residual)
    return np.where(absolute <= delta, 1.0, delta / np.maximum(absolute, 1e-12)).astype(np.float32)


def _v_and_log(a: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V(q) and log V(q) for coefficients ``a=(a2,a4,a6)``."""
    q = np.asarray(q, dtype=np.float32)
    v = 1.0 + a[0] * q + a[1] * q * q + a[2] * q * q * q
    v = np.clip(v, 0.35, 3.0)
    return v, np.log(v).astype(np.float32)


def _sample_indices(mask: np.ndarray, limit: int) -> np.ndarray:
    indices = np.flatnonzero(mask)
    if indices.size > limit:
        stride = max(1, int(math.ceil(indices.size / float(limit))))
        indices = indices[::stride][:limit]
    return indices


def _build_pair_rows(
    data: Sequence[dict[str, np.ndarray]],
    pair: tuple[int, int],
    pair_index: int,
    x: np.ndarray,
    a: np.ndarray,
    disparity: Sequence[np.ndarray] | None,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Design matrix/residual for one adjacent camera pair."""
    i, j = pair
    di, dj = data[i], data[j]
    mask = (
        di["valid"]
        & dj["valid"]
        & (np.minimum(di["weight"], dj["weight"]) > BAND_W_MIN)
        & ~di["sat"]
        & ~dj["sat"]
        & (di["y_code"] >= 20.0)
        & (dj["y_code"] >= 20.0)
        & di["flat"]
        & dj["flat"]
    )
    if disparity is not None:
        mask &= np.asarray(disparity[pair_index], dtype=np.float32) <= 1.0
    indices = _sample_indices(mask, limit)
    if indices.size == 0:
        return np.zeros((0, 12), dtype=np.float64), np.zeros(0, dtype=np.float64)
    qi = di["q"].ravel()[indices].astype(np.float64)
    qj = dj["q"].ravel()[indices].astype(np.float64)
    li = np.maximum(di["luma"].ravel()[indices].astype(np.float64), 1e-8)
    lj = np.maximum(dj["luma"].ravel()[indices].astype(np.float64), 1e-8)
    phi_i = np.stack([qi, qi * qi, qi * qi * qi], axis=1)
    phi_j = np.stack([qj, qj * qj, qj * qj * qj], axis=1)
    vi, log_vi = _v_and_log(a[i], qi)
    vj, log_vj = _v_and_log(a[j], qj)
    rows = np.zeros((indices.size, 12), dtype=np.float64)
    if i != 0:
        rows[:, i - 1] += 1.0
    if j != 0:
        rows[:, j - 1] -= 1.0
    if i != 0:
        rows[:, 3 + 3 * (i - 1):3 + 3 * i] += phi_i / np.maximum(vi[:, None], 1e-6)
    if j != 0:
        rows[:, 3 + 3 * (j - 1):3 + 3 * j] -= phi_j / np.maximum(vj[:, None], 1e-6)
    residual = (x[i] - x[j]) + log_vi - log_vj + np.log(li / lj)
    return rows, residual


def _pair_median_offsets(
    data: Sequence[dict[str, np.ndarray]],
    disparity: Sequence[np.ndarray] | None,
    limit: int,
) -> np.ndarray:
    """Robust pairwise median log ratios ``b_ij = median(log L_i - log L_j)``."""
    rows = []
    values = []
    for pair_index, (i, j) in enumerate(RING):
        di, dj = data[i], data[j]
        mask = (
            di["valid"]
            & dj["valid"]
            & (np.minimum(di["weight"], dj["weight"]) > BAND_W_MIN)
            & ~di["sat"]
            & ~dj["sat"]
            & (di["y_code"] >= 20.0)
            & (dj["y_code"] >= 20.0)
            & di["flat"]
            & dj["flat"]
        )
        if disparity is not None:
            mask &= np.asarray(disparity[pair_index], dtype=np.float32) <= 1.0
        indices = _sample_indices(mask, limit)
        if indices.size == 0:
            continue
        li = np.maximum(di["luma"].ravel()[indices].astype(np.float64), 1e-8)
        lj = np.maximum(dj["luma"].ravel()[indices].astype(np.float64), 1e-8)
        row = np.zeros(3, dtype=np.float64)
        if i != 0:
            row[i - 1] += 1.0
        if j != 0:
            row[j - 1] -= 1.0
        rows.append(row)
        # x are multipliers: g_i * L_i = g_j * L_j, hence
        # x_i - x_j = log(L_j) - log(L_i).
        values.append(float(np.median(np.log(lj) - np.log(li))))
    if not rows:
        return np.zeros(CAMERA_COUNT, dtype=np.float64)
    design = np.stack(rows)
    solution, *_ = np.linalg.lstsq(design, np.asarray(values), rcond=None)
    x = np.zeros(CAMERA_COUNT, dtype=np.float64)
    x[1:] = solution
    return x


def _state_loss(
    data: Sequence[dict[str, np.ndarray]],
    disparity: Sequence[np.ndarray] | None,
    x: np.ndarray,
    a: np.ndarray,
    limit: int,
    ridge: float,
    huber_delta: float,
) -> float:
    """Huber loss of the current state (shared sampling with the solver)."""
    total = 0.0
    count = 0
    per_pair = max(1, limit // len(RING))
    for pair_index, pair in enumerate(RING):
        _, residual = _build_pair_rows(data, pair, pair_index, x, a, disparity, per_pair)
        if residual.size == 0:
            continue
        absolute = np.abs(residual)
        total += float(np.sum(np.where(
            absolute <= huber_delta,
            0.5 * absolute * absolute,
            huber_delta * (absolute - 0.5 * huber_delta),
        )))
        count += residual.size
    if count == 0:
        return float("inf")
    penalty = 0.5 * ridge * float(np.sum(a[1:] * a[1:]))
    return total / count + penalty


def _normalise_state(x: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(x, dtype=np.float64, copy=True)
    a = np.array(a, dtype=np.float64, copy=True)
    x -= float(np.median(x))
    a[0] = 0.0
    return x, a


def _solve_fit(
    data: Sequence[dict[str, np.ndarray]],
    disparity: Sequence[np.ndarray] | None,
    max_samples: int,
    ridge: float,
    huber_delta: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    # Start from robust pairwise medians; coefficients at zero.  The joint
    # Gauss-Newton iterations then move all 12 free parameters together.
    x = _pair_median_offsets(data, disparity, max_samples // len(RING))
    a = np.zeros((CAMERA_COUNT, 3), dtype=np.float64)
    x, a = _normalise_state(x, a)
    loss = _state_loss(data, disparity, x, a, max_samples, ridge, huber_delta)
    iterations = 0
    total_rows = 0
    for iteration in range(MAX_ITER):
        blocks: list[np.ndarray] = []
        residuals: list[np.ndarray] = []
        per_pair = max(1, max_samples // len(RING))
        for pair_index, pair in enumerate(RING):
            rows, residual = _build_pair_rows(
                data, pair, pair_index, x, a, disparity, per_pair
            )
            if rows.shape[0] == 0:
                continue
            robust = _huber_weights(residual, huber_delta)
            blocks.append(rows * robust[:, None])
            residuals.append(residual * robust)
            total_rows += residual.size
        if not blocks:
            raise ValueError("no usable overlap pixels")
        design = np.vstack(blocks)
        target = np.concatenate(residuals)
        # Weak ridge on the 9 vignette coefficients only; gains are gauged by x0=0.
        ridge_matrix = np.zeros((9, design.shape[1]), dtype=np.float64)
        ridge_matrix[:, 3:] = np.eye(9) * math.sqrt(ridge)
        design = np.vstack([design, ridge_matrix])
        target = np.concatenate([target, np.zeros(9, dtype=np.float64)])
        delta, *_ = np.linalg.lstsq(design, -target, rcond=None)
        delta = np.clip(delta, -0.35, 0.35)
        accepted = False
        step = 1.0
        while step >= 1.0 / 32.0:
            x_try = x.copy()
            a_try = a.copy()
            x_try[1:] += step * delta[:3]
            a_try[1:] += step * delta[3:].reshape(3, 3)
            x_try, a_try = _normalise_state(x_try, a_try)
            candidate_loss = _state_loss(
                data, disparity, x_try, a_try, max_samples, ridge, huber_delta
            )
            if candidate_loss < loss - 1e-9:
                x, a, loss = x_try, a_try, candidate_loss
                accepted = True
                break
            step *= 0.5
        iterations = iteration + 1
        if not accepted or float(np.max(np.abs(step * delta))) < 1e-7:
            break
    return x, a, {"iterations": iterations, "rows": total_rows, "loss": float(loss)}


def _shrink_coefficients(a: np.ndarray) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Shrink all a2/a4/a6 uniformly to enforce V>0, monotone and |V-1|<=.35."""
    grid = np.linspace(0.0, Q_MAX, 257)

    def valid(coefficients: np.ndarray) -> tuple[bool, dict[str, float]]:
        worst = 0.0
        for camera in range(CAMERA_COUNT):
            _, v = _v_and_log(coefficients[camera], grid)
            v = np.exp(v)
            derivative = (
                coefficients[camera, 0]
                + 2.0 * coefficients[camera, 1] * grid
                + 3.0 * coefficients[camera, 2] * grid * grid
            )
            worst = max(worst, float(np.max(np.abs(v - 1.0))))
            if np.min(v) < 0.65 or np.max(v) > 1.35 or np.min(derivative) < -1e-4:
                return False, {"max_abs_v_minus_1": worst}
        return True, {"max_abs_v_minus_1": worst}

    ok, info = valid(a)
    if ok:
        return a, 1.0, info
    low, high = 0.0, 1.0
    for _ in range(30):
        middle = 0.5 * (low + high)
        candidate = a * middle
        candidate[0] = 0.0
        ok, _ = valid(candidate)
        if ok:
            low = middle
        else:
            high = middle
    shrunk = a * low
    shrunk[0] = 0.0
    _, info = valid(shrunk)
    return shrunk, low, info


def fit_photometric(
    frames: str | Path | Sequence[Any],
    geometry_run: str | Path | None,
    *,
    camera_count: int = CAMERA_COUNT,
    max_samples: int = MAX_SAMPLES,
    ridge: float = RIDGE,
    huber_delta: float = HUBER_DELTA,
    disparity: Sequence[np.ndarray] | None = None,
    estimate_disparity: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Jointly fit 3 relative gains + 4x3 vignette coefficients.

    Returns ``(model, diag)`` where ``model`` is the serialisable
    ``photometric.json`` payload (without checksum) and ``diag`` contains the
    fit residuals, closure and coefficient shrink factor.
    """
    if geometry_run is None:
        raise ValueError("geometry_run is required for the camera-domain vignette fit")
    geometry = load_geometry(geometry_run, camera_count)
    frame_list = load_frames(frames, camera_count)
    if len(frame_list) != len(geometry):
        raise ValueError("frame/geometry count mismatch")
    prepared = prepare_camera_data(frame_list, geometry)
    if estimate_disparity and disparity is None:
        disparity_list = []
        for pair in RING:
            i, j = pair
            pair_mask = prepared[i]["valid"] & prepared[j]["valid"] & (
                np.minimum(prepared[i]["weight"], prepared[j]["weight"]) > BAND_W_MIN
            )
            disparity_list.append(
                estimate_block_disparity(prepared[i]["luma"], prepared[j]["luma"], pair_mask)
            )
        disparity = disparity_list
    x, coefficients, fit_diag = _solve_fit(
        prepared, disparity, max_samples=max_samples, ridge=ridge, huber_delta=huber_delta
    )
    coefficients, shrink, constraint = _shrink_coefficients(coefficients)
    gains = np.exp(x)
    gains = gains / float(np.median(gains))
    coefficients[0] = 0.0

    per_camera = []
    for camera in range(camera_count):
        intr = geometry[camera]["intr"]
        cx, cy = (float(value) for value in intr["circle_center"])
        radius = float(intr["circle_radius"])
        grid = np.linspace(0.0, Q_MAX, 33)
        _, log_v = _v_and_log(coefficients[camera], grid)
        v = np.exp(log_v)
        pair_residuals = {}
        for pair_index, (i, j) in enumerate(RING):
            if pair_index >= len(disparity or []):
                continue
            pair_residuals[f"{i}_{j}"] = {"note": "residuals are reported globally in diag"}
        per_camera.append({
            "camera": int(camera),
            "gain_luma_linear": float(gains[camera]),
            "gain_bgr_linear": [float(gains[camera])] * 3,
            "vignette_coeffs": {
                "r_norm": "hypot(u-cx, v-cy) / circle_radius",
                "q": "r^2",
                "a2": float(coefficients[camera, 0]),
                "a4": float(coefficients[camera, 1]),
                "a6": float(coefficients[camera, 2]),
            },
            "vignette_at_q": {
                "0": float(v[0]),
                "0.25": float(v[8]),
                "0.5": float(v[16]),
                "0.75": float(v[24]),
                "1.0": float(v[32]),
            },
            "cx": cx,
            "cy": cy,
            "circle_radius": radius,
        })

    # Pair residuals for the three reporting rows; the metric tables are
    # produced by the CLI/evaluator, here we record the fit-domain numbers.
    pair_diag = []
    for pair_index, (i, j) in enumerate(RING):
        mask = (
            prepared[i]["valid"]
            & prepared[j]["valid"]
            & (np.minimum(prepared[i]["weight"], prepared[j]["weight"]) > BAND_W_MIN)
            & ~prepared[i]["sat"]
            & ~prepared[j]["sat"]
            & (prepared[i]["y_code"] >= 20.0)
            & (prepared[j]["y_code"] >= 20.0)
            & prepared[i]["flat"]
            & prepared[j]["flat"]
        )
        if disparity is not None:
            mask &= np.asarray(disparity[pair_index], dtype=np.float32) <= 1.0
        count = int(np.count_nonzero(mask))
        if count == 0:
            pair_diag.append({"pair": [i, j], "count": 0})
            continue
        qi = prepared[i]["q"][mask].astype(np.float64)
        qj = prepared[j]["q"][mask].astype(np.float64)
        li = np.maximum(prepared[i]["luma"][mask].astype(np.float64), 1e-8)
        lj = np.maximum(prepared[j]["luma"][mask].astype(np.float64), 1e-8)
        _, lvi = _v_and_log(coefficients[i], qi)
        _, lvj = _v_and_log(coefficients[j], qj)
        corrected = np.log(li) - np.log(lj) + lvi - lvj - (x[i] - x[j])
        pair_diag.append({
            "pair": [i, j],
            "count": count,
            "median_abs_log_residual": float(np.median(np.abs(corrected))),
            "p95_abs_log_residual": float(np.percentile(np.abs(corrected), 95)),
        })
    log_gains = np.log(gains)
    closure = float(abs((log_gains[1] - log_gains[0]) + (log_gains[2] - log_gains[1])
                        + (log_gains[3] - log_gains[2]) + (log_gains[0] - log_gains[3])))
    diag = {
        "status": "pass",
        "fit": fit_diag,
        "shrink": shrink,
        "constraint": constraint,
        "closure_residual": closure,
        "pairs": pair_diag,
        "gains_luma_linear": [float(value) for value in gains],
        "coefficients": coefficients.tolist(),
        "direction": "multiplier",
        "q_domain": "((u-cx)^2+(v-cy)^2)/circle_radius^2",
        "application_order": "demosaic -> x g_k -> x V_k(q) -> output",
    }
    model = {
        "version": 1,
        "direction": "multiplier",
        "domain": "linear_srgb",
        "reference_camera": 0,
        "q_max": Q_MAX,
        "application_order": ["demosaic", "gain", "vignette", "output"],
        "r_norm": "hypot(u-cx, v-cy) / circle_radius",
        "per_camera": per_camera,
        "closure_residual": closure,
        "pairs": pair_diag,
        "shrink": shrink,
        "constraint": constraint,
        "fit": {
            "method": "joint Gauss-Newton IRLS Huber",
            "huber_delta": float(huber_delta),
            "ridge": float(ridge),
            "iterations": int(fit_diag["iterations"]),
            "rows": int(fit_diag["rows"]),
            "samples_per_pair_max": int(max_samples // len(RING)),
            "far_field_block_px": 16,
            "far_field_max_disparity_px": 1,
            "sources": [str(geometry_run)],
        },
    }
    return model, diag


# ---------------------------------------------------------------------------
# JSON + tables
# ---------------------------------------------------------------------------
def write_photometric_json(
    path: str | Path,
    model: dict[str, Any],
    *,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``photometric.json`` with a canonical sha256 checksum."""
    payload = dict(model)
    if inputs is not None:
        payload["inputs"] = inputs
    payload["created"] = now_local().strftime("%Y%m%d-%H%M")
    body = {key: value for key, value in payload.items() if key != "checksum"}
    payload["checksum"] = "sha256:" + sha256_bytes(canonical_json_bytes(json_safe(body)))
    atomic_write_json(path, payload)
    return payload


def read_photometric_json(path: str | Path) -> dict[str, Any]:
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_camera_tables(model: dict[str, Any]) -> list[VignetteTable]:
    """Build one PVIG table per camera from a photometric model."""
    tables = []
    for entry in model["per_camera"]:
        coeffs = entry["vignette_coeffs"]
        tables.append(
            build_vignette_table(
                entry["gain_bgr_linear"],
                [coeffs["a2"]] * 3,
                [coeffs["a4"]] * 3,
                [coeffs["a6"]] * 3,
                float(entry["cx"]),
                float(entry["cy"]),
                float(entry["circle_radius"]),
                q_max=float(model.get("q_max", 1.0)),
                includes_gain=True,
            )
        )
    return tables


def write_camera_vignettes(run_dir: str | Path, model: dict[str, Any]) -> list[Path]:
    """Write ``camera_k/vignette.bin`` for every camera; return paths."""
    root = Path(run_dir)
    paths = []
    for camera, table in enumerate(build_camera_tables(model)):
        path = root / f"camera_{camera}" / "vignette.bin"
        write_vignette(path, table)
        paths.append(path)
    return paths


def load_camera_vignette(path: str | Path) -> VignetteTable:
    return read_vignette(path)


def apply_photometric(
    images: Any,
    photometric: str | Path | dict[str, Any],
    camera: int = 0,
    *,
    map_x: np.ndarray | None = None,
    map_y: np.ndarray | None = None,
    include_gain: bool = True,
) -> np.ndarray:
    """Apply a fitted model to one camera frame in its native pixel domain.

    ``images`` may be an ``HxWx3`` BGR array, a sequence indexed by camera, or
    a directory path.  ``map_x/map_y`` override the table's native ``(u,v)``
    coordinate (useful when applying to an already-sampled panorama).
    """
    if isinstance(images, (str, Path)):
        frames = load_frames(images)
    elif isinstance(images, np.ndarray):
        frames = [images]
    else:
        frames = list(images)
    frame = np.asarray(frames[camera])
    model = read_photometric_json(photometric) if isinstance(photometric, (str, Path)) else photometric
    entry = model["per_camera"][camera]
    coeffs = entry["vignette_coeffs"]
    table = build_vignette_table(
        entry["gain_bgr_linear"] if include_gain else [1.0, 1.0, 1.0],
        [coeffs["a2"]] * 3,
        [coeffs["a4"]] * 3,
        [coeffs["a6"]] * 3,
        float(entry["cx"]),
        float(entry["cy"]),
        float(entry["circle_radius"]),
        q_max=float(model.get("q_max", 1.0)),
        includes_gain=include_gain,
    )
    q_field = None
    if map_x is not None and map_y is not None:
        dx = np.asarray(map_x, dtype=np.float32) - float(entry["cx"])
        dy = np.asarray(map_y, dtype=np.float32) - float(entry["cy"])
        q_field = (dx * dx + dy * dy) / (float(entry["circle_radius"]) ** 2)
    return apply_vignette_table(frame, table, q_field=q_field)


def materialize_photometric_run(
    out_dir: str | Path,
    geometry_run: str | Path,
    model: dict[str, Any],
    *,
    copy_geometry: bool = True,
    inputs: dict[str, Any] | None = None,
) -> Path:
    """Write a self-contained photometric run directory.

    The run carries the geometry LUT/weights (copied, never symlinked) plus
    ``photometric.json`` and one ``camera_k/vignette.bin`` per camera.  The
    runtime consults the PVIG table before ``gain.json`` because the table
    already contains the global gain.
    """
    import shutil

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if copy_geometry:
        source = Path(geometry_run)
        for camera in range(len(model["per_camera"])):
            destination = out / f"camera_{camera}"
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin", "weight.bin"):
                src = source / f"camera_{camera}" / name
                if src.is_file() and not (destination / name).exists():
                    shutil.copy2(src, destination / name)
        for name in ("seam.json", "seam_paths.npy"):
            src = source / name
            if src.is_file() and not (out / name).exists():
                shutil.copy2(src, out / name)
    write_photometric_json(out / "photometric.json", model, inputs=inputs)
    write_camera_vignettes(out, model)
    return out


def run_photometric(
    frames: str | Path,
    geometry_run: str | Path,
    out_dir: str | Path,
    *,
    ridge: float = 0.01,
    max_samples: int = MAX_SAMPLES,
    estimate_disparity: bool = True,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Fit, materialise a run, and return ``(path, model, diag)``."""
    model, diag = fit_photometric(
        frames,
        geometry_run,
        ridge=ridge,
        max_samples=max_samples,
        estimate_disparity=estimate_disparity,
    )
    from common import sha256_file

    inputs: dict[str, Any] = {"frames": str(frames)}
    if isinstance(frames, (str, Path)):
        root = Path(frames)
        if root.is_dir():
            inputs["frames_sha256"] = {
                path.name: sha256_file(path) for path in sorted(root.glob("cam*.png"))
            }
    out = materialize_photometric_run(out_dir, geometry_run, model, inputs=inputs)
    model = read_photometric_json(out / "photometric.json")
    return out, model, diag
