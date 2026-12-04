"""Seam energy terms: colour, gradient and disparity disagreement.

All three terms are normalised with their own p5/p95 range and clamped to
``[0, 1]`` before the fixed ``0.4 / 0.4 / 0.2`` combination:

``Ec = |I_a - I_b|``
``Eg = ||grad(I_a) - grad(I_b)||^2``
``Ed = 1 - exp(-dist(p, P)^2 / (2 sigma_d^2))`` where ``P`` are 16 px blocks
with ``|disparity| > 2 px``.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from common import get_logger

LOGGER = get_logger(__name__)

DEFAULT_DISPARITY_THRESHOLD = 2.0
DEFAULT_SIGMA_D = 24.0
DEFAULT_WEIGHTS = (0.4, 0.4, 0.2)


def _gray(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim == 2:
        return array.astype(np.float32, copy=False)
    blue, green, red = array[..., 0], array[..., 1], array[..., 2]
    return (0.114 * blue + 0.587 * green + 0.299 * red).astype(np.float32, copy=False)


def normalize_term(term: np.ndarray, low_percentile: float = 5.0, high_percentile: float = 95.0) -> np.ndarray:
    """Percentile-normalise a non-negative energy term to ``[0, 1]``."""
    values = np.asarray(term, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low = float(np.percentile(finite, low_percentile))
    high = float(np.percentile(finite, high_percentile))
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    normalized = (values - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)


def ec_term(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Grey-level absolute difference."""
    return np.abs(_gray(frame_a) - _gray(frame_b)).astype(np.float32, copy=False)


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def eg_term(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Squared norm of the 3x3 Sobel gradient difference."""
    gx_a, gy_a = _gradients(_gray(frame_a))
    gx_b, gy_b = _gradients(_gray(frame_b))
    return ((gx_a - gx_b) ** 2 + (gy_a - gy_b) ** 2).astype(np.float32, copy=False)


def ed_term(
    disparity: np.ndarray | None,
    threshold: float = DEFAULT_DISPARITY_THRESHOLD,
    sigma_d: float = DEFAULT_SIGMA_D,
    target_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Distance-transform penalty around high-disparity blocks."""
    field = np.asarray(disparity, dtype=np.float32)
    if field.ndim != 2:
        raise ValueError("disparity must be a 2-D field")
    if target_shape is not None and field.shape != tuple(target_shape):
        field = cv2.resize(
            field,
            (int(target_shape[1]), int(target_shape[0])),
            interpolation=cv2.INTER_NEAREST,
        )
    high = np.abs(field) > float(threshold)
    if not high.any():
        return np.zeros(field.shape, dtype=np.float32)
    free = (~high).astype(np.uint8)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    exponent = -(distance.astype(np.float64) ** 2) / (2.0 * float(sigma_d) ** 2)
    return (1.0 - np.exp(exponent)).astype(np.float32, copy=False)


def combined_energy(
    ec: np.ndarray,
    eg: np.ndarray,
    ed: np.ndarray,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """Combine already-normalised terms with ``0.4 / 0.4 / 0.2`` by default."""
    weight_array = np.asarray(weights, dtype=np.float64)
    if weight_array.shape != (3,):
        raise ValueError("weights must have three entries")
    if not np.isclose(weight_array.sum(), 1.0, atol=1e-6):
        raise ValueError("energy weights must sum to one")
    return (
        weight_array[0] * normalize_term(ec)
        + weight_array[1] * normalize_term(eg)
        + weight_array[2] * normalize_term(ed)
    ).astype(np.float32)


def energy_terms(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    disparity: np.ndarray | None = None,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    disparity_threshold: float = DEFAULT_DISPARITY_THRESHOLD,
    sigma_d: float = DEFAULT_SIGMA_D,
) -> dict[str, np.ndarray]:
    """Compute ``Ec``, ``Eg``, ``Ed`` and the combined cost for one seam."""
    ec = ec_term(frame_a, frame_b)
    eg = eg_term(frame_a, frame_b)
    ed = (
        ed_term(disparity, disparity_threshold, sigma_d, target_shape=ec.shape)
        if disparity is not None
        else np.zeros_like(ec)
    )
    return {
        "Ec": ec,
        "Eg": eg,
        "Ed": ed,
        "energy": combined_energy(ec, eg, ed, weights),
    }
