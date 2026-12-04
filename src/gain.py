"""Photometric gain estimation from panorama overlap bands.

The model is ``I_k^lin(p) = g_k^c * V_k(p) * I_true(p)`` for linear sRGB
channels.  Pairwise log ratios inside the overlap band give

``b_ij^c = median log(L_j^c / L_i^c)``

and a weighted least-squares problem with ``x_0 = 0`` recovers
``g_k^c = exp(x_k - median(x))``.  The closure residual of the ring
``0 -> 1 -> 2 -> 3 -> 0`` is the acceptance gate; a large residual means the
pairwise estimates disagree and the gain set must not be used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from common import (
    CAMERA_COUNT,
    DEFAULT_BAND_W_MIN,
    DEFAULT_RAMP_DEG,
    atomic_write_text,
    canonical_json_bytes,
    get_logger,
    now_local,
    sha256_bytes,
    timestamp_compact,
)

LOGGER = get_logger(__name__)

_RING = ((0, 1), (1, 2), (2, 3), (3, 0))
_SATURATION = 250.0
_BRIGHT_Y = 20.0
_FLAT_STD = 4.0
_NEAR_PX = 1.0
_LOG_RATIO_LOW = np.log(0.5)
_LOG_RATIO_HIGH = np.log(2.0)
_CLOSURE_PASS = 0.05
_CLOSURE_REJECT = 0.12
_MIN_PIXELS = 2000
_MAD_MAX = 0.06
_OVEREXPOSURE_GAIN = 1.10
_OVEREXPOSURE_FRACTION = 0.005


def _srgb_to_linear(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((values + 0.055) / 1.055, 2.4),
    )


def _linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def _luma(bgr: np.ndarray) -> np.ndarray:
    blue, green, red = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return 0.114 * blue + 0.587 * green + 0.299 * red


def _flat_mask(luma: np.ndarray, window: int = 3, threshold: float = _FLAT_STD) -> np.ndarray:
    mean = cv2.boxFilter(luma.astype(np.float32), -1, (window, window), normalize=True)
    mean_square = cv2.boxFilter(
        (luma * luma).astype(np.float32), -1, (window, window), normalize=True
    )
    variance = np.maximum(mean_square - mean * mean, 0.0)
    return np.sqrt(variance) <= threshold


def _build_pair_masks(
    linear: Sequence[np.ndarray],
    srgb: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    disparity: np.ndarray | None,
    band_w_min: float,
) -> list[dict[str, Any]]:
    """Shared pixel masks for each of the four circular overlap pairs."""
    count = len(linear)
    valid = [np.asarray(weight) > 0.0 for weight in weights]
    luma = [_luma(frame) for frame in srgb]
    saturated = [np.max(frame, axis=2) > _SATURATION for frame in srgb]
    bright = [luma_value >= _BRIGHT_Y for luma_value in luma]
    flat = [_flat_mask(luma_value) for luma_value in luma]
    if disparity is not None:
        disparity_array = np.asarray(disparity, dtype=np.float32)
        if disparity_array.shape != weights[0].shape:
            # The M4 field is normally H/16 x W/16; nearest-neighbour
            # upsampling keeps the block decision at every panorama pixel.
            disparity_array = cv2.resize(
                disparity_array,
                (weights[0].shape[1], weights[0].shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        near = np.abs(disparity_array) > _NEAR_PX
    else:
        near = None
    pairs: list[dict[str, Any]] = []
    for camera_a, camera_b in _RING:
        if camera_a >= count or camera_b >= count:
            continue
        band = (weights[camera_a] >= band_w_min) & (weights[camera_b] >= band_w_min)
        mask = (
            band
            & valid[camera_a]
            & valid[camera_b]
            & ~saturated[camera_a]
            & ~saturated[camera_b]
            & bright[camera_a]
            & bright[camera_b]
            & flat[camera_a]
            & flat[camera_b]
        )
        if near is not None:
            mask &= ~near
        log_ratio = np.full(mask.shape, np.nan, dtype=np.float32)
        log_ratio[mask] = np.log(
            np.maximum(luma[camera_b][mask], 1e-8)
            / np.maximum(luma[camera_a][mask], 1e-8)
        )
        pairs.append(
            {
                "a": camera_a,
                "b": camera_b,
                "mask": mask,
                "count": int(np.count_nonzero(mask)),
                "log_ratio_luma": log_ratio,
            }
        )
    return pairs


def _pair_channel_stats(
    linear_a: np.ndarray,
    linear_b: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    log_ratio = np.log(
        np.maximum(linear_b[mask], 1e-8) / np.maximum(linear_a[mask], 1e-8)
    )
    if log_ratio.size == 0:
        return {"count": 0, "median": 0.0, "mad": float("inf"), "inlier": None}
    median = float(np.median(log_ratio))
    inlier = (log_ratio >= _LOG_RATIO_LOW) & (log_ratio <= _LOG_RATIO_HIGH)
    # The inlier mask is part of the spec's mask, so the reported median/MAD
    # are recomputed on the inliers after the first robust pass.
    if np.any(inlier):
        inlier_ratios = log_ratio[inlier]
        median = float(np.median(inlier_ratios))
        mad = float(np.median(np.abs(inlier_ratios - median)))
    else:
        mad = float("inf")
    return {
        "count": int(np.count_nonzero(inlier)),
        "median": median,
        "mad": mad,
        "inlier": inlier,
        "log_ratio": log_ratio,
    }


def _solve_channel(
    pairs: Sequence[dict[str, Any]],
    channel: int,
    camera_count: int,
) -> tuple[np.ndarray, int, float]:
    """Weighted LS for one channel; returns gains, equations used, condition."""
    normal = np.zeros((camera_count - 1, camera_count - 1), dtype=np.float64)
    rhs = np.zeros(camera_count - 1, dtype=np.float64)
    used = 0
    for pair in pairs:
        stats = pair["channels"][channel]
        if stats["count"] < _MIN_PIXELS or stats["mad"] > _MAD_MAX:
            continue
        weight = float(stats["count"])
        camera_a, camera_b = pair["a"], pair["b"]
        value = float(stats["median"])
        if camera_a == 0:
            normal[camera_b - 1, camera_b - 1] += weight
            rhs[camera_b - 1] += weight * value
        elif camera_b == 0:
            normal[camera_a - 1, camera_a - 1] += weight
            rhs[camera_a - 1] -= weight * value
        else:
            normal[camera_a - 1, camera_a - 1] += weight
            normal[camera_b - 1, camera_b - 1] += weight
            normal[camera_a - 1, camera_b - 1] -= weight
            normal[camera_b - 1, camera_a - 1] -= weight
            rhs[camera_a - 1] -= weight * value
            rhs[camera_b - 1] += weight * value
        used += 1
    if used < camera_count - 1:
        return np.ones(camera_count), used, float("inf")
    try:
        solution = np.linalg.solve(normal, rhs)
        condition = float(np.linalg.cond(normal))
    except np.linalg.LinAlgError:
        return np.ones(camera_count), used, float("inf")
    if not np.isfinite(condition) or condition > 1e12:
        return np.ones(camera_count), used, condition
    offset = np.concatenate(([0.0], solution))
    gains = np.exp(offset - np.median(offset))
    return gains, used, condition


def _closure(pairs: Sequence[dict[str, Any]], channel: int) -> float:
    by_pair: dict[tuple[int, int], float] = {}
    for pair in pairs:
        stats = pair["channels"][channel]
        if stats["count"] >= _MIN_PIXELS and stats["mad"] <= _MAD_MAX:
            by_pair[(pair["a"], pair["b"])] = float(stats["median"])
    total = 0.0
    for camera_a, camera_b in _RING:
        key = (camera_a, camera_b)
        if key not in by_pair:
            return float("inf")
        total += by_pair[key]
    return abs(total)


def estimate_gain(
    panorama_per_cam: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    ramp_deg: float = DEFAULT_RAMP_DEG,
    disparity: np.ndarray | None = None,
    band_w_min: float = DEFAULT_BAND_W_MIN,
    camera_count: int = CAMERA_COUNT,
    return_mode: str = "multiplier",
) -> tuple[list[tuple[float, float, float]], dict[str, Any]]:
    """Estimate per-camera linear BGR gains from overlap regions.

    Parameters
    ----------
    panorama_per_cam:
        One BGR ``H x W x 3`` uint8 (or float 0..255) panorama per camera,
        sampled with that camera's LUT; black where outside the footprint.
    weights:
        Blend weights matching the panoramas (used for the valid mask and the
        overlap band ``min(w_a, w_b) >= band_w_min``).
    ramp_deg:
        Reference ramp recorded in diagnostics (the band comes from weights).
    disparity:
        Optional M4 disparity field in pixels; blocks with ``|d| > 1`` are
        excluded as near-field parallax.
    band_w_min:
        Minimum smaller weight of the pair; 0.02 for gain.
    camera_count:
        Number of cameras (fixed at four for this project).

    Returns
    -------
    gains, diag:
        ``gains`` is ``[(B, G, R), ...]`` in linear sRGB.  By default these
        are **multipliers** to apply to the observed image (median-normalised
        to one), i.e. ``I_corrected = gain * I_observed``.  Pass
        ``return_mode="response"`` for the legacy response
        (``I_observed = response * I_true``, the inverse direction).

        ``diag`` contains the pair statistics, closure residuals, the
        pass/degraded/reject decision and any over-exposure rescale.  It also
        records both directions: ``gains_luma_linear`` follows
        ``return_mode`` while ``responses_luma_linear`` always stores the raw
        response used by the closure gate.

    Notes
    -----
    The keyword is named ``return_mode`` rather than the prose ``return``
    because ``return`` is a Python keyword and cannot be used as an argument
    name.
    """
    if return_mode not in ("multiplier", "response"):
        raise ValueError("return_mode must be 'multiplier' or 'response'")
    if len(panorama_per_cam) != camera_count or len(weights) != camera_count:
        raise ValueError(f"expected {camera_count} panoramas and weights")
    srgb = [
        np.asarray(frame, dtype=np.float64).clip(0.0, 255.0)
        for frame in panorama_per_cam
    ]
    linear = [_srgb_to_linear(frame / 255.0) for frame in srgb]
    pairs = _build_pair_masks(linear, srgb, weights, disparity, band_w_min)
    for pair in pairs:
        pair["channels"] = [
            _pair_channel_stats(
                linear[pair["a"]][..., channel],
                linear[pair["b"]][..., channel],
                pair["mask"],
            )
            for channel in range(3)
        ]

    channel_gains: list[np.ndarray] = []
    channel_conditions: list[float] = []
    channel_used: list[int] = []
    for channel in range(3):
        gains, used, condition = _solve_channel(pairs, channel, camera_count)
        channel_gains.append(gains)
        channel_conditions.append(condition)
        channel_used.append(used)
    # Per-channel solutions are kept for diagnostics.  v1 has no whiteboard,
    # so spec §2.b says the final channel gains are the luminance gains
    # (g_k^c = g_k^Y); chroma correction is only enabled with a whiteboard.
    gains_bgr = np.stack(channel_gains, axis=1)  # (K, 3) B,G,R

    # Recompute luma pair statistics explicitly (channel 0 here is only a
    # stand-in; the actual luma statistic uses Y).
    luma_pairs: list[dict[str, Any]] = []
    for pair in pairs:
        mask = pair["mask"]
        luma_a = _luma(linear[pair["a"]])
        luma_b = _luma(linear[pair["b"]])
        stats = _pair_channel_stats(luma_a, luma_b, mask)
        luma_pairs.append(
            {
                "a": pair["a"],
                "b": pair["b"],
                "channels": [stats],
                "count": int(np.count_nonzero(mask)),
            }
        )
    gains_luma, luma_used, luma_condition = _solve_channel(
        luma_pairs, 0, camera_count
    )
    gains_bgr = np.repeat(gains_luma[:, None], 3, axis=1)

    closure_channels = [_closure(pairs, channel) for channel in range(3)]
    closure_luma = _closure(luma_pairs, 0)
    closure_max = max(closure_channels + [closure_luma])
    if closure_max <= _CLOSURE_PASS:
        status = "pass"
        accepted = True
    elif closure_max <= _CLOSURE_REJECT:
        status = "degraded"
        accepted = True
    else:
        status = "reject"
        accepted = False

    reference = 0
    g_max = float(np.max(gains_luma))
    overexposure_scaled = False
    if g_max > _OVEREXPOSURE_GAIN:
        reference_luma = _luma(srgb[reference])
        valid_reference = np.asarray(weights[reference]) > 0.0
        threshold = 255.0 / g_max
        clipped = (reference_luma >= threshold) & valid_reference
        fraction = float(np.count_nonzero(clipped) / max(np.count_nonzero(valid_reference), 1))
        if fraction > _OVEREXPOSURE_FRACTION:
            gains_bgr /= g_max
            gains_luma /= g_max
            overexposure_scaled = True
            LOGGER.warning(
                "over-exposure guard: g_max=%.3f clipped fraction=%.4f, scaled down",
                g_max,
                fraction,
            )

    # Per-camera inlier counts for the luma alignment.
    inliers = [0] * camera_count
    for pair in luma_pairs:
        stats = pair["channels"][0]
        if stats["count"] >= _MIN_PIXELS and stats["mad"] <= _MAD_MAX:
            inliers[pair["a"]] += int(stats["count"])
            inliers[pair["b"]] += int(stats["count"])

    pair_diag: list[dict[str, Any]] = []
    for pair, luma_pair in zip(pairs, luma_pairs):
        luma_stats = luma_pair["channels"][0]
        pair_diag.append(
            {
                "i": pair["a"],
                "j": pair["b"],
                "count": pair["count"],
                "inliers": int(luma_stats["count"]),
                "b_luma": float(luma_stats["median"]),
                "mad_luma": float(luma_stats["mad"]),
                "b_bgr": [float(pair["channels"][c]["median"]) for c in range(3)],
                "mad_bgr": [float(pair["channels"][c]["mad"]) for c in range(3)],
                "usable": bool(
                    luma_stats["count"] >= _MIN_PIXELS
                    and luma_stats["mad"] <= _MAD_MAX
                ),
            }
        )

    diag = {
        "status": status,
        "accepted": accepted,
        "reference_camera": reference,
        "ramp_deg": float(ramp_deg),
        "band_w_min": float(band_w_min),
        "closure_residual": float(closure_max),
        "closure_residual_luma": float(closure_luma),
        "closure_residual_bgr": [float(value) for value in closure_channels],
        "closure_gate": {
            "pass": _CLOSURE_PASS,
            "reject": _CLOSURE_REJECT,
        },
        "overexposure": {
            "g_max": g_max,
            "scaled": overexposure_scaled,
        },
        "solver": {
            "equations": int(luma_used),
            "condition": float(luma_condition),
            "channel_conditions": [float(value) for value in channel_conditions],
            "channel_equations": [int(value) for value in channel_used],
        },
        "pairs": pair_diag,
        "gains_luma_linear": [float(value) for value in gains_luma],
        "inliers": inliers,
    }
    # --- direction conversion -------------------------------------------------
    # Internally the solver produces the *response* g_k (observed = g_k *
    # truth).  Rendering needs the multiplier m_k = 1 / g_k.  Both are
    # median-normalised to one; the reciprocal is renormalised because the
    # median of reciprocals is not one.
    responses_bgr = np.array(gains_bgr, dtype=np.float64, copy=True)
    responses_luma = np.array(gains_luma, dtype=np.float64, copy=True)
    if return_mode == "multiplier":
        gains_bgr = 1.0 / responses_bgr
        gains_luma = 1.0 / responses_luma
        scale = 1.0 / float(np.median(gains_luma))
        gains_bgr *= scale
        gains_luma *= scale
    diag["direction"] = return_mode
    diag["responses_luma_linear"] = [float(value) for value in responses_luma]
    diag["gains_luma_linear"] = [float(value) for value in gains_luma]
    gains = [tuple(float(value) for value in gains_bgr[camera]) for camera in range(camera_count)]
    return gains, diag


def write_gain_json(
    path: str | Path,
    gains: Sequence[Sequence[float]],
    diag: dict[str, Any] | None = None,
    inputs: dict[str, Any] | None = None,
    created: str | None = None,
    direction: str = "multiplier",
) -> dict[str, Any]:
    """Write a gain.json following the spec §2.b schema (with checksum).

    ``gain_luma_linear``/``gain_bgr_linear`` are always **multipliers**; this
    function refuses to write a response array under that name.
    """
    if direction != "multiplier":
        raise ValueError("write_gain_json only writes multiplier gains")
    diag = diag or {}
    per_camera = []
    inliers = diag.get("inliers", [0] * len(gains))
    closures = diag.get("closure_residual_bgr", [0.0, 0.0, 0.0])
    closure_max = float(diag.get("closure_residual", 0.0))
    for camera, gain in enumerate(gains):
        values = [float(value) for value in gain]
        if len(values) != 3:
            raise ValueError("each gain must be (B, G, R)")
        per_camera.append(
            {
                "camera": camera,
                "gain_luma_linear": float(
                    diag.get("gains_luma_linear", [1.0] * len(gains))[camera]
                ),
                "gain_bgr_linear": values,
                "source": "overlap_ls",
                "inliers": int(inliers[camera]) if camera < len(inliers) else 0,
                "closure_residual": closure_max,
            }
        )
    payload: dict[str, Any] = {
        "version": 1,
        "direction": "multiplier",
        "domain": "linear_srgb",
        "reference_camera": int(diag.get("reference_camera", 0)),
        "normalization": "median1",
        "per_camera": per_camera,
        "flat_field": None,
        "inputs": dict(inputs or {}),
        "created": created or timestamp_compact(),
        "diagnostics": {
            "direction": "multiplier",
            "response_note": "gain_* are multipliers; raw responses are in diagnostics.responses_luma_linear",
            "status": diag.get("status", "unknown"),
            "closure_residual_bgr": [float(value) for value in closures],
            "closure_residual_luma": float(diag.get("closure_residual_luma", closure_max)),
            "pairs": diag.get("pairs", []),
            "overexposure": diag.get("overexposure", {"scaled": False}),
            "solver": diag.get("solver", {}),
        },
    }
    checksum = sha256_bytes(canonical_json_bytes(payload))
    payload["checksum"] = f"sha256:{checksum}"
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return payload


def read_gain_json(path: str | Path) -> dict[str, Any]:
    """Read and verify a gain.json checksum; returns the decoded payload."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    checksum = payload.get("checksum", "")
    body = dict(payload)
    body.pop("checksum", None)
    expected = "sha256:" + sha256_bytes(canonical_json_bytes(body))
    if checksum != expected:
        raise ValueError(
            f"{path}: checksum mismatch ({checksum!r} != {expected!r})"
        )
    return payload
