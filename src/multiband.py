"""Offline two-band ("multi-band lite") blending prototype -- NOT wired into
the runtime.

Idea
----
The shipped pipeline blends the two cameras around a seam with a *hard* linear
feather ``N`` px wide (N=16/32).  That kills the double image but leaves the
photometric step (10-40 grey) spread over only a few dozen columns, which the
eye reads as a soft vertical brightness band.

Classic multi-band blending splits the panorama into frequency bands and uses a
different blend width per band:

* high band  -> hard seam (``w_hard``, N=16/32)  : no double image
* low  band  -> wide ramp (``w_soft``, >=150 px) : the step becomes a slope

This module implements the 2-band case at full panorama resolution:

    I_k = per-camera panorama, gain applied exactly like the runtime
    L_k = low band of I_k   (1/4 resolution -> guided filter / gaussian -> up)
    H_k = I_k - L_k         (high band, never materialised as its own array)

    out = sum_k w_hard(k) * H_k + sum_k w_soft(k) * L_k
        = S + sum_k (w_soft(k) - w_hard(k)) * L_k      with S = sum w_hard I_k

so only one extra full-resolution accumulator is needed per candidate.

Both weight sets are built from the *same* seam geometry as the shipped run
(``seam.synthesize_weights``), verified bit-exact against the weight.bin of
``20261204-1527_seamgain_v1`` (N=16) and ``20261204-1755_final_v1`` (N=32).

Offline only: no kernel, no runtime changes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import metrics as _m
import render as _render

# Same cyclic pair order used by seam.synthesize_weights.
SEAM_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 3), (3, 2), (2, 1))

#: metrics.compute_seams() orders its pairs as ((0,3),(3,2),(2,1),(1,0)), i.e.
#: one step ahead of SEAM_PAIRS.  ``seam_paths.npy`` on disk follows the metrics
#: order, so a roll of +1 puts an array in SEAM_PAIRS order.
METRICS_PAIR_ORDER: Tuple[Tuple[int, int], ...] = ((0, 3), (3, 2), (2, 1), (1, 0))


def to_pair_order(arr: np.ndarray) -> np.ndarray:
    """Reorder a ``[..., 4]`` per-pair array from metrics order to SEAM_PAIRS."""
    return np.roll(np.asarray(arr), 1, axis=-1)


def pair_transition_weights(base: Sequence[np.ndarray],
                            paths: np.ndarray,
                            strict: np.ndarray,
                            theta: np.ndarray,
                            x_eq: Optional[np.ndarray],
                            width_px: float) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Per-camera blend weights with a configurable seam transition width.

    Port of :func:`seam.synthesize_weights` with ``N`` replaced by the float
    ``width_px`` so that the low band can use a much wider ramp.  With
    ``width_px = N`` the output is bit-identical to the shipped weights.

    ``paths``/``x_eq`` are ``[H, 4]`` in :data:`SEAM_PAIRS` order.
    """
    height, width = base[0].shape
    valid = np.asarray(strict, bool)
    count = valid.sum(axis=0)
    base_stack = np.stack([np.asarray(b, np.float32) for b in base], axis=0)
    total = base_stack.sum(axis=0)
    soft = np.divide(base_stack, np.maximum(total, 1e-12)[None],
                     out=np.zeros_like(base_stack), where=(total > 1e-12)[None])
    result = soft.copy()

    # |V| == 1 -> that camera alone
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

    # |V| == 2 -> seam pair feather, t is global in x
    pair_index = np.full((height, width), -1, np.int16)
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        selected = valid[camera_a] & valid[camera_b] & (count == 2)
        pair_index[selected] = index
    xgrid = np.arange(width, dtype=np.float32)[None, :]
    stats: Dict[str, Any] = {
        "pixels_one": int(np.count_nonzero(count == 1)),
        "pixels_two": int(np.count_nonzero(count == 2)),
        "pixels_many": int(np.count_nonzero(count >= 3)),
        "pixels_zero": int(np.count_nonzero(count == 0)),
        "non_adjacent_pair_pixels": int(np.count_nonzero((count == 2) & (pair_index < 0))),
        "width_px": float(width_px),
        "pair_pixels": {int(i): int(np.count_nonzero(pair_index == i)) for i in range(4)},
    }
    half = 0.5 * float(width_px)
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        mask = pair_index == index
        if not mask.any():
            continue
        path = np.asarray(paths[:, index], np.float32)
        finite = np.isfinite(path)
        center = (np.asarray(x_eq[:, index], np.float32)
                  if x_eq is not None else np.full(height, 0.5 * width, np.float32))
        fallback = np.where(finite, path, center)
        transition = np.clip((xgrid - (fallback[:, None] - half)) / float(width_px),
                             0.0, 1.0)
        use = mask & finite[:, None]
        result[camera_a] = np.where(use, 1.0 - transition, result[camera_a])
        result[camera_b] = np.where(use, transition, result[camera_b])

    # footprint hard mask + renormalise
    result *= valid
    total = result.sum(axis=0)
    positive = total > 1e-12
    result = np.divide(result, np.maximum(total, 1e-12)[None],
                       out=np.zeros_like(result), where=positive[None])
    stats["uncovered_pixels"] = int(np.count_nonzero(~positive & (count > 0)))
    stats["sum_error_pixels"] = int(np.count_nonzero(np.abs(total[positive] - 1.0) > 1e-5))
    stats["sum_error_max"] = float(np.abs(result.sum(axis=0) - 1.0)[positive].max()) \
        if positive.any() else 0.0
    weights = [np.ascontiguousarray(result[c], np.float32) for c in range(4)]
    return weights, stats


def ramp_truncation_report(strict: np.ndarray, paths: np.ndarray,
                           width_px: float) -> Dict[str, Any]:
    """How much of the wide low-band ramp falls outside the |V|==2 footprint.

    ``transition = clip((x - (path - w/2)) / w)``.  Inside the pair footprint one
    of the two cameras can run out of valid pixels before ``t`` reaches 0 or 1,
    which leaves a weight jump at that footprint edge (a residual thin step).

    The footprint is measured as the *contiguous* run of |V|==2 pixels that
    contains the seam path (the run is circular, so pairs near x=0 are handled).
    Reported ``edge_weight_jump`` is the camera-b weight still alive where the
    footprint ends, i.e. the size of the weight discontinuity there.
    """
    valid = np.asarray(strict, bool)
    count = valid.sum(axis=0)
    height, width = count.shape
    pair_index = np.full((height, width), -1, np.int16)
    for index, (a, b) in enumerate(SEAM_PAIRS):
        pair_index[valid[a] & valid[b] & (count == 2)] = index
    half = 0.5 * float(width_px)
    per_pair: Dict[int, Dict[str, Any]] = {}
    total_rows = 0
    trunc_rows = 0
    jumps: List[float] = []
    gaps: List[float] = []
    offs = np.arange(-width, width + 1)
    for index, _pair in enumerate(SEAM_PAIRS):
        rows_here = 0
        fw: List[int] = []
        for r in range(height):
            row = pair_index[r]
            if not (row == index).any():
                continue
            path = float(paths[r, index])
            if not np.isfinite(path):
                continue
            rows_here += 1
            c = int(round(path)) % width
            cols = (c + offs) % width
            ok = row[cols] == index
            if not ok[width]:
                continue
            # contiguous circular run around the seam path
            left = width
            while left > 0 and ok[left - 1]:
                left -= 1
            right = width
            while right < ok.size - 1 and ok[right + 1]:
                right += 1
            lo = float(cols[left])
            hi = float(cols[right])
            left_dist = (path - lo) % width
            right_dist = (hi - path) % width
            if left_dist > width / 2.0:  # run ended immediately on the left
                left_dist = 0.0
            if right_dist > width / 2.0:
                right_dist = 0.0
            fw.append(int(right - left + 1))
            need_l = half - left_dist
            need_r = half - right_dist
            if need_l > 0.5 or need_r > 0.5:
                trunc_rows += 1
                gaps.append(max(0.0, need_l) + max(0.0, need_r))
                t_lo = float(np.clip((lo - (path - half)) / float(width_px), 0.0, 1.0))
                t_hi = float(np.clip((hi - (path - half)) / float(width_px), 0.0, 1.0))
                jumps.append(max(t_lo, 1.0 - t_hi))
        total_rows += rows_here
        per_pair[int(index)] = {
            "rows": int(rows_here),
            "footprint_px_median": float(np.median(fw)) if fw else float("nan"),
        }
    te = np.asarray(jumps, np.float64) if jumps else np.zeros(0)
    gp = np.asarray(gaps, np.float64) if gaps else np.zeros(0)
    return {
        "width_px": float(width_px),
        "pairs": per_pair,
        "rows_total": int(total_rows),
        "rows_truncated": int(trunc_rows),
        "truncated_frac": float(trunc_rows) / float(total_rows) if total_rows else 0.0,
        "truncated_px_median": float(np.median(gp)) if gp.size else 0.0,
        "truncated_px_max": float(gp.max()) if gp.size else 0.0,
        "edge_weight_jump_p95": float(np.percentile(te, 95)) if te.size else 0.0,
        "edge_weight_jump_mean": float(te.mean()) if te.size else 0.0,
        "edge_weight_jump_max": float(te.max()) if te.size else 0.0,
    }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def strict_valid(run, theta: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-camera strict map validity *including* the fisheye fold-back margin.

    Mirrors :func:`metrics.build_context`: a direction beyond the fold radius is
    ambiguous, so it is dropped.  This is the mask the shipped weight synthesis
    used -- with it :func:`pair_transition_weights` reproduces the weight.bin of
    the N=16 and N=32 runs bit-exactly.
    """
    out = _m.strict_map_valid(run)
    if theta is None:
        focal = run.W / (2.0 * math.pi)
        theta, _ = _m.theta_field(run.calibs, run.W, run.H, focal)
    for k in range(min(len(run.calibs), out.shape[0])):
        fold = (run.calibs[k] or {}).get("fold_radius")
        if fold is not None and np.isfinite(float(fold)):
            out[k] &= theta[k] <= (math.degrees(float(fold)) - 0.05)
    return out


def crop_roi(frames: Sequence[np.ndarray], roi: Sequence[Sequence[int]]) -> List[np.ndarray]:
    out = []
    for k, frame in enumerate(frames):
        x, y, w, h = (int(v) for v in roi[k])
        frame = np.asarray(frame)
        if frame.shape[0] == h and frame.shape[1] == w:
            out.append(frame)
        else:
            out.append(np.ascontiguousarray(frame[y:y + h, x:x + w]))
    return out


def _maps(run) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [(run.mapx[k], run.mapy[k]) for k in range(len(run.mapx))]


def camera_panoramas(frames_bgr: Sequence[np.ndarray], run,
                     gains: Any = None) -> List[np.ndarray]:
    """One full-resolution, gain-applied panorama per camera (float32 BGR)."""
    maps = _maps(run)
    one_hot = []
    valid = _m.strict_map_valid(run)
    for k in range(len(frames_bgr)):
        one_hot.append(valid[k].astype(np.float32))
    out = []
    for k in range(len(frames_bgr)):
        weights = [np.zeros_like(one_hot[0], np.float32) for _ in frames_bgr]
        weights[k] = one_hot[k]
        out.append(_render.render(frames_bgr, maps, weights,
                                  gains=(run.gain if gains is None else gains),
                                  dtype=np.float32, normalize=False,
                                  vignettes=run.vignettes if hasattr(run, "vignettes") else None,
                                  fields=run.fields if hasattr(run, "fields") else None))
    return out


def hard_composite(frames_bgr: Sequence[np.ndarray], run, weights: Sequence[np.ndarray],
                   gains: Any = None) -> np.ndarray:
    return _render.render(frames_bgr, _maps(run), weights,
                          gains=(run.gain if gains is None else gains),
                          dtype=np.float32, normalize=True)


def _down4(img: np.ndarray, factor: int = 4) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, w // factor), max(1, h // factor)),
                      interpolation=cv2.INTER_AREA)


def _up4(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)


def low_band(camera_pano: np.ndarray, guide_gray_q: np.ndarray,
             low_width_px: float, guide: str = "guided",
             guided_eps: float = 25.0) -> np.ndarray:
    """Low band of one camera panorama, computed at 1/4 resolution.

    ``guide_gray_q`` is the 1/4-resolution grey of the hard-seam composite.
    ``low_width_px`` is expressed in *full-resolution* pixels: the filter radius
    at 1/4 resolution is ``low_width_px / 4``.
    """
    quarter = _down4(camera_pano)
    radius = max(1, int(round(float(low_width_px) / 4.0)))
    out = np.empty_like(quarter, dtype=np.float32)
    for channel in range(quarter.shape[2]):
        src = np.ascontiguousarray(quarter[:, :, channel], dtype=np.float32)
        if guide == "guided":
            filtered = cv2.ximgproc.guidedFilter(guide_gray_q, src, radius, guided_eps)
        elif guide == "gaussian":
            sigma = max(0.5, radius / 2.0)
            filtered = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                        borderType=cv2.BORDER_REFLECT101)
        else:
            raise ValueError("guide must be 'guided' or 'gaussian', got %r" % (guide,))
        out[:, :, channel] = filtered
    return _up4(out, camera_pano.shape[1], camera_pano.shape[0])


def weight_sum_errors(weights: Sequence[np.ndarray]) -> Tuple[float, float]:
    total = np.sum(np.stack([np.asarray(w, np.float32) for w in weights]), axis=0)
    return float(np.abs(total - 1.0).max()), float(np.abs(total - 1.0).mean())


def blend_2band(panos: Optional[Sequence[np.ndarray]], hard_pano: np.ndarray,
                w_hard: Sequence[np.ndarray], w_soft: Sequence[np.ndarray],
                low_width_px: float, guide: str = "guided",
                guided_eps: float = 25.0,
                guide_luma: Optional[np.ndarray] = None) -> np.ndarray:
    """Core 2-band composite.

        out = hard + sum_k (w_soft(k) - w_hard(k)) * L_k
            = sum_k w_hard(k) H_k + sum_k w_soft(k) L_k

    ``panos`` are full-resolution per-camera BGR float32 images (gain already
    applied, 0..255); pass ``None`` to get the hard composite back (used for the
    weight self-checks).  ``hard_pano`` must be ``sum_k w_hard(k) * panos[k]``.
    """
    hard = np.asarray(hard_pano, np.float32)
    accum = hard.copy()
    if panos is None:
        return accum
    luma = _m.luma_bgr(hard) if guide_luma is None else np.asarray(guide_luma, np.float32)
    guide_gray_q = _down4(luma)
    for k in range(len(panos)):
        delta = np.asarray(w_soft[k], np.float32) - np.asarray(w_hard[k], np.float32)
        if not np.any(delta):
            continue
        band = low_band(np.asarray(panos[k], np.float32), guide_gray_q,
                        low_width_px, guide, guided_eps)
        accum += delta[..., None] * band
        del band
    return accum


def render_2band(frames: Sequence[np.ndarray], run_dir: str,
                 low_width_px: float, base_feather: int,
                 guide: str = "guided",
                 guided_eps: float = 25.0,
                 geom_run_dir: Optional[str] = None,
                 seam_paths: Optional[np.ndarray] = None,
                 compute_layers: bool = True) -> Dict[str, Any]:
    """Render one 2-band panorama.

    Parameters
    ----------
    frames:
        One full-resolution BGR frame per camera (ROI is applied here with the
        run's own ``roi``).
    run_dir:
        Run providing LUT maps, gain and calibration (e.g. the N=32 baseline).
    low_width_px:
        Width of the linear ramp used for the low band, in pixels (150 / 300).
    base_feather:
        Hard-seam feather N (16 / 32) used for the high band.
    guide:
        ``'guided'`` (cv2.ximgproc.guidedFilter) or ``'gaussian'``.
    geom_run_dir:
        Run whose ramp8 weights seed the degenerate pixels of the weight
        synthesis (default ``20261204-1405_geom_v1`` under the run's parent).
    seam_paths:
        Optional ``[H,4]`` seam lines in SEAM_PAIRS order; default is the run's
        own ``seam_paths.npy`` (metrics order -> rolled here).

    Returns
    -------
    dict with ``pano`` (float32 BGR 0..255, not clipped),
    ``pano_u8`` (clipped uint8), ``w_hard``, ``w_soft``, ``hard_pano``,
    ``guide_gray_q`` and ``diag``.
    """
    run = _m.load_run(run_dir)
    W, H = int(run.W), int(run.H)
    focal = W / (2.0 * math.pi)
    theta, _ = _m.theta_field(run.calibs, W, H, focal)
    strict = strict_valid(run, theta)
    seams = _m.compute_seams(run.calibs, W, H, focal)
    if seam_paths is None:
        if run.seam_paths is None:
            raise ValueError("run has no seam_paths.npy and none was supplied")
        seam_paths = to_pair_order(run.seam_paths)
    seams.xeq = np.mod(np.asarray(seam_paths, np.float32), float(W))
    paths = np.asarray(seam_paths, np.float32)
    x_eq = seams.xeq
    if geom_run_dir is None:
        geom_run_dir = str(_resolve_geom_run(run_dir))
    base = _m.load_run(geom_run_dir).rawW

    w_hard, diag_hard = pair_transition_weights(base, paths, strict, theta, x_eq,
                                                float(base_feather))
    w_soft, diag_soft = pair_transition_weights(base, paths, strict, theta, x_eq,
                                                2.0 * float(low_width_px))

    cropped = crop_roi(frames, run.roi)
    hard = hard_composite(cropped, run, w_hard)
    pans = camera_panoramas(cropped, run) if compute_layers else None
    out = blend_2band(pans, hard, w_hard, w_soft, low_width_px, guide, guided_eps,
                      guide_luma=_m.luma_bgr(hard))

    e_hard, m_hard = weight_sum_errors(w_hard)
    e_soft, m_soft = weight_sum_errors(w_soft)
    coverage = np.sum(np.stack([np.asarray(w, np.float32) for w in w_soft]), axis=0)
    uncovered = int(np.count_nonzero(coverage <= 1e-6))
    diag = {
        "run_dir": run_dir,
        "geom_run_dir": geom_run_dir,
        "low_width_px": float(low_width_px),
        "base_feather": int(base_feather),
        "guide": guide,
        "guided_eps": float(guided_eps),
        "guided_radius_q": int(max(1, int(round(float(low_width_px) / 4.0)))),
        "w_hard_sum_err_max": e_hard,
        "w_hard_sum_err_mean": m_hard,
        "w_soft_sum_err_max": e_soft,
        "w_soft_sum_err_mean": m_soft,
        "nan_pixels": int(np.count_nonzero(~np.isfinite(out))),
        "uncovered_pixels": uncovered,
        "soft_truncation": ramp_truncation_report(strict, paths, 2.0 * float(low_width_px)),
        "hard_synth": {k: v for k, v in diag_hard.items() if k != "pair_pixels"},
        "soft_synth": {k: v for k, v in diag_soft.items() if k != "pair_pixels"},
    }
    return {"pano": out, "pano_u8": np.clip(np.rint(out), 0, 255).astype(np.uint8),
            "w_hard": w_hard, "w_soft": w_soft, "hard_pano": hard,
            "paths": paths, "strict": strict, "theta": theta,
            "diag": diag}


def _resolve_geom_run(run_dir: str):
    import os
    parent = os.path.dirname(os.path.abspath(run_dir))
    candidate = os.path.join(parent, "20261204-1405_geom_v1")
    if os.path.isdir(candidate):
        return candidate
    return run_dir
