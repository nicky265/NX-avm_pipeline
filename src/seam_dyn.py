"""Dynamic (per-frame) seam placement and hard-seam weight synthesis.

Offline prototype support for "dynamic seam + object avoidance" (plan B, stage
1).  Nothing here is imported by the runtime build; the shipped runs are
untouched.

Conventions
-----------
The delivered run ``20261204-2200_alt1n16_v1`` stores ``seam_paths.npy``
columns in *cyclic ascending-azimuth* order ``((0,3),(3,2),(2,1),(1,0))``
(the same order ``metrics.compute_seams`` produces), while the current
``common.SEAM_PAIRS`` uses ``((1,0),(0,3),(3,2),(2,1))``.  Every helper in
this module therefore takes/returns paths in the **cyclic** order, and
``geom_eqi_cyclic`` re-indexes ``geom.seam_eq_locus_all`` output.

Weight synthesis replicates the delivered run's hard-seam rule exactly
(verified bit-identical on cameras 0/1, 2e-5 of pixels on 2/3):
``|V|=1`` one-hot, ``|V|>=3`` one-hot at the smallest-angle camera, and
``|V|=2`` hard cut at the seam path with a linear feather of width ``N``.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from common import CAMERA_COUNT, PANORAMA_HEIGHT, PANORAMA_WIDTH
from energy import ed_term, normalize_term
from seam import solve_seam

#: Cyclic panorama seam order used by the delivered run / metrics.
CYCLIC_PAIRS: tuple[tuple[int, int], ...] = ((0, 3), (3, 2), (2, 1), (1, 0))
#: ``geom.seam_eq_locus_all`` returns ``common.SEAM_PAIRS`` order; permute it.
_GEOM_PERM: tuple[int, ...] = (1, 2, 3, 0)

ENERGY_WEIGHTS = (0.4, 0.4, 0.2)


def geom_eq_to_cyclic(x_eq_geom: np.ndarray) -> np.ndarray:
    """Re-index ``(H, 4)`` equal-weight loci from SEAM_PAIRS to cyclic order."""
    return np.asarray(x_eq_geom, dtype=np.float32)[:, list(_GEOM_PERM)]


def load_maps_half(run_dir: str, scale: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load the delivered LUTs and return per-camera maps scaled by ``1/scale``.

    Output pixel grids scale exactly: a panorama rendered at ``W/scale`` with
    the same 360 deg FOV samples source coordinates ``map/scale`` of a source
    frame downsampled by ``scale``.
    """
    from lutio import read_lut

    maps = []
    for camera in range(CAMERA_COUNT):
        map_x, map_y, _header, _raw = read_lut(f"{run_dir}/camera_{camera}/lut.bin")
        maps.append(
            (
                np.ascontiguousarray(map_x / float(scale), dtype=np.float32),
                np.ascontiguousarray(map_y / float(scale), dtype=np.float32),
            )
        )
    return maps


def sample_panorama(
    frame_bgr: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    out_hw: tuple[int, int],
) -> np.ndarray:
    """Bilinear sample one camera panorama at reduced resolution."""
    src = np.asarray(frame_bgr)
    height, width = out_hw
    if src.shape[:2] != (height, width):
        src = cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)
    out = cv2.remap(
        src.astype(np.float32, copy=False),
        np.asarray(map_x, np.float32),
        np.asarray(map_y, np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return out


def gray_bgr(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, np.float32)
    if array.ndim == 2:
        return array
    return (0.114 * array[..., 0] + 0.587 * array[..., 1] + 0.299 * array[..., 2]).astype(
        np.float32, copy=False
    )


def object_mask(
    current_gray: np.ndarray,
    previous_gray: np.ndarray | None,
    band: np.ndarray,
    percentile: float = 90.0,
    dilate_iterations: int = 2,
    floor: float = 6.0,
) -> np.ndarray:
    """Motion/near-object mask from the frame difference (spec B1).

    ``|I_t - I_{t-1}|`` on the 1/8 grey panorama, threshold at
    ``max(p90, floor)`` of the differences inside the overlap band, then two
    3x3 dilations.
    """
    if previous_gray is None:
        return np.zeros(current_gray.shape, dtype=bool)
    diff = np.abs(
        np.asarray(current_gray, np.float32) - np.asarray(previous_gray, np.float32)
    )
    values = diff[band] if band.any() else diff.reshape(-1)
    threshold = float(np.percentile(values, percentile))
    # A pure p90 threshold sits on the sensor/compression noise floor on a
    # still scene (~0.4 gray levels here) and turns two dilations into a mask
    # covering most of the frame.  Floor the threshold at a visible-contrast
    # level so a still frame yields an empty mask.
    mask = diff >= max(threshold, float(floor))
    if dilate_iterations > 0:
        mask = cv2.dilate(
            mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=dilate_iterations
        ).astype(bool)
    return mask


def energy_at_scale(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    ed_field: np.ndarray | None,
    obj_mask: np.ndarray,
    w_obj: float,
    weights: Sequence[float] = ENERGY_WEIGHTS,
) -> dict[str, np.ndarray]:
    """Ec/Eg/Ed on the 1/8 grid plus the object term, combined like spec §B1."""
    gx_a = cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    ec = np.abs(gray_a - gray_b).astype(np.float32)
    eg = ((gx_a - gx_b) ** 2 + (gy_a - gy_b) ** 2).astype(np.float32)
    ed = (
        np.asarray(ed_field, np.float32)
        if ed_field is not None
        else np.zeros_like(ec, dtype=np.float32)
    )
    w = np.asarray(weights, np.float64)
    combined = (
        w[0] * normalize_term(ec)
        + w[1] * normalize_term(eg)
        + w[2] * normalize_term(ed)
    ).astype(np.float32)
    if w_obj > 0.0:
        combined = combined + float(w_obj) * np.asarray(obj_mask, np.float32)
    return {
        "Ec": ec,
        "Eg": eg,
        "Ed": ed,
        "E": combined.astype(np.float32),
        "Eobj": np.asarray(obj_mask, np.float32),
    }


def upsample_field(field: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    height, width = out_hw
    if field.shape[:2] == (height, width):
        return np.asarray(field, np.float32)
    return cv2.resize(
        np.asarray(field, np.float32), (width, height), interpolation=cv2.INTER_LINEAR
    )


def path_energy(energy: np.ndarray, path: np.ndarray, half_window: int = 4) -> float:
    """Mean energy under a seam path (columns within +-half_window)."""
    height, width = energy.shape
    total, count = 0.0, 0
    for row in range(height):
        xs = path[row]
        if not np.isfinite(xs):
            continue
        center = int(round(float(xs)))
        columns = np.arange(center - half_window, center + half_window + 1) % width
        total += float(np.mean(energy[row, columns]))
        count += 1
    return total / count if count else float("nan")


def solve_paths(
    energies: Sequence[np.ndarray],
    band: np.ndarray,
    xeq: np.ndarray,
    previous: np.ndarray | None = None,
    max_step: float = 4.0,
    feather: int = 16,
    lam: float = 0.05,
    kappa: float = 0.05,
    corridor: int = 96,
) -> np.ndarray:
    """Per-frame DP with the static solution's constraints plus a temporal clamp.

    ``energies`` are full-resolution cost maps in cyclic seam order.  The
    returned ``(H, 4)`` path is clamped to ``previous +- max_step`` row by row
    (the DP's own hard corridor is applied first), which suppresses the
    frame-to-frame jitter a purely per-frame optimum shows.
    """
    paths, _diag = solve_seam(
        list(energies),
        np.asarray(band, bool),
        np.asarray(xeq, np.float32),
        N=int(feather),
        lam=float(lam),
        kappa=float(kappa),
        corridor=int(corridor),
        return_diag=True,
    )
    paths = np.asarray(paths, np.float32)
    if paths.ndim == 1:
        paths = paths[:, None]
    if previous is not None:
        prev = np.asarray(previous, np.float32)
        finite = np.isfinite(paths) & np.isfinite(prev)
        paths = np.where(
            finite,
            np.clip(paths, prev - max_step, prev + max_step),
            paths,
        )
    return paths


def synth_weights_hard(
    base_weights: Sequence[np.ndarray],
    paths: np.ndarray,
    theta_fields: Sequence[np.ndarray],
    feather: int = 16,
) -> list[np.ndarray]:
    """Delivered-run hard-seam blend weights for an arbitrary path set.

    Same rule as the shipped ``weight.bin``: one-hot where a single camera is
    valid, one-hot at the smallest-angle camera where three or more are valid,
    and for the two-camera overlap a hard cut at the seam path with a linear
    ``feather``-wide crossfade.
    """
    base = [np.asarray(weight, np.float32) for weight in base_weights]
    if len(base) != CAMERA_COUNT:
        raise ValueError("base_weights must contain four cameras")
    height, width = base[0].shape
    path_array = np.asarray(paths, np.float32)
    if path_array.ndim == 1:
        path_array = path_array[:, None]
    valid = [weight > 0.0 for weight in base]
    valid_stack = np.stack(valid)
    valid_count = valid_stack.sum(axis=0)
    result = np.zeros((CAMERA_COUNT, height, width), np.float32)
    total = np.stack(base).sum(axis=0)
    np.divide(np.stack(base), total, out=result, where=total > 1e-12)

    angles = np.stack(
        [np.where(valid[k], np.asarray(theta_fields[k], np.float32), np.inf)
         for k in range(CAMERA_COUNT)]
    )
    chosen = np.argmin(angles, axis=0)
    for camera in range(CAMERA_COUNT):
        selected = (valid_count == 1) & valid[camera]
        result[:, selected] = 0.0
        result[camera][selected] = 1.0
    many = valid_count >= 3
    for camera in range(CAMERA_COUNT):
        selected = many & (chosen == camera)
        result[:, selected] = 0.0
        result[camera][selected] = 1.0

    columns = np.arange(width, dtype=np.float32)
    half = feather / 2.0
    two = valid_count == 2
    for seam_index, (camera_a, camera_b) in enumerate(CYCLIC_PAIRS):
        if seam_index >= path_array.shape[1]:
            break
        pair_valid = valid[camera_a] & valid[camera_b] & two
        for row in np.flatnonzero(pair_valid.any(axis=1)):
            xs = float(path_array[row, seam_index])
            if not np.isfinite(xs):
                continue
            left, right = xs - half, xs + half
            local = pair_valid[row]
            left_sel = local & (columns <= left)
            right_sel = local & (columns > right)
            if left_sel.any():
                result[:, row, left_sel] = 0.0
                result[camera_a][row, left_sel] = 1.0
            if right_sel.any():
                result[:, row, right_sel] = 0.0
                result[camera_b][row, right_sel] = 1.0
            inside = local & (columns > left) & (columns <= right)
            if inside.any():
                t = np.clip((columns[inside] - left) / float(feather), 0.0, 1.0)
                result[camera_a][row, inside] = 1.0 - t
                result[camera_b][row, inside] = t
    return [
        np.ascontiguousarray(result[camera], dtype=np.float32)
        for camera in range(CAMERA_COUNT)
    ]


def object_hit_rows(mask: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Per ``(row, seam)`` flag: does the seam centre fall inside the mask."""
    height, width = mask.shape
    hits = np.zeros(paths.shape, dtype=bool)
    for seam_index in range(paths.shape[1]):
        for row in range(height):
            xs = paths[row, seam_index]
            if not np.isfinite(xs):
                continue
            hits[row, seam_index] = bool(mask[row, int(round(float(xs))) % width])
    return hits


def seam_content_metric(
    panorama: np.ndarray,
    paths: np.ndarray,
    mask: np.ndarray | Sequence[np.ndarray],
    half_window: int = 8,
    outer_window: int = 24,
) -> dict[str, Any]:
    """Seam-content discontinuity, split by object-mask rows.

    For every valid seam row ``r`` with centre ``xc`` on the *rendered*
    panorama ``Y``:

    * ``jump = |Y[r, xc-1] - Y[r, xc]|`` (the visible knife edge);
    * ``dI8 = p95 over k=1..8 of |Y[r, xc-k] - Y[r, xc+k-1]|`` (fold
      discontinuity across the line, symmetric offsets);
    * ``grad_ratio = mean|dY/dx| inside +-8 px / mean|dY/dx| in the
      +-9..+-24 px annulus`` (extra high-frequency energy created by the seam).

    Rows are bucketed by whether the seam centre lies inside the dilated
    motion/near-object mask.  The returned dict has ``in``/``out`` buckets plus
    the pooled values and the in-mask row fraction.
    """
    from metrics import luma_bgr, reliable

    y = luma_bgr(panorama)
    rel = reliable(panorama)
    masks = list(mask) if isinstance(mask, (list, tuple)) else None
    height, width = y.shape
    buckets = {"in": {"jump": [], "dI8": [], "grad": []},
               "out": {"jump": [], "dI8": [], "grad": []}}
    rows_in = rows_out = 0
    for seam_index in range(paths.shape[1]):
        for row in range(height):
            xs = paths[row, seam_index]
            if not np.isfinite(xs):
                continue
            xc = int(round(float(xs))) % width
            columns = (xc + np.arange(-outer_window, outer_window)) % width
            if not rel[row, columns].all():
                continue
            span = y[row, columns].astype(np.float64)
            jump = abs(float(span[outer_window - 1] - span[outer_window]))
            offsets = np.arange(1, half_window + 1)
            left = y[row, (xc - offsets) % width]
            right = y[row, (xc + offsets - 1) % width]
            d_i8 = float(np.percentile(np.abs(left - right), 95))
            grad = np.abs(np.diff(span))
            inner = np.mean(grad[outer_window - half_window: outer_window + half_window])
            outer_mask = np.ones(grad.size, bool)
            outer_mask[outer_window - half_window: outer_window + half_window] = False
            outer = np.mean(grad[outer_mask]) if outer_mask.any() else np.nan
            ratio = float(inner / outer) if outer and outer > 1e-6 else np.nan
            m = masks[seam_index] if masks is not None else mask
            inside = bool(m[row, xc])
            key = "in" if inside else "out"
            buckets[key]["jump"].append(jump)
            buckets[key]["dI8"].append(d_i8)
            buckets[key]["grad"].append(ratio)
            if inside:
                rows_in += 1
            else:
                rows_out += 1
    out: dict[str, Any] = {}
    for key, values in buckets.items():
        out[key] = {
            "rows": len(values["jump"]),
            "jump_p50": _pct(values["jump"], 50),
            "jump_p95": _pct(values["jump"], 95),
            "dI8_p95": _pct(values["dI8"], 95),
            "grad_ratio_p50": _pct([v for v in values["grad"] if np.isfinite(v)], 50),
            "grad_ratio_p95": _pct([v for v in values["grad"] if np.isfinite(v)], 95),
        }
    total = rows_in + rows_out
    out.update(
        {
            "rows": total,
            "in_frac": rows_in / total if total else float("nan"),
            "jump_p95": _pct(buckets["in"]["jump"] + buckets["out"]["jump"], 95),
            "dI8_p95": _pct(buckets["in"]["dI8"] + buckets["out"]["dI8"], 95),
        }
    )
    return out


def _pct(values: Iterable[float], q: float) -> float:
    array = np.asarray([v for v in values if np.isfinite(v)], np.float64)
    return float(np.percentile(array, q)) if array.size else float("nan")
