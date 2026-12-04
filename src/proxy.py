"""Proxy-surface (single-depth bowl) reprojection, experiment G3a.

Why
---
``geom._project`` transforms a panorama direction into each camera with the
rotation only::

    p_cam = R_cw.T @ d

That treats all four cameras as if their optical centres were at the same
point (the panorama virtual centre).  ``T_cw`` is never used.  Far-field
content is unaffected, but ground and other near-field content is shifted by
roughly ``|C_a - C_b| / rho`` between neighbouring cameras, which is the
cross-seam misalignment seen in the delivered panoramas.

This module adds an optional **proxy surface**: a point is placed on a
single-parameter bowl at the panorama virtual centre, ``P = rho(phi) * d``
(world metres), and each camera projects it with its own centre ``C_k``::

    p_cam = R_cw.T @ (P - C_k),   C_k = T_cw (extrinsics units, mm) / 1000

The fisheye projection and the validity predicate are copied verbatim from
``geom._project`` so that ``h = None`` (rho = infinity everywhere) is
bit-for-bit the shipped ``geom`` mapping.

Bowl
----
``rho(phi) = h / sin(phi)`` for ``phi > 0``, i.e. exactly the horizontal plane
at ``P_y = h``: every point on that plane lands on the same 3-D point for all
four cameras, so the ground plane is seam-consistent by construction.  For
``phi <= 0`` (the upper half of the panorama) ``rho = inf`` and the baseline
rotation-only mapping is kept, so that half is unchanged.

Sign convention (see ``avm_pipeline/output/20261204-2020_proxy_v1/..._report.md``)
------------------------------------------------------------------------------
``geom`` builds the direction with ``+y`` pointing **down** (image-style y),
so ``sin(phi) = +1`` at the bottom row of the panorama (the floor).  The task
specification writes the floor as ``phi < 0`` in the usual y-up convention;
this module keeps ``geom``'s y-down convention, so bowl rows are ``phi > 0``
(``row >= H/2``) and ``phi < 0`` means the ceiling half that is left alone.

The point at infinity is not representable, so for ``phi <= 0`` the code path
is literally the baseline rotation-only transform.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "PROXY_MODES",
    "proxy_rho",
    "build_maps_proxy",
    "theta_field_proxy",
    "verify_extrinsics",
]

PROXY_MODES = ("bowl", "sphere")
_EPS = 1e-12


# --------------------------------------------------------------------------
# helpers copied from geom.py (kept local so this module is self-contained
# and cannot drift silently when geom.py changes)
# --------------------------------------------------------------------------
def _as_1d(value: Any, count: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if count is not None and array.size != count:
        raise ValueError(f"expected {count} values, got {array.size}")
    return array


def _as_2d(value: Any, rows: int, cols: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (rows, cols):
        raise ValueError(f"expected shape {(rows, cols)}, got {array.shape}")
    return array


def _circle_center(intr: dict[str, Any]) -> tuple[float, float]:
    array = _as_1d(intr.get("circle_center", (0.0, 0.0)), 2)
    return float(array[0]), float(array[1])


def _intr_size(intr: dict[str, Any]) -> tuple[int, int]:
    width = int(intr.get("image_width", intr.get("width", 0)))
    height = int(intr.get("image_height", intr.get("height", 0)))
    if width <= 0 or height <= 0:
        raise ValueError("intrinsics need positive image_width/image_height")
    return width, height


def _distortion_poly(theta: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """``theta * (1 + k1 t + k2 t^2 + k3 t^3 + k4 t^4)`` with ``t=theta^2``."""
    t = theta * theta
    poly = np.full_like(t, coeffs[-1])
    for coefficient in coeffs[-2::-1]:
        poly = poly * t + coefficient
    poly = poly * t + 1.0
    return theta * poly


def fold_angle(intr: dict[str, Any]) -> float:
    """First field angle at which the fisheye model is non-monotone (geom.py)."""
    distortion = _as_1d(intr.get("D", (0.0, 0.0, 0.0, 0.0)), 4)
    polynomial = np.array(
        [9.0 * distortion[3], 7.0 * distortion[2], 5.0 * distortion[1], 3.0 * distortion[0], 1.0],
        dtype=np.float64,
    )
    roots = np.roots(polynomial)
    positive = [
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-9 and root.real > 1e-12
    ]
    theta_peak = math.sqrt(min(positive)) if positive else math.pi
    theta_peak = min(theta_peak, math.pi)
    fold_radius = float(intr.get("fold_radius", 0.0) or 0.0)
    if fold_radius <= 0.0:
        return theta_peak
    at_peak = float(_distortion_poly(np.array([theta_peak]), distortion)[0])
    if at_peak <= fold_radius + 1e-10:
        return theta_peak
    low, high = 0.0, theta_peak
    for _ in range(80):
        middle = 0.5 * (low + high)
        value = float(_distortion_poly(np.array([middle]), distortion)[0]) - fold_radius
        if value < 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# --------------------------------------------------------------------------
# proxy surface
# --------------------------------------------------------------------------
def proxy_rho(
    phi: np.ndarray | float,
    h: float | None,
    mode: str = "bowl",
    rho_const: float | None = None,
) -> np.ndarray:
    """Distance from the panorama centre to the proxy surface along ``phi``.

    ``phi`` is in radians in the ``geom`` frame (``+y`` down).  Returns
    ``inf`` for ``phi <= 0`` (upper half, untouched) and for ``h is None``
    (baseline).  ``h`` is the proxy plane height in metres below the virtual
    centre; for the shipped rig the cameras sit at ``y ~ 0`` and the floor is
    about 1.2 m below them, so ``h`` should be of that order.
    """
    if mode not in PROXY_MODES:
        raise ValueError(f"unknown proxy mode {mode!r}")
    phi = np.asarray(phi, dtype=np.float64)
    sin_phi = np.sin(phi)
    rho = np.full(phi.shape, np.inf)
    floor = sin_phi > _EPS
    if mode == "sphere":
        if rho_const is None or not np.isfinite(rho_const) or rho_const <= 0.0:
            raise ValueError("sphere mode needs a positive finite rho_const")
        rho[floor] = rho_const
        return rho
    if h is None:
        return rho
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("h must be a positive finite number of metres")
    rho[floor] = h / sin_phi[floor]
    return rho


def _project_proxy(
    intr: dict[str, Any],
    extr: dict[str, Any],
    width: int,
    height: int,
    fov_h_deg: float,
    chunk_rows: int,
    want_maps: bool,
    h: float | None,
    want_rho: bool,
    mode: str = "bowl",
    rho_const: float | None = None,
) -> dict[str, np.ndarray]:
    """Copy of ``geom._project`` with the optional ``T_cw`` term.

    ``h is None`` reproduces ``geom._project`` bit for bit (same arithmetic
    order on the same float64 arrays).
    """
    focal = width / math.radians(fov_h_deg)
    k = _as_2d(intr["K"], 3, 3)
    distortion = _as_1d(intr.get("D", (0.0, 0.0, 0.0, 0.0)), 4)
    rotation = _as_2d(extr["R_cw"], 3, 3)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    center_x, center_y = _circle_center(intr)
    circle_radius = float(intr.get("circle_radius", 0.0) or 0.0)
    fold_radius = float(intr.get("fold_radius", 0.0) or 0.0)
    theta_cap = fold_angle(intr)
    src_width, src_height = _intr_size(intr)

    translation = None
    if h is not None or rho_const is not None:
        translation = _as_1d(extr["T_cw"], 3) / 1000.0

    theta = (np.arange(width, dtype=np.float64) + 0.5 - width / 2.0) / focal
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    map_x = np.full((height, width), -1.0, dtype=np.float32) if want_maps else None
    map_y = np.full((height, width), -1.0, dtype=np.float32) if want_maps else None
    theta_d_out = np.full((height, width), np.nan, dtype=np.float32)
    theta_c_out = np.full((height, width), np.nan, dtype=np.float32)
    valid_out = np.zeros((height, width), dtype=bool)
    rho_out = np.full((height, width), np.inf, dtype=np.float32) if want_rho else None

    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        rows = np.arange(row_start, row_stop, dtype=np.float64) + 0.5
        y_n = (rows - height / 2.0) / focal
        cos_phi = 1.0 / np.sqrt(1.0 + y_n * y_n)
        sin_phi = y_n * cos_phi

        direction = np.empty((3, row_stop - row_start, width), dtype=np.float64)
        direction[0] = cos_phi[:, None] * sin_theta[None, :]
        direction[1] = sin_phi[:, None]
        direction[2] = cos_phi[:, None] * cos_theta[None, :]
        rot_cam = np.einsum("ij,jhw->ihw", rotation.T, direction, optimize=True)

        if translation is None:
            camera = rot_cam
            rho_rows = np.full(row_stop - row_start, np.inf)
        else:
            # phi of each chunk row; the bowl is defined for sin(phi) > 0.
            phi_rows = np.arctan2(sin_phi, cos_phi)
            rho_rows = proxy_rho(phi_rows, h, mode=mode, rho_const=rho_const)
            shift = rotation.T @ translation
            camera = rot_cam
            floor = np.isfinite(rho_rows)
            if floor.any():
                camera[:, floor, :] = (
                    rho_rows[floor][:, None] * rot_cam[:, floor, :]
                    - shift[:, None, None]
                )

        px = camera[0]
        py = camera[1]
        pz = camera[2]
        radius = np.hypot(px, py)
        theta_c = np.arctan2(radius, pz)
        theta_d = _distortion_poly(theta_c, distortion)

        safe_radius = np.where(radius > _EPS, radius, 1.0)
        u = fx * theta_d * px / safe_radius + cx
        v = fy * theta_d * py / safe_radius + cy
        u = np.where(radius > _EPS, u, cx)
        v = np.where(radius > _EPS, v, cy)

        valid = np.isfinite(theta_d) & (theta_c <= theta_cap + 1e-12)
        if fold_radius > 0.0:
            valid &= theta_d <= fold_radius
        valid &= (u >= 0.0) & (u < src_width) & (v >= 0.0) & (v < src_height)
        if circle_radius > 0.0:
            valid &= np.hypot(u - center_x, v - center_y) <= circle_radius

        valid_out[row_start:row_stop] = valid
        if want_maps:
            map_x[row_start:row_stop][valid] = u[valid]
            map_y[row_start:row_stop][valid] = v[valid]
        theta_d_out[row_start:row_stop] = np.where(valid, theta_d, np.nan)
        theta_c_out[row_start:row_stop] = np.where(valid, theta_c, np.nan)
        if want_rho:
            rho_out[row_start:row_stop] = np.broadcast_to(
                rho_rows[:, None], (row_stop - row_start, width)
            )
        del direction, rot_cam, camera, px, py, pz, radius, theta_c, theta_d, u, v, valid

    result = {
        "valid": valid_out,
        "theta_d": theta_d_out,
        "theta_c": theta_c_out,
    }
    if want_maps:
        result["mapx"] = map_x
        result["mapy"] = map_y
    if want_rho:
        result["rho"] = rho_out
    return result


def build_maps_proxy(
    intr: dict[str, Any],
    extr: dict[str, Any],
    W: int,
    H: int,
    h: float | None,
    fov_h_deg: float = 360.0,
    chunk_rows: int = 128,
    want_rho: bool = False,
    mode: str = "bowl",
    rho_const: float | None = None,
) -> dict[str, np.ndarray]:
    """Build the proxy remap tables for one camera.

    ``h is None`` gives the shipped baseline mapping.  Returns ``mapx``,
    ``mapy`` (``float32``, ``-1`` outside the valid footprint), ``valid``,
    ``theta_d`` (radians, NaN invalid) and optionally ``rho`` (metres,
    ``inf`` in the untouched upper half).
    """
    if mode not in PROXY_MODES:
        raise ValueError(f"unknown proxy mode {mode!r}")
    width, height = int(W), int(H)
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    return _project_proxy(
        intr, extr, width, height, fov_h_deg, chunk_rows, True, h, want_rho,
        mode=mode, rho_const=rho_const,
    )


def theta_field_proxy(
    intr: dict[str, Any],
    extr: dict[str, Any],
    W: int,
    H: int,
    h: float | None,
    fov_h_deg: float = 360.0,
    chunk_rows: int = 128,
    mode: str = "bowl",
    rho_const: float | None = None,
) -> np.ndarray:
    """Per-pixel angle to the camera optical axis (degrees) under the proxy."""
    if mode not in PROXY_MODES:
        raise ValueError(f"unknown proxy mode {mode!r}")
    projected = _project_proxy(
        intr, extr, W, H, fov_h_deg, chunk_rows, False, h, False,
        mode=mode, rho_const=rho_const,
    )
    return np.degrees(projected["theta_c"]).astype(np.float32, copy=False)


# --------------------------------------------------------------------------
# extrinsics convention check
# --------------------------------------------------------------------------
def verify_extrinsics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Check that ``T_cw`` is the camera centre in the world frame.

    Returns a JSON-serialisable dict with the numbers used in the report:
    ``|T|`` per camera, centroid, rectangle edge lengths, and the angle
    between each camera's optical axis azimuth and the outward radial
    direction.  The convention is rejected when ``T_cw`` points the other
    way (optical axes would then face the rig centre, i.e. ~180 deg off).
    """
    centers = [(_as_1d(record["extr"]["T_cw"], 3) / 1000.0) for record in records]
    axes = [_as_2d(record["extr"]["R_cw"], 3, 3)[:, 2] for record in records]
    lengths_mm = [float(np.linalg.norm(center) * 1000.0) for center in centers]
    centroid_mm = np.mean(np.asarray(centers), axis=0) * 1000.0

    def _edge(a: int, b: int) -> float:
        return float(np.linalg.norm(centers[a] - centers[b]) * 1000.0)

    edges_mm = {
        "0-1": _edge(0, 1),
        "2-3": _edge(2, 3),
        "1-2": _edge(1, 2),
        "3-0": _edge(3, 0),
        "0-2": _edge(0, 2),
        "1-3": _edge(1, 3),
    }
    horizontal = [float(np.hypot(center[0], center[2])) for center in centers]

    cameras = []
    for index, (center, axis) in enumerate(zip(centers, axes)):
        center_azimuth = math.degrees(math.atan2(center[0], center[2]))
        axis_azimuth = math.degrees(math.atan2(axis[0], axis[2]))
        outward = math.degrees(
            math.atan2(center[0], center[2])
        )
        # Signed difference between optical axis and the outward radial
        # direction (both measured in the world x/z plane).
        difference = (axis_azimuth - outward + 180.0) % 360.0 - 180.0
        # Also the difference to the *inward* radial direction, which is what
        # the wrong convention (C = -T) would produce.
        inward_difference = (axis_azimuth - (outward + 180.0) + 180.0) % 360.0 - 180.0
        cameras.append(
            {
                "camera": index,
                "t_mm": [round(float(value) * 1000.0, 4) for value in center],
                "t_norm_mm": round(lengths_mm[index], 3),
                "center_azimuth_deg": round(center_azimuth, 3),
                "axis_azimuth_deg": round(axis_azimuth, 3),
                "axis_vs_outward_deg": round(difference, 3),
                "axis_vs_inward_deg": round(inward_difference, 3),
                "axis_elevation_deg": round(
                    math.degrees(math.asin(float(np.clip(axis[1], -1.0, 1.0)))), 3
                ),
                "horizontal_offset_mm": round(horizontal[index] * 1000.0, 3),
            }
        )

    worst_outward = max(abs(camera["axis_vs_outward_deg"]) for camera in cameras)
    best_inward = min(abs(camera["axis_vs_inward_deg"]) for camera in cameras)
    verdict = (
        "T_cw is the camera centre in the world frame"
        if worst_outward < 45.0 and best_inward > 90.0
        else "T_cw convention NOT confirmed - stop and inspect"
    )
    return {
        "verdict": verdict,
        "t_norm_mm": [round(value, 3) for value in lengths_mm],
        "t_norm_mm_expected_range": [220.0, 230.0],
        "centroid_mm": [round(float(value), 4) for value in centroid_mm],
        "rectangle_edges_mm": {key: round(value, 3) for key, value in edges_mm.items()},
        "cameras": cameras,
    }
