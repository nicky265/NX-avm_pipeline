"""Cylindrical panorama geometry, faithful to ``hik-quad_gpu/src/lut.cpp``.

The public functions take a decoded calibration record:

``intr`` keys: ``K`` (3x3), ``D`` (4 fisheye coefficients), ``image_width``,
``image_height``, ``circle_center`` (cx, cy), ``circle_radius``,
``fold_radius``.
``extr`` keys: ``R_cw`` (3x3 camera-to-world rotation), ``T_cw`` (3,),
``camera``.

Directions are built in the panorama frame as
``(cos(phi) sin(theta), sin(phi), cos(phi) cos(theta))`` and transformed into
each camera with ``p_c = R_cw.T @ d``.  The fisheye projection is the
equidistant model with the four polynomial coefficients from OpenCV.

One deliberate difference from the current C++ ``insideImage`` predicate is
the extra ``theta_c <= theta_fold`` guard.  For directions behind a fisheye
lens the distortion polynomial folds back and can produce a finite radius
even though the ray is outside the physical field of view.  The shipped 2027
LUT rejects those samples; the guard recovers that rejection.  See
``fold_angle`` for how the fold angle is derived from the coefficients.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from common import (
    CAMERA_COUNT,
    PANORAMA_FOCAL,
    PANORAMA_HEIGHT,
    PANORAMA_WIDTH,
    SEAM_PAIRS,
    get_logger,
)

LOGGER = get_logger(__name__)

ArrayLike = Any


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
    value = intr.get("circle_center", (0.0, 0.0))
    array = _as_1d(value, 2)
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
    # Horner for ``1 + k1 t + k2 t^2 + k3 t^3 + k4 t^4``.
    poly = np.full_like(t, coeffs[-1])
    for coefficient in coeffs[-2::-1]:
        poly = poly * t + coefficient
    poly = poly * t + 1.0
    return theta * poly


def fold_angle(intr: dict[str, Any]) -> float:
    """Return the first field angle at which the fisheye model is non-monotone.

    The radial mapping is ``r(theta) = theta * P(theta^2)``.  Its derivative
    with respect to ``u = theta^2`` is a quartic polynomial:

    ``9 k4 u^4 + 7 k3 u^3 + 5 k2 u^2 + 3 k1 u + 1``.

    The smallest positive real root gives the peak angle ``theta_peak``.  If
    ``fold_radius`` is reached before that peak, the returned angle is the
    first rising-branch solution of ``r(theta) = fold_radius``; otherwise it is
    ``theta_peak``.  Rays at larger angles must not be sampled.

    The function is deterministic and scalar (a few microseconds).
    """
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


def _project(
    intr: dict[str, Any],
    extr: dict[str, Any],
    width: int,
    height: int,
    fov_h_deg: float,
    chunk_rows: int,
    want_maps: bool,
) -> dict[str, np.ndarray]:
    """Shared chunked projector used by all public geometry functions."""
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

    theta = (np.arange(width, dtype=np.float64) + 0.5 - width / 2.0) / focal
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    map_x = np.full((height, width), -1.0, dtype=np.float32) if want_maps else None
    map_y = np.full((height, width), -1.0, dtype=np.float32) if want_maps else None
    theta_d_out = np.full((height, width), np.nan, dtype=np.float32)
    theta_c_out = np.full((height, width), np.nan, dtype=np.float32)
    valid_out = np.zeros((height, width), dtype=bool)

    epsilon = 1e-12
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
        camera = np.einsum("ij,jhw->ihw", rotation.T, direction, optimize=True)

        px = camera[0]
        py = camera[1]
        pz = camera[2]
        radius = np.hypot(px, py)
        theta_c = np.arctan2(radius, pz)
        theta_d = _distortion_poly(theta_c, distortion)

        safe_radius = np.where(radius > epsilon, radius, 1.0)
        u = fx * theta_d * px / safe_radius + cx
        v = fy * theta_d * py / safe_radius + cy
        u = np.where(radius > epsilon, u, cx)
        v = np.where(radius > epsilon, v, cy)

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
        del direction, camera, px, py, pz, radius, theta_c, theta_d, u, v, valid

    result = {
        "valid": valid_out,
        "theta_d": theta_d_out,
        "theta_c": theta_c_out,
    }
    if want_maps:
        result["mapx"] = map_x
        result["mapy"] = map_y
    return result


def build_maps(
    intr: dict[str, Any],
    extr: dict[str, Any],
    W: int,
    H: int,
    fov_h_deg: float = 360.0,
    chunk_rows: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the cylindrical remap tables for one camera.

    Returns ``(mapx, mapy, valid_mask, theta_d)``.  ``mapx``/``mapy`` are
    ``float32`` and contain ``-1`` outside the valid source footprint;
    ``theta_d`` is the distorted fisheye radius in **radians** and is ``NaN``
    where invalid.
    """
    width, height = int(W), int(H)
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    projected = _project(intr, extr, width, height, fov_h_deg, chunk_rows, True)
    return projected["mapx"], projected["mapy"], projected["valid"], projected["theta_d"]


def theta_field(
    intr: dict[str, Any],
    extr: dict[str, Any],
    W: int,
    H: int,
    fov_h_deg: float = 360.0,
    chunk_rows: int = 128,
) -> np.ndarray:
    """Per-pixel angle to the camera optical axis, in **degrees**.

    Invalid samples (outside the image, outside the circle, behind the fold, or
    outside ``fold_radius``) are ``NaN``.
    """
    width, height = int(W), int(H)
    projected = _project(intr, extr, width, height, fov_h_deg, chunk_rows, False)
    return np.degrees(projected["theta_c"]).astype(np.float32, copy=False)


def _angle_wrap(angle: np.ndarray) -> np.ndarray:
    """Wrap radians to ``[-pi, pi)``."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _camera_azimuth(extr: dict[str, Any]) -> float:
    rotation = _as_2d(extr["R_cw"], 3, 3)
    forward = rotation[:, 2]
    return float(math.atan2(forward[0], forward[2]))


def _seam_pair(
    extr_a: dict[str, Any],
    extr_b: dict[str, Any],
    width: int,
    height: int,
    fov_h_deg: float = 360.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight locus of one camera pair (closed form, §1.3)."""
    focal = width / math.radians(fov_h_deg)
    rows = np.arange(height, dtype=np.float64) + 0.5
    phi = np.arctan((rows - height / 2.0) / focal)
    tan_phi = np.tan(phi)
    forward_a = _as_2d(extr_a["R_cw"], 3, 3)[:, 2]
    forward_b = _as_2d(extr_b["R_cw"], 3, 3)[:, 2]
    normal = forward_a - forward_b
    a_component, b_component = float(normal[0]), float(normal[2])
    radius = math.hypot(a_component, b_component)
    if radius < 1e-12:
        return (
            np.full(height, np.nan, dtype=np.float32),
            np.full(height, np.nan, dtype=np.float32),
        )
    psi = math.atan2(b_component, a_component)
    argument = -float(normal[1]) * tan_phi / radius
    real = np.abs(argument) <= 1.0
    theta_a = np.full(height, np.nan)
    theta_b = np.full(height, np.nan)
    theta_a[real] = np.arcsin(argument[real]) - psi
    theta_b[real] = np.pi - np.arcsin(argument[real]) - psi
    azimuth_a = _camera_azimuth(extr_a)
    azimuth_b = _camera_azimuth(extr_b)
    mean_azimuth = math.atan2(
        math.sin(azimuth_a) + math.sin(azimuth_b),
        math.cos(azimuth_a) + math.cos(azimuth_b),
    )
    delta_a = np.abs(_angle_wrap(theta_a - mean_azimuth))
    delta_b = np.abs(_angle_wrap(theta_b - mean_azimuth))
    chosen = _angle_wrap(np.where(delta_a <= delta_b, theta_a, theta_b))
    x_eq = width / 2.0 + chosen * focal - 0.5
    tilt = x_eq - x_eq[height // 2]
    return x_eq.astype(np.float32), tilt.astype(np.float32)


def seam_eq_locus(
    intr: Any,
    extr: Any,
    W: int,
    H: int,
    fov_h_deg: float = 360.0,
    pair: int | tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-Gaussian-weight seam locus.

    Accepted forms (for compatibility with both the task API and spec §5.3):

    * ``seam_eq_locus(intr_list, extr_list, W, H)`` -> ``x_eq[H,4]`` with
      columns in :data:`SEAM_PAIRS` order and ``tilt[H,4]``;
    * ``seam_eq_locus(intr_list, extr_list, W, H, pair=i)`` -> column ``i``;
    * ``seam_eq_locus(calib_dir, pair_tuple, W, H)`` -> one pair.

    ``x_eq`` is a float32 column coordinate; rows with no real locus are NaN.
    """
    width, height = int(W), int(H)
    if isinstance(intr, (str, Path)):
        records = load_calib(intr)
        intr_list = [record["intr"] for record in records]
        extr_list = [record["extr"] for record in records]
    elif isinstance(intr, dict):
        intr_list = [intr]
        extr_list = [extr]
    else:
        intr_list = list(intr)
        extr_list = list(extr)

    if pair is not None and isinstance(pair, tuple) and len(pair) == 2:
        camera_a, camera_b = int(pair[0]), int(pair[1])
        return _seam_pair(
            extr_list[camera_a], extr_list[camera_b], width, height, fov_h_deg
        )

    if len(intr_list) >= CAMERA_COUNT and len(extr_list) >= CAMERA_COUNT:
        x_eq, tilt = seam_eq_locus_all(intr_list, extr_list, width, height, fov_h_deg)
        if pair is None:
            return x_eq, tilt
        index = int(pair)
        return x_eq[:, index], tilt[:, index]

    # Single-camera fallback: degenerate locus through its optical axis.
    focal = width / math.radians(fov_h_deg)
    azimuth = _camera_azimuth(extr_list[0])
    x_eq = np.full(
        height, width / 2.0 + azimuth * focal - 0.5, dtype=np.float32
    )
    return x_eq, np.zeros(height, dtype=np.float32)


def seam_eq_locus_all(
    intr: Iterable[dict[str, Any]],
    extr: Iterable[dict[str, Any]],
    W: int,
    H: int,
    fov_h_deg: float = 360.0,
) -> tuple[np.ndarray, np.ndarray]:
    """All four seams in ``SEAM_PAIRS`` order.

    Returns ``(x_eq, tilt)`` each of shape ``(H, 4)``; NaN marks a row without
    a real equal-weight locus (top/bottom pole regions).
    """
    width, height = int(W), int(H)
    intr_list = list(intr)
    extr_list = list(extr)
    if len(intr_list) < CAMERA_COUNT or len(extr_list) < CAMERA_COUNT:
        raise ValueError("need four intrinsics and four extrinsics")
    x_eq = np.full((height, len(SEAM_PAIRS)), np.nan, dtype=np.float32)
    for index, (camera_a, camera_b) in enumerate(SEAM_PAIRS):
        pair_x, _ = _seam_pair(
            extr_list[camera_a], extr_list[camera_b], width, height, fov_h_deg
        )
        x_eq[:, index] = pair_x
    tilt = x_eq - x_eq[height // 2, :][None, :]
    return x_eq, tilt.astype(np.float32)


def load_calib(
    calib_dir: str | Path,
    cameras: Iterable[int] = range(CAMERA_COUNT),
) -> list[dict[str, Any]]:
    """Load ``intrinsics.yml``/``extrinsics.yml`` for each camera directory."""
    root = Path(calib_dir)
    records: list[dict[str, Any]] = []
    for camera in cameras:
        camera_dir = root / f"camera_{camera}"
        intr_path = camera_dir / "intrinsics.yml"
        extr_path = camera_dir / "extrinsics.yml"
        if not intr_path.is_file():
            raise FileNotFoundError(intr_path)
        if not extr_path.is_file():
            raise FileNotFoundError(extr_path)
        intr_storage = cv2.FileStorage(str(intr_path), cv2.FILE_STORAGE_READ)
        extr_storage = cv2.FileStorage(str(extr_path), cv2.FILE_STORAGE_READ)
        try:
            if not intr_storage.isOpened():
                raise OSError(f"cannot open {intr_path}")
            if not extr_storage.isOpened():
                raise OSError(f"cannot open {extr_path}")
            circle = intr_storage.getNode("circle_center").mat()
            intr = {
                "model": intr_storage.getNode("model").string() or "fisheye",
                "K": intr_storage.getNode("K").mat(),
                "D": intr_storage.getNode("D").mat(),
                "image_width": int(intr_storage.getNode("image_width").real()),
                "image_height": int(intr_storage.getNode("image_height").real()),
                "circle_center": tuple(float(value) for value in np.asarray(circle).reshape(-1)),
                "circle_radius": float(intr_storage.getNode("circle_radius").real()),
                "fold_radius": float(intr_storage.getNode("fold_radius").real()),
            }
            extr = {
                "camera": camera,
                "R_cw": extr_storage.getNode("R_cw").mat(),
                "T_cw": np.asarray(extr_storage.getNode("T_cw").mat()).reshape(-1),
                "center_angle_deg": float(
                    extr_storage.getNode("center_angle_deg").real()
                ),
            }
        finally:
            intr_storage.release()
            extr_storage.release()
        records.append({"camera": camera, "intr": intr, "extr": extr})
    return records


def save_calib(
    records: Iterable[dict[str, Any]],
    out_dir: str | Path,
) -> None:
    """Copy the decoded calibration YAML files into a self-contained run dir."""
    import shutil

    root = Path(out_dir)
    for record in records:
        camera = int(record["camera"])
        camera_dir = root / f"camera_{camera}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        # The CLI passes the original calibration directory via ``source_dir``.
        source_dir = Path(record.get("source_dir", ""))
        for name in ("intrinsics.yml", "extrinsics.yml"):
            source = source_dir / f"camera_{camera}" / name
            if source.is_file():
                shutil.copy2(source, camera_dir / name)
