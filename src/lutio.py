"""PLUT / PWGT binary readers and writers.

The on-disk format is defined by ``hik-quad_gpu/src/lut.cpp`` and is a tiny
24-byte little-endian header followed by one or two plane-major float32
images::

    char magic[4]; uint16 version; uint16 dtype;
    int32 width; int32 height; int32 camera; int32 reserved;

``PLUT`` stores ``mapx`` then ``mapy``; ``PWGT`` stores a single weight plane.
This module is deliberately byte-faithful: reading and re-writing a file that
was produced by the C++ tools must yield an identical MD5.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    FORMAT_DTYPE,
    FORMAT_VERSION,
    HEADER_SIZE,
    HEADER_STRUCT,
    LUT_MAGIC,
    WEIGHT_MAGIC,
    atomic_write_bytes,
)

_HEADER_KEYS = (
    "magic",
    "version",
    "dtype",
    "width",
    "height",
    "camera",
    "reserved",
)


def _resolve_data_path(path: str | Path, default_name: str) -> Path:
    """Accept either a file path or the camera directory used by spec §5.3."""
    raw = str(path)
    candidate = Path(path)
    if candidate.is_dir() or raw.endswith(("/", "\\")) or candidate.suffix == "":
        return candidate / default_name
    return candidate


def _read_header(path: str | Path) -> dict[str, Any]:
    path = _resolve_data_path(path, "lut.bin")
    raw = Path(path).read_bytes()[:HEADER_SIZE]
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"{path}: file shorter than {HEADER_SIZE}-byte header")
    values = struct.unpack(HEADER_STRUCT, raw)
    header = dict(zip(_HEADER_KEYS, values))
    header["magic"] = header["magic"].decode("ascii", errors="replace")
    return header


def _check_header(
    header: dict[str, Any],
    expected_magic: bytes,
    path: str | Path,
) -> None:
    magic = str(header["magic"]).encode("ascii", errors="replace")
    if magic != expected_magic:
        raise ValueError(
            f"{path}: bad magic {header['magic']!r}, expected "
            f"{expected_magic.decode('ascii')!r}"
        )
    if header["version"] != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported version {header['version']}")
    if header["dtype"] != FORMAT_DTYPE:
        raise ValueError(f"{path}: unsupported dtype {header['dtype']}")
    if header["width"] <= 0 or header["height"] <= 0:
        raise ValueError(f"{path}: non-positive dimensions {header}")


def _read_planes(path: str | Path, magic: bytes, planes: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    path = _resolve_data_path(path, "lut.bin" if magic == LUT_MAGIC else "weight.bin")
    header = _read_header(path)
    _check_header(header, magic, path)
    width, height = int(header["width"]), int(header["height"])
    count = width * height * planes
    data = np.fromfile(path, dtype="<f4", offset=HEADER_SIZE, count=count)
    if data.size != count:
        raise ValueError(
            f"{path}: expected {count} float32 values, found {data.size}"
        )
    expected_bytes = HEADER_SIZE + count * 4
    actual_bytes = Path(path).stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path}: size {actual_bytes} != expected {expected_bytes} "
            "(trailing or truncated data)"
        )
    arrays = [
        data[index * width * height : (index + 1) * width * height].reshape(height, width)
        for index in range(planes)
    ]
    return arrays, header


def _write_header(width: int, height: int, camera: int, magic: bytes) -> bytes:
    return struct.pack(
        HEADER_STRUCT,
        magic,
        FORMAT_VERSION,
        FORMAT_DTYPE,
        int(width),
        int(height),
        int(camera),
        0,
    )


def _as_plane(array: Any, name: str, width: int, height: int) -> np.ndarray:
    plane = np.asarray(array)
    if plane.shape != (height, width):
        raise ValueError(f"{name}: shape {plane.shape} != {(height, width)}")
    if not np.issubdtype(plane.dtype, np.number) or np.issubdtype(
        plane.dtype, np.complexfloating
    ):
        raise TypeError(f"{name}: expected a real numeric dtype, got {plane.dtype}")
    if not np.isfinite(plane).all():
        raise ValueError(f"{name}: contains NaN/Inf")
    return np.ascontiguousarray(plane, dtype="<f4")


def read_lut(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.dtype]:
    """Read a ``PLUT`` file.

    Returns ``(mapx, mapy, header, dtype)`` where both maps are ``float32``
    arrays of shape ``(height, width)`` and invalid samples are ``-1.0``.
    """
    path = _resolve_data_path(path, "lut.bin")
    planes, header = _read_planes(path, LUT_MAGIC, planes=2)
    return planes[0], planes[1], header, planes[0].dtype


def write_lut(
    path: str | Path,
    mapx: Any,
    mapy: Any,
    camera: int,
) -> dict[str, Any]:
    """Atomically write ``mapx``/``mapy`` as a ``PLUT`` file.

    ``camera`` is stored in the header (use ``-1`` for camera-agnostic data).
    Returns the header that was written.
    """
    path = _resolve_data_path(path, "lut.bin")
    mapx_arr = np.asarray(mapx)
    mapy_arr = np.asarray(mapy)
    if mapx_arr.ndim != 2 or mapx_arr.shape != mapy_arr.shape:
        raise ValueError("mapx/mapy must be 2-D arrays with identical shapes")
    height, width = mapx_arr.shape
    plane_x = _as_plane(mapx_arr, "mapx", width, height)
    plane_y = _as_plane(mapy_arr, "mapy", width, height)
    header = {
        "magic": LUT_MAGIC.decode("ascii"),
        "version": FORMAT_VERSION,
        "dtype": FORMAT_DTYPE,
        "width": width,
        "height": height,
        "camera": int(camera),
        "reserved": 0,
    }
    payload = _write_header(width, height, camera, LUT_MAGIC) + plane_x.tobytes() + plane_y.tobytes()
    atomic_write_bytes(path, payload)
    return header


def read_weight(path: str | Path) -> np.ndarray:
    """Read a ``PWGT`` file as a ``float32`` ``(height, width)`` array.

    Mirrors the C++ loader: negative values are rejected and a plane whose
    maximum exceeds ``1 + 1e-4`` is rescaled to a maximum of one.
    """
    path = _resolve_data_path(path, "weight.bin")
    planes, _ = _read_planes(path, WEIGHT_MAGIC, planes=1)
    weight = planes[0]
    if float(weight.min()) < -1e-6:
        raise ValueError(f"{path}: weight contains negative values")
    maximum = float(weight.max())
    if maximum > 1.0 + 1e-4:
        weight = (weight / maximum).astype(np.float32, copy=False)
    return weight


def write_weight(path: str | Path, weight: Any, camera: int) -> dict[str, Any]:
    """Atomically write a single weight plane as ``PWGT``."""
    path = _resolve_data_path(path, "weight.bin")
    weight_arr = np.asarray(weight)
    if weight_arr.ndim != 2:
        raise ValueError("weight must be a 2-D array")
    height, width = weight_arr.shape
    plane = _as_plane(weight_arr, "weight", width, height)
    if float(plane.min()) < -1e-6:
        raise ValueError("weight contains negative values")
    if float(plane.max()) > 1.0 + 1e-4:
        raise ValueError("weight maximum exceeds 1.0")
    header = {
        "magic": WEIGHT_MAGIC.decode("ascii"),
        "version": FORMAT_VERSION,
        "dtype": FORMAT_DTYPE,
        "width": width,
        "height": height,
        "camera": int(camera),
        "reserved": 0,
    }
    payload = _write_header(width, height, camera, WEIGHT_MAGIC) + plane.tobytes()
    atomic_write_bytes(path, payload)
    return header


def normalize_cross(weights: Any) -> list[np.ndarray]:
    """Normalise a per-camera weight set so that sum_k w_k(p) == 1."""
    arrays = [np.asarray(item, dtype=np.float32) for item in weights]
    if not arrays:
        return []
    total = np.sum(arrays, axis=0)
    positive = total > 1e-12
    if not np.all(np.isfinite(total)):
        raise ValueError("weight sum contains non-finite values")
    result = []
    for array in arrays:
        normalised = np.zeros_like(array, dtype=np.float32)
        np.divide(array, total, out=normalised, where=positive)
        result.append(normalised)
    return result


def theta_field(calib: Any, width: int, height: int) -> list[np.ndarray]:
    """Per-camera angle-to-optical-axis field in degrees (spec §5.3 form)."""
    from geom import load_calib, theta_field as _theta_field

    if isinstance(calib, (str, Path)):
        records = load_calib(calib)
    else:
        records = list(calib)
    return [
        _theta_field(record["intr"], record["extr"], width, height)
        for record in records
    ]


def seam_eq_locus(
    calib: Any,
    pair: tuple[int, int] | int,
    height: int,
    width: int,
    fov_h_deg: float = 360.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight seam locus in spec §5.3 argument order."""
    from geom import load_calib, seam_eq_locus as _seam_eq_locus

    if isinstance(calib, (str, Path)):
        records = load_calib(calib)
    else:
        records = list(calib)
    intr_list = [record["intr"] for record in records]
    extr_list = [record["extr"] for record in records]
    x_eq, tilt = _seam_eq_locus(
        intr_list, extr_list, width, height, fov_h_deg, pair=pair
    )
    return x_eq, tilt


def band_mask(
    calib: Any,
    pair: tuple[int, int] | int,
    ramp_ref: float = 8.0,
    w_min: float = 0.05,
    width: int = 3072,
    height: int = 768,
) -> np.ndarray:
    """Reference-ramp overlap band for one seam."""
    from geom import SEAM_PAIRS
    from weights import softmax_weights
    from lutio import theta_field as _theta_field

    fields = _theta_field(calib, width, height)
    soft, _ = softmax_weights(fields, ramp_deg=ramp_ref, trunc=0.0)
    if isinstance(pair, int):
        camera_a, camera_b = SEAM_PAIRS[int(pair)]
    else:
        camera_a, camera_b = int(pair[0]), int(pair[1])
    return np.minimum(soft[camera_a], soft[camera_b]) >= float(w_min)


def load_gain_json(path: str | Path) -> dict[str, Any]:
    """Compatibility alias for :func:`gain.read_gain_json`."""
    from gain import read_gain_json

    return read_gain_json(path)


def load_seam_json(path: str | Path) -> dict[str, Any]:
    """Read a ``seam.json`` document."""
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))
