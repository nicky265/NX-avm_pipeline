"""Numpy panorama renderer.

The accumulation model intentionally mirrors
``hik-quad_gpu/src/live/stitch_cpu.cpp``: bilinear sample every camera with
``cv2.INTER_LINEAR``, multiply the sampled BGR vector by that camera's blend
weight, sum in ``float32`` and round once at the end.  ``cv2.remap`` is run on
a float32 copy so that no intermediate 8-bit quantisation is introduced.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from common import SOURCE_ROI, get_logger
from field import FieldTable, apply_field, read_field
from vignette import VignetteTable, apply_vignette_table, read_vignette

LOGGER = get_logger(__name__)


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


def _gain_luts(gain_bgr: Sequence[float]) -> list[np.ndarray]:
    """Build three 8-bit sRGB lookup tables for a linear BGR gain."""
    base = _srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0)
    tables: list[np.ndarray] = []
    for gain in gain_bgr:
        mapped = _linear_to_srgb(base * float(gain)) * 255.0
        tables.append(np.clip(np.rint(mapped), 0, 255).astype(np.uint8))
    return tables


def _apply_gain(frame_bgr: np.ndarray, gain_bgr: Sequence[float]) -> np.ndarray:
    if np.allclose(gain_bgr, 1.0):
        return frame_bgr
    tables = _gain_luts(gain_bgr)
    channels = cv2.split(frame_bgr)
    merged = [cv2.LUT(channel, table) for channel, table in zip(channels, tables)]
    return cv2.merge(merged)


def _resolve_gain(gains: Any, camera: int, camera_count: int) -> Sequence[float]:
    if gains is None:
        return (1.0, 1.0, 1.0)
    if isinstance(gains, dict):
        per_camera = gains.get("per_camera", gains.get("gains"))
        if per_camera is None:
            raise ValueError("gain dict needs 'per_camera' or 'gains'")
        for entry in per_camera:
            if int(entry.get("camera", -1)) == camera:
                return entry.get("gain_bgr_linear", (1.0, 1.0, 1.0))
        return (1.0, 1.0, 1.0)
    values = list(gains)
    if len(values) == camera_count:
        selected = values[camera]
        if selected is None:
            return (1.0, 1.0, 1.0)
        if np.isscalar(selected):
            return (float(selected), float(selected), float(selected))
        return tuple(float(value) for value in selected)
    if len(values) == 3:
        return tuple(float(value) for value in values)
    raise ValueError("gains must be a gain.json dict, Kx3 sequence or 3-vector")


def _resolve_vignette(vignettes: Any, camera: int) -> VignetteTable | None:
    """Resolve one camera's PVIG table from a path/dict/sequence."""
    if vignettes is None:
        return None
    value = vignettes
    if isinstance(value, (str, Path)):
        return read_vignette(value)
    if isinstance(value, VignetteTable):
        return value
    if isinstance(value, dict):
        per_camera = value.get("per_camera", value.get("cameras", value.get("vignettes")))
        if per_camera is None:
            raise ValueError("vignette dict needs 'per_camera'/'vignettes'")
        value = per_camera
    if isinstance(value, (list, tuple)):
        if camera >= len(value):
            return None
        selected = value[camera]
        if selected is None:
            return None
        if isinstance(selected, (str, Path)):
            return read_vignette(selected)
        if isinstance(selected, VignetteTable):
            return selected
        if isinstance(selected, dict):
            path = selected.get("path") or selected.get("vignette_bin")
            if path:
                return read_vignette(path)
            raise ValueError("vignette entry needs a path")
        raise TypeError(f"unsupported vignette entry {type(selected)!r}")
    raise TypeError(f"unsupported vignettes argument {type(vignettes)!r}")


def _bilinear_sample(
    source_float: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """Float32 bilinear BGR sample with C++-compatible edge clamping."""
    height, width = source_float.shape[:2]
    clipped_x = np.clip(map_x, 0.0, width - 1.0 - 1e-3).astype(np.float32, copy=False)
    clipped_y = np.clip(map_y, 0.0, height - 1.0 - 1e-3).astype(np.float32, copy=False)
    return cv2.remap(
        source_float,
        clipped_x,
        clipped_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _resolve_field(fields, camera: int):
    """Resolve a FieldTable/path/dict/list entry for ``camera``."""
    if fields is None:
        return None
    if isinstance(fields, FieldTable):
        return fields
    if isinstance(fields, (str, Path)):
        return read_field(fields)
    if isinstance(fields, dict):
        value = fields.get(camera, fields.get(str(camera)))
        return _resolve_field(value, camera) if value is not None else None
    if isinstance(fields, (list, tuple)):
        if camera < len(fields):
            return _resolve_field(fields[camera], camera)
        return None
    raise TypeError(f"unsupported fields value: {type(fields)!r}")


def render(
    frames_bgr: Sequence[np.ndarray],
    maps: Sequence[Sequence[np.ndarray]],
    weights: Sequence[np.ndarray],
    gains: Any = None,
    dtype: Any = np.uint8,
    normalize: bool = True,
    chunk_rows: int = 128,
    vignettes: Any = None,
    fields: Any = None,
) -> np.ndarray:
    """Render one cylindrical panorama.

    Parameters
    ----------
    frames_bgr:
        One ``H_src x W_src x 3`` uint8 BGR frame per camera.
    maps:
        ``[(mapx, mapy), ...]`` per camera, float32, ``-1`` outside.
    weights:
        One ``H x W`` float32 blend weight per camera.
    gains:
        Optional linear BGR gains.  Accepts the dict returned by
        :func:`gain.estimate_gain`, a ``K x 3`` sequence or a 3-vector.
    dtype:
        ``np.uint8`` (default) or a floating dtype (values remain 0..255).
    normalize:
        Divide by the per-pixel weight sum.  The shipped weights already sum
        to one, so this only guards against hand-made non-normalised sets.
    chunk_rows:
        Output row block size.
    vignettes:
        Optional per-camera PVIG tables (paths, :class:`VignetteTable`, or a
        sequence/dict indexed by camera).  When a table has
        ``includes_gain=True`` the scalar ``gains`` argument is *not* applied a
        second time; the table is sampled at the source ``(u,v)`` before the
        geometric remap, exactly like the runtime.
    fields:
        Optional per-camera PFLD tables.  A field already includes the global
        gain; it is multiplied in linear light on the source frame before the
        geometric remap.  ``fields`` takes priority over ``vignettes``.

    Returns
    -------
    np.ndarray
        ``H x W x 3`` panorama in BGR channel order.
    """
    if len(frames_bgr) != len(maps) or len(frames_bgr) != len(weights):
        raise ValueError("frames_bgr, maps and weights must have one entry per camera")
    if not frames_bgr:
        raise ValueError("no cameras supplied")
    output_height, output_width = weights[0].shape
    if output_height <= 0 or output_width <= 0:
        raise ValueError("empty output panorama")
    accumulator = np.zeros((output_height, output_width, 3), dtype=np.float32)
    weight_sum = np.zeros((output_height, output_width), dtype=np.float32)
    camera_count = len(frames_bgr)

    for camera in range(camera_count):
        weight = np.asarray(weights[camera], dtype=np.float32)
        if weight.shape != (output_height, output_width):
            raise ValueError(
                f"camera {camera}: weight shape {weight.shape} != "
                f"{(output_height, output_width)}"
            )
        map_x, map_y = maps[camera]
        map_x = np.asarray(map_x, dtype=np.float32)
        map_y = np.asarray(map_y, dtype=np.float32)
        if map_x.shape != weight.shape or map_y.shape != weight.shape:
            raise ValueError(f"camera {camera}: map/weight shape mismatch")
        valid = (weight > 0.0) & (map_x >= 0.0) & (map_y >= 0.0)
        rows = np.flatnonzero(valid.any(axis=1))
        if rows.size == 0:
            continue
        columns = np.flatnonzero(valid.any(axis=0))
        row_start, row_stop = int(rows[0]), int(rows[-1]) + 1
        column_start, column_stop = int(columns[0]), int(columns[-1]) + 1

        frame = np.asarray(frames_bgr[camera])
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"camera {camera}: frame must be HxWx3 BGR")
        field_table = _resolve_field(fields, camera)
        table = _resolve_vignette(vignettes, camera)
        gain = _resolve_gain(gains, camera, camera_count)
        if field_table is not None:
            # PFLD includes the global gain and is defined in source pixels.
            frame = apply_field(frame, field_table)
        elif table is None:
            frame = _apply_gain(frame, gain)
        else:
            if not table.includes_gain:
                frame = _apply_gain(frame, gain)
            frame = apply_vignette_table(frame, table)
        frame_float = frame.astype(np.float32, copy=False)

        # Process the bounding box in row chunks to bound the number of
        # temporary float32 samples (the map itself is full-size anyway).
        for chunk_start in range(row_start, row_stop, chunk_rows):
            chunk_stop = min(chunk_start + chunk_rows, row_stop)
            local_weight = weight[chunk_start:chunk_stop, column_start:column_stop]
            local_valid = valid[chunk_start:chunk_stop, column_start:column_stop]
            if not local_valid.any():
                continue
            local_x = map_x[chunk_start:chunk_stop, column_start:column_stop]
            local_y = map_y[chunk_start:chunk_stop, column_start:column_stop]
            sample_weight = np.where(local_valid, local_weight, 0.0).astype(
                np.float32, copy=False
            )
            sampled = _bilinear_sample(frame_float, local_x, local_y)
            sampled *= sample_weight[:, :, None]
            accumulator[chunk_start:chunk_stop, column_start:column_stop] += sampled
            weight_sum[chunk_start:chunk_stop, column_start:column_stop] += sample_weight
        del frame, frame_float

    if normalize:
        positive = weight_sum > 1e-12
        accumulator[positive] /= weight_sum[positive, None]
    target = np.dtype(dtype)
    if not np.issubdtype(target, np.floating) and target != np.dtype(np.uint8):
        raise TypeError(f"dtype must be uint8 or a floating dtype, got {target}")
    if np.issubdtype(target, np.floating):
        return accumulator.astype(target, copy=False)
    return np.clip(np.rint(accumulator), 0, 255).astype(np.uint8)


def remap_roi(
    full_bgr: np.ndarray,
    calib_dir: str | Path,
    camera: int = 0,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop a full 3072x2048 sensor frame to the calibrated 1840x1840 ROI.

    The sensor ROI is centred, i.e. ``((3072-1840)//2, (2048-1840)//2)``.
    If *roi* is supplied it is used as ``(x0, y0, width, height)``.  Frames
    that already match the calibrated size are returned unchanged.
    """
    import cv2 as _cv2

    if roi is None:
        intr_path = Path(calib_dir) / f"camera_{camera}" / "intrinsics.yml"
        storage = _cv2.FileStorage(str(intr_path), _cv2.FILE_STORAGE_READ)
        try:
            if not storage.isOpened():
                raise OSError(f"cannot open {intr_path}")
            width = int(storage.getNode("image_width").real())
            height = int(storage.getNode("image_height").real())
        finally:
            storage.release()
        full_height, full_width = full_bgr.shape[:2]
        roi = (
            (full_width - width) // 2,
            (full_height - height) // 2,
            width,
            height,
        )
    x0, y0, width, height = (int(value) for value in roi)
    if full_bgr.shape[0] == height and full_bgr.shape[1] == width:
        return full_bgr
    if x0 < 0 or y0 < 0 or x0 + width > full_bgr.shape[1] or y0 + height > full_bgr.shape[0]:
        raise ValueError(f"ROI {roi} does not fit frame {full_bgr.shape}")
    return np.ascontiguousarray(full_bgr[y0 : y0 + height, x0 : x0 + width])


def save_panorama(path: str | Path, panorama: np.ndarray) -> None:
    """Write a BGR panorama with ``cv2.imwrite`` (atomic via temp file)."""
    import os
    import tempfile

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    os.close(fd)
    try:
        if not cv2.imwrite(temporary, panorama):
            raise OSError(f"cv2.imwrite failed for {temporary}")
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
