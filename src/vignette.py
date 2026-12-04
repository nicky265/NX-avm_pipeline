"""Runtime PVIG vignette tables (spec ``04-runtime-vignette-spec.md``).

A table is a per-camera, per-channel 8-bit transfer function

    T[c][iq][iv] = srgb_round(linear(iv/255) * g[c] * V_c(sqrt(q)))

with ``q = ((u-cx)^2 + (v-cy)^2) / circle_radius^2``.  It is indexed in the
*camera pixel domain*, so the runtime can apply it immediately after demosaic
without any geometry buffer.  Channel order is B, G, R.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

MAGIC = b"PVIG"
VERSION = 1
N_Q = 256
N_V = 256
CHANNELS = 3
HEADER_SIZE = 40
PAYLOAD_SIZE = CHANNELS * N_Q * N_V
FILE_SIZE = HEADER_SIZE + PAYLOAD_SIZE  # 196648

# 40-byte little-endian header: magic, version, n_q, n_v, channels, flags,
# cx, cy, circle_radius, q_max, reserved, crc32.
_HEADER = struct.Struct("<4sIHHHHffffII")


def srgb_to_linear(values: np.ndarray | float) -> np.ndarray:
    """IEC 61966-2-1 sRGB -> linear, exactly as used by ``gain.json``."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((values + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(values: np.ndarray | float) -> np.ndarray:
    """Linear -> sRGB, clipped to [0, 1]."""
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def _validate_header(header: dict[str, Any], path: str | Path) -> None:
    if header["magic"] != MAGIC:
        raise ValueError(f"{path}: bad vignette magic {header['magic']!r}")
    if header["version"] != VERSION:
        raise ValueError(f"{path}: unsupported vignette version {header['version']}")
    if header["n_q"] != N_Q or header["n_v"] != N_V:
        raise ValueError(f"{path}: vignette dimensions {header['n_q']}x{header['n_v']} != 256x256")
    if header["channels"] != CHANNELS:
        raise ValueError(f"{path}: vignette channels {header['channels']} != 3")


@dataclass
class VignetteTable:
    """Decoded PVIG table (payload shape ``(3, 256, 256)``, BGR)."""

    tables: np.ndarray
    cx: float
    cy: float
    circle_radius: float
    q_max: float = 1.0
    flags: int = 1
    reserved: int = 0
    crc32: int = 0

    @property
    def includes_gain(self) -> bool:
        return bool(self.flags & 1)

    @property
    def shape(self) -> tuple[int, int, int]:
        return int(self.tables.shape[0]), int(self.tables.shape[1]), int(self.tables.shape[2])

    def _sample_channel(self, q: np.ndarray, value: np.ndarray, channel: int) -> np.ndarray:
        q = np.asarray(q, dtype=np.float32)
        value = np.asarray(value, dtype=np.float32)
        q, value = np.broadcast_arrays(q, value)
        q = np.clip(q, 0.0, self.q_max)
        fq = q * (N_Q - 1)
        iq = np.minimum(fq.astype(np.int32), N_Q - 2)
        tq = (fq - iq).astype(np.float32)
        fv = np.clip(value, 0.0, 255.0) * (N_V - 1) / 255.0
        iv = np.minimum(fv.astype(np.int32), N_V - 2)
        tv = (fv - iv).astype(np.float32)
        # cv2.remap on the 256x256 table is the same bilinear lookup but runs
        # in C++; this keeps the offline renderer within the 8 s budget.
        plane = np.ascontiguousarray(self.tables[channel].astype(np.float32))
        map_x = (iv.astype(np.float32) + tv.astype(np.float32))
        map_y = (iq.astype(np.float32) + tq.astype(np.float32))
        return cv2.remap(
            plane,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def sample(self, q: np.ndarray, value: np.ndarray) -> np.ndarray:
        """Bilinearly sample T for ``q`` and 8-bit ``value``.

        ``value`` may be ``HxW`` (one channel) or ``HxWx3`` (BGR); the result
        has the corresponding shape and float32 dtype.
        """
        value_array = np.asarray(value)
        if value_array.ndim == 3:
            return np.stack(
                [self._sample_channel(q, value_array[..., c], c) for c in range(3)],
                axis=-1,
            )
        return self._sample_channel(q, value_array, 0)


def build_vignette_table(
    gain_bgr: Sequence[float],
    a2: Sequence[float],
    a4: Sequence[float],
    a6: Sequence[float],
    cx: float,
    cy: float,
    circle_radius: float,
    q_max: float = 1.0,
    includes_gain: bool = True,
) -> VignetteTable:
    """Build the 3x256x256 PVIG payload from gain + a2/a4/a6 (B,G,R)."""
    gain = np.asarray(gain_bgr, dtype=np.float64).reshape(3)
    a2 = np.asarray(a2, dtype=np.float64).reshape(3)
    a4 = np.asarray(a4, dtype=np.float64).reshape(3)
    a6 = np.asarray(a6, dtype=np.float64).reshape(3)
    q = np.linspace(0.0, float(q_max), N_Q, dtype=np.float64)[:, None]
    r2 = q
    v = 1.0 + a2[None, :] * r2 + a4[None, :] * (r2 ** 2) + a6[None, :] * (r2 ** 3)
    v = np.clip(v, 0.35, 3.0)  # (n_q, 3)
    if not includes_gain:
        gain = np.ones(3)
    srgb = np.arange(N_V, dtype=np.float64)[None, :] / (N_V - 1)
    linear = srgb_to_linear(srgb)  # (1, n_v)
    out = np.empty((3, N_Q, N_V), dtype=np.uint8)
    for channel in range(3):
        corrected = linear * float(gain[channel]) * v[:, channel][:, None]
        out[channel] = np.clip(np.rint(linear_to_srgb(corrected) * 255.0), 0, 255).astype(np.uint8)
    return VignetteTable(
        tables=out,
        cx=float(cx),
        cy=float(cy),
        circle_radius=float(circle_radius),
        q_max=float(q_max),
        flags=1 if includes_gain else 0,
    )


def encode_vignette(table: VignetteTable) -> bytes:
    """Encode a table to the exact 196,648-byte PVIG format."""
    payload = np.ascontiguousarray(table.tables, dtype=np.uint8).tobytes()
    if len(payload) != PAYLOAD_SIZE:
        raise ValueError("vignette payload must be 3x256x256 uint8")
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        N_Q,
        N_V,
        CHANNELS,
        int(table.flags),
        float(table.cx),
        float(table.cy),
        float(table.circle_radius),
        float(table.q_max),
        int(table.reserved),
        0,
    )
    crc = zlib.crc32(payload + header[:36]) & 0xFFFFFFFF
    header = header[:36] + struct.pack("<I", crc)
    return header + payload


def decode_vignette(data: bytes, path: str | Path = "<bytes>") -> VignetteTable:
    if len(data) != FILE_SIZE:
        raise ValueError(f"{path}: vignette size {len(data)} != {FILE_SIZE}")
    fields = _HEADER.unpack(data[:HEADER_SIZE])
    header = {
        "magic": fields[0],
        "version": fields[1],
        "n_q": fields[2],
        "n_v": fields[3],
        "channels": fields[4],
        "flags": fields[5],
        "cx": fields[6],
        "cy": fields[7],
        "circle_radius": fields[8],
        "q_max": fields[9],
        "reserved": fields[10],
        "crc32": fields[11],
    }
    _validate_header(header, path)
    payload = data[HEADER_SIZE:]
    expected = zlib.crc32(payload + data[:36]) & 0xFFFFFFFF
    if expected != header["crc32"]:
        raise ValueError(
            f"{path}: vignette crc32 mismatch (stored {header['crc32']:#010x}, "
            f"computed {expected:#010x})"
        )
    tables = np.frombuffer(payload, dtype=np.uint8).reshape(3, N_Q, N_V).copy()
    return VignetteTable(
        tables=tables,
        cx=header["cx"],
        cy=header["cy"],
        circle_radius=header["circle_radius"],
        q_max=header["q_max"],
        flags=header["flags"],
        reserved=header["reserved"],
        crc32=header["crc32"],
    )


def read_vignette(path: str | Path) -> VignetteTable:
    data = Path(path).read_bytes()
    return decode_vignette(data, path)


def write_vignette(path: str | Path, table: VignetteTable) -> Path:
    """Atomically write a PVIG table (mode 0644)."""
    from common import atomic_write_bytes

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return atomic_write_bytes(destination, encode_vignette(table))


def apply_vignette_table(
    frame_bgr: np.ndarray,
    table: VignetteTable,
    q_field: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a PVIG table to a full camera frame in (u,v) pixel domain.

    ``q_field`` can be supplied for a precomputed per-pixel q; otherwise it is
    computed from the table's ``cx/cy/circle_radius`` and every source pixel.
    The table already includes the global gain when ``includes_gain`` is set;
    callers must not apply ``gain.json`` a second time in that case.
    """
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be HxWx3 BGR")
    height, width = frame.shape[:2]
    if q_field is None:
        yy, xx = np.mgrid[0:height, 0:width]
        dx = xx.astype(np.float32) - float(table.cx)
        dy = yy.astype(np.float32) - float(table.cy)
        radius = max(float(table.circle_radius), 1e-6)
        q = (dx * dx + dy * dy) / (radius * radius)
    else:
        q = np.asarray(q_field, dtype=np.float32)
        if q.shape != (height, width):
            raise ValueError("q_field shape mismatch")
    sampled = table.sample(q, frame)
    return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)


def assert_table_matches_float(
    table: VignetteTable,
    frame_bgr: np.ndarray,
    gain_bgr: Sequence[float],
    a2: Sequence[float],
    a4: Sequence[float],
    a6: Sequence[float],
    tolerance: float = 1.0,
) -> float:
    """Assert the 8-bit PVIG path is within ``tolerance`` of the float model.

    Returns the measured max absolute difference (LSB).  This is the 5-line
    self-check requested by the runtime spec: it exercises the same q field and
    the same ``linear -> gain -> V -> sRGB`` order as the table builder.
    """
    frame = np.asarray(frame_bgr, dtype=np.float64)
    height, width = frame.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    dx = xx.astype(np.float64) - float(table.cx)
    dy = yy.astype(np.float64) - float(table.cy)
    q = np.clip((dx * dx + dy * dy) / (float(table.circle_radius) ** 2), 0.0, table.q_max)
    v = np.empty((height, width, 3), dtype=np.float64)
    for channel in range(3):
        v[..., channel] = (
            1.0
            + float(a2[channel]) * q
            + float(a4[channel]) * q * q
            + float(a6[channel]) * q * q * q
        )
    linear = srgb_to_linear(frame / 255.0)
    expected = linear_to_srgb(linear * np.asarray(gain_bgr)[None, None, :] * v) * 255.0
    observed = apply_vignette_table(frame.astype(np.uint8), table).astype(np.float64)
    difference = float(np.max(np.abs(observed - expected)))
    if difference > tolerance:
        raise AssertionError(
            f"PVIG 8-bit table differs from float model by {difference:.3f} LSB "
            f"(> {tolerance} LSB)"
        )
    return difference
