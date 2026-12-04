"""Runtime PFLD smooth-field tables (spec ``05-runtime-field-spec.md``).

A table is a per-camera, per-channel 64x64 grid of **linear-domain
multiplicative** gains ``G`` (B,G,R):

    field.bin = 28-byte header + float32[3][64][64]

The continuous field is sampled with

    fu = u / src_w * 64 - 0.5
    fv = v / src_h * 64 - 0.5

and bilinear interpolation, clamped at the border.  ``flags & 1`` means the
table already contains the global gain; the runtime must then not apply
``gain.json`` a second time.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

MAGIC = b"PFLD"
VERSION = 1
N_U = 64
N_V = 64
CHANNELS = 3
HEADER_SIZE = 28
PAYLOAD_SIZE = CHANNELS * N_U * N_V * 4  # 49152
FILE_SIZE = HEADER_SIZE + PAYLOAD_SIZE  # 49180

# magic, version, n_u, n_v, channels, flags, src_w, src_h, crc32
_HEADER = struct.Struct("<4sIHHHHffI")


def srgb_to_linear(values: np.ndarray | float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((values + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(values: np.ndarray | float) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def cubic_bernstein(t: np.ndarray) -> np.ndarray:
    """Four cubic Bernstein basis values for ``t`` in [0, 1]."""
    t = np.asarray(t, dtype=np.float64)
    return np.stack(
        [
            (1.0 - t) ** 3,
            3.0 * t * (1.0 - t) ** 2,
            3.0 * t ** 2 * (1.0 - t),
            t ** 3,
        ],
        axis=-1,
    )


def basis_matrix(un: np.ndarray, vn: np.ndarray) -> np.ndarray:
    """Tensor-product 4x4 cubic basis, shape ``(..., 16)``."""
    bu = cubic_bernstein(un)
    bv = cubic_bernstein(vn)
    return (bu[..., :, None] * bv[..., None, :]).reshape(*np.shape(un), 16)


def field_from_coefficients(coeffs_bgr: np.ndarray, *, includes_gain: bool = True) -> np.ndarray:
    """Evaluate 3x16 coefficients on the 64x64 grid.

    ``coeffs_bgr`` has shape ``(3, 16)`` in B,G,R order, with the 16
    coefficients ordered ``p*4+q`` (u basis major, v basis minor).
    """
    coeffs = np.asarray(coeffs_bgr, dtype=np.float64).reshape(3, 16)
    un = (np.arange(N_U, dtype=np.float64) + 0.5) / N_U
    vn = (np.arange(N_V, dtype=np.float64) + 0.5) / N_V
    uu, vv = np.meshgrid(un, vn, indexing="ij")
    basis = basis_matrix(uu, vv)  # (64,64,16)
    s = np.einsum("...k,ck->c...", basis, coeffs)
    if not includes_gain:
        s = s - coeffs[:, 0][:, None, None]
    return np.exp(s).astype(np.float32)


@dataclass
class FieldTable:
    """Decoded PFLD table (payload shape ``(3, 64, 64)``, BGR)."""

    tables: np.ndarray
    src_w: float
    src_h: float
    flags: int = 1
    crc32: int = 0

    @property
    def includes_gain(self) -> bool:
        return bool(self.flags & 1)

    @property
    def shape(self) -> tuple[int, int, int]:
        return int(self.tables.shape[0]), int(self.tables.shape[1]), int(self.tables.shape[2])

    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Bilinearly sample the field at native source coordinates.

        ``u,v`` are ``HxW`` arrays; the result is ``HxWx3`` float32 in BGR
        order.  Coordinates are converted to the 64x64 grid and clamped.
        """
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        fu = u / float(self.src_w) * N_U - 0.5
        fv = v / float(self.src_h) * N_V - 0.5
        fu = np.clip(fu, 0.0, N_U - 1.0 - 1e-4).astype(np.float32)
        fv = np.clip(fv, 0.0, N_V - 1.0 - 1e-4).astype(np.float32)
        planes = []
        for channel in range(CHANNELS):
            plane = np.ascontiguousarray(self.tables[channel].astype(np.float32))
            planes.append(
                cv2.remap(
                    plane,
                    fu,
                    fv,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
        return np.stack(planes, axis=-1)


def build_field_table(
    coeffs_bgr: np.ndarray,
    src_w: float,
    src_h: float,
    *,
    includes_gain: bool = True,
) -> FieldTable:
    tables = field_from_coefficients(coeffs_bgr, includes_gain=includes_gain)
    return FieldTable(
        tables=tables,
        src_w=float(src_w),
        src_h=float(src_h),
        flags=1 if includes_gain else 0,
    )


def encode_field(table: FieldTable) -> bytes:
    payload = np.ascontiguousarray(table.tables, dtype="<f4").tobytes()
    if len(payload) != PAYLOAD_SIZE:
        raise ValueError("field payload must be 3x64x64 float32")
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        N_U,
        N_V,
        CHANNELS,
        int(table.flags),
        float(table.src_w),
        float(table.src_h),
        0,
    )
    crc = zlib.crc32(payload + header[:24]) & 0xFFFFFFFF
    header = header[:24] + struct.pack("<I", crc)
    return header + payload


def decode_field(data: bytes, path: str | Path = "<bytes>") -> FieldTable:
    if len(data) != FILE_SIZE:
        raise ValueError(f"{path}: field size {len(data)} != {FILE_SIZE}")
    fields = _HEADER.unpack(data[:HEADER_SIZE])
    magic, version, n_u, n_v, channels, flags, src_w, src_h, crc = fields
    if magic != MAGIC:
        raise ValueError(f"{path}: bad field magic {magic!r}")
    if version != VERSION:
        raise ValueError(f"{path}: unsupported field version {version}")
    if (n_u, n_v, channels) != (N_U, N_V, CHANNELS):
        raise ValueError(f"{path}: bad field dimensions {(n_u, n_v, channels)}")
    if not (np.isfinite(src_w) and np.isfinite(src_h) and src_w > 0 and src_h > 0):
        raise ValueError(f"{path}: bad field source size {src_w}x{src_h}")
    payload = data[HEADER_SIZE:]
    expected = zlib.crc32(payload + data[:24]) & 0xFFFFFFFF
    if expected != crc:
        raise ValueError(
            f"{path}: field crc32 mismatch (stored {crc:#010x}, computed {expected:#010x})"
        )
    tables = np.frombuffer(payload, dtype="<f4").reshape(CHANNELS, N_U, N_V).astype(np.float32)
    return FieldTable(tables=tables, src_w=src_w, src_h=src_h, flags=flags, crc32=crc)


def read_field(path: str | Path) -> FieldTable:
    return decode_field(Path(path).read_bytes(), path)


def write_field(path: str | Path, table: FieldTable) -> Path:
    from common import atomic_write_bytes

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return atomic_write_bytes(destination, encode_field(table))


def apply_field(frame_bgr: np.ndarray, table: FieldTable) -> np.ndarray:
    """Apply a PFLD table to one native BGR frame in the linear domain.

    The gain field is sampled at pixel coordinates ``(u,v)`` (pixel centres),
    multiplied into linear sRGB and converted back to 8-bit sRGB with
    ``rint`` + clip.
    """
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be HxWx3 BGR")
    height, width = frame.shape[:2]
    if (width, height) != (int(round(table.src_w)), int(round(table.src_h))):
        raise ValueError(
            f"frame {width}x{height} does not match field src "
            f"{table.src_w:g}x{table.src_h:g}"
        )
    uu, vv = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    gain = table.sample(uu, vv)
    linear = srgb_to_linear(frame.astype(np.float64) / 255.0)
    corrected = linear * gain.astype(np.float64)
    srgb = linear_to_srgb(corrected) * 255.0
    return np.clip(np.rint(srgb), 0, 255).astype(np.uint8)
