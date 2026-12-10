#!/usr/bin/env python3
"""Build the binary inputs for the standalone seam-GPU prototype.

Everything the CUDA bench consumes is derived from the *shipped* reference
data and the *unmodified* reference implementation:

  * 4 x ``hik-quad_gpu/data/audit-1840/cam{k}.png`` (1840x1840 BGR stills)
  * LUT run  ``avm_pipeline/20261204-1405_geom_v1``  (PLUT, 3072x768)
  * static seam paths ``avm_pipeline/20261204-2200_alt1n16_v1/seam_paths.npy``
    columns in cyclic order ``((0,3),(3,2),(2,1),(1,0))``.

For every scale N in {1,2,4} it writes, under ``--out``:

  gray_c{k}.f32                 1840x1840 float32 grey (full-res source)
  N{n}/mapx_c{k}.f32            H/N x W/N source coordinate / N
  N{n}/mapy_c{k}.f32
  N{n}/valid_c{k}.u8            LUT-valid & weight>1e-4 on the 1/N grid
  N{n}/warp_c{k}.f32            CPU cv2.remap reference warp (parity for stage A)
  N{n}/lo_s{s}.i32, hi_s{s}.i32 exact solve_seam column bounds per row
  N{n}/xeq_s{s}.f32             equal-weight locus / N
  N{n}/ecorr_abs_s{s}.f32       corridor energy, variant "abs" (|Ia-Ib|)
  N{n}/ecorr_grad_s{s}.f32      corridor energy, variant "grad"
  N{n}/bcorr_s{s}.u8            band inside the corridor
  N{n}/ref_abs_s{s}.f32         seam.solve_seam path on ecorr_abs (grid rows)
  N{n}/ref_grad_s{s}.f32        seam.solve_seam path on ecorr_grad

The corridor is ``x_eq +- 96/N`` columns and ``N=16/N`` feather, i.e. the
same geometry as the delivered 1/1 seam solve, just on the 1/N panorama grid.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # /home/a1/hik-4
PIPE = ROOT / "avm_pipeline"
sys.path.insert(0, str(PIPE / "src"))

from common import PANORAMA_HEIGHT as H, PANORAMA_WIDTH as W  # noqa: E402
from seam import solve_seam  # noqa: E402

LUT_RUN = PIPE / "20261204-1405_geom_v1"
SEAM_RUN = PIPE / "20261204-2200_alt1n16_v1"
FRAMES = ROOT / "hik-quad_gpu" / "data" / "audit-1840"
CYCLIC_PAIRS = ((0, 3), (3, 2), (2, 1), (1, 0))
CORRIDOR = 96
FEATHER = 16
LAM = 0.05
KAPPA = 0.05
SCALES = (1, 2, 4)


def read_lut(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()[:24]
    magic, version, dtype, w, h, cam, _ = struct.unpack("<4sHHiiii", raw)
    assert magic == b"PLUT" and w == W and h == H, (magic, w, h)
    data = np.fromfile(path, dtype="<f4", offset=24)
    return data[: w * h].reshape(h, w), data[w * h : 2 * w * h].reshape(h, w)


def read_pwgt(path: Path) -> np.ndarray:
    raw = path.read_bytes()[:24]
    magic, version, dtype, w, h, cam, _ = struct.unpack("<4sHHiiii", raw)
    assert magic == b"PWGT" and w == W and h == H, (magic, w, h)
    data = np.fromfile(path, dtype="<f4", offset=24, count=w * h)
    return data.reshape(h, w)


def gray_bgr(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, np.float32)
    return (0.114 * a[..., 0] + 0.587 * a[..., 1] + 0.299 * a[..., 2]).astype(np.float32)


def box_mean(field: np.ndarray, scale: int) -> np.ndarray:
    h, w = field.shape
    return cv2.resize(field, (w // scale, h // scale), interpolation=cv2.INTER_AREA)


def remap_gray(gray: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(
        gray,
        np.ascontiguousarray(mx, np.float32),
        np.ascontiguousarray(my, np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def norm_term(term: np.ndarray, band: np.ndarray) -> np.ndarray:
    vals = term[band]
    if vals.size == 0:
        return np.zeros_like(term, np.float32)
    lo, hi = np.percentile(vals, 5.0), np.percentile(vals, 95.0)
    if hi <= lo + 1e-9:
        return np.zeros_like(term, np.float32)
    return np.clip((term - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def sobel(term: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        cv2.Sobel(term, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(term, cv2.CV_32F, 0, 1, ksize=3),
    )


def corridor_bounds(band: np.ndarray, xeq: np.ndarray, feather: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact copy of the clipping inside seam._solve_single (valid rows only)."""
    height, width = band.shape
    half = feather / 2.0
    lo = np.full(height, -1, np.int32)
    hi = np.full(height, -1, np.int32)
    for row in range(height):
        idx = np.flatnonzero(band[row])
        if idx.size == 0:
            continue
        band_lo, band_hi = int(idx[0]), int(idx[-1])
        center = float(xeq[row])
        low = int(np.ceil(band_lo + half))
        high = int(np.floor(band_hi - half))
        if np.isfinite(center):
            low = max(low, int(np.ceil(center - CORRIDOR / (W / width))))
            high = min(high, int(np.floor(center + CORRIDOR / (W / width))))
        low = max(low, 0)
        high = min(high, width - 1)
        if low > high:
            low = max(band_lo + 1, 0)
            high = min(band_hi - 1, width - 1)
            if np.isfinite(center):
                low = max(low, int(np.ceil(center - CORRIDOR / (W / width))))
                high = min(high, int(np.floor(center + CORRIDOR / (W / width))))
        if low > high:
            continue
        lo[row], hi[row] = low, high
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/seamgpu")
    ap.add_argument("--scales", default="1,2,4")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scales = [int(s) for s in args.scales.split(",") if s]

    seam_paths = np.load(SEAM_RUN / "seam_paths.npy").astype(np.float32)  # (768,4)
    assert seam_paths.shape == (H, 4)

    grays: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    luts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(4):
        bgr = cv2.imread(str(FRAMES / f"cam{k}.png"), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (1840, 1840, 3), bgr.shape
        g = gray_bgr(bgr)
        grays.append(g)
        np.ascontiguousarray(g, np.float32).tofile(out / f"gray_c{k}.f32")
        wgt = read_pwgt(LUT_RUN / f"camera_{k}" / "weight.bin")
        weights.append(wgt)
        mx, my = read_lut(LUT_RUN / f"camera_{k}" / "lut.bin")
        luts.append((mx, my, wgt))
        print(f"cam{k}: gray {g.shape} weight>0 {100*np.mean(wgt>0):.1f}% lut valid {100*np.mean(mx>=0):.1f}%")

    meta = {"scales": scales, "corridor": CORRIDOR, "feather": FEATHER,
            "pairs": CYCLIC_PAIRS, "H": H, "W": W}
    for n in scales:
        h, w = H // n, W // n
        nd = out / f"N{n}"
        nd.mkdir(exist_ok=True)
        maps = []
        valids = []
        for k in range(4):
            mx, my, wgt = luts[k]
            lut_valid = (mx >= 0) & (my >= 0)
            mx_s = np.where(lut_valid, mx, 0.0).astype(np.float32)
            my_s = np.where(lut_valid, my, 0.0).astype(np.float32)
            mxs, mys = box_mean(mx_s, n) / n, box_mean(my_s, n) / n
            vs = (box_mean(lut_valid.astype(np.float32), n) > 0.999) & (
                box_mean(wgt, n) > 1e-4
            )
            np.ascontiguousarray(mxs, np.float32).tofile(nd / f"mapx_c{k}.f32")
            np.ascontiguousarray(mys, np.float32).tofile(nd / f"mapy_c{k}.f32")
            np.ascontiguousarray(vs.astype(np.uint8)).tofile(nd / f"valid_c{k}.u8")
            warp = remap_gray(grays[k], mxs, mys)
            warp[~vs] = 0.0
            np.ascontiguousarray(warp, np.float32).tofile(nd / f"warp_c{k}.f32")
            maps.append((mxs, mys))
            valids.append(vs)
        warps = [np.fromfile(nd / f"warp_c{k}.f32", dtype=np.float32).reshape(h, w) for k in range(4)]

        feather = max(2, FEATHER // n)
        corridor = CORRIDOR // n
        wmax = 2 * corridor + 1
        for s, (a, b) in enumerate(CYCLIC_PAIRS):
            band = valids[a] & valids[b]
            xeq = cv2.resize(
                seam_paths[:, s].reshape(H, 1), (1, h), interpolation=cv2.INTER_LINEAR
            ).ravel().astype(np.float32) / float(n)
            assert not np.isnan(xeq).any()

            ec = np.abs(warps[a] - warps[b]).astype(np.float32)
            gxa, gya = sobel(warps[a])
            gxb, gyb = sobel(warps[b])
            eg = ((gxa - gxb) ** 2 + (gya - gyb) ** 2).astype(np.float32)
            e_abs = ec
            e_grad = (0.4 * norm_term(ec, band) + 0.4 * norm_term(eg, band)).astype(np.float32)

            lo, hi = corridor_bounds(band, xeq, feather)
            assert np.all(lo >= 0), f"N{n} seam{s}: some rows have no band"
            assert np.all(hi - lo + 1 <= wmax)

            for name, energy in (("abs", e_abs), ("grad", e_grad)):
                ecorr = np.zeros((h, wmax), np.float32)
                bcorr = np.zeros((h, wmax), np.uint8)
                for r in range(h):
                    l, u = int(lo[r]), int(hi[r])
                    ecorr[r, : u - l + 1] = energy[r, l : u + 1]
                    bcorr[r, : u - l + 1] = band[r, l : u + 1]
                np.ascontiguousarray(ecorr).tofile(nd / f"ecorr_{name}_s{s}.f32")
                np.ascontiguousarray(bcorr).tofile(nd / f"bcorr_s{s}.u8")
                # CPU reference exactly as the shipped solve_seam does it.
                ref = solve_seam(
                    energy, band, xeq, N=feather, lam=LAM, kappa=KAPPA,
                    corridor=corridor,
                )
                np.ascontiguousarray(np.asarray(ref, np.float32)).tofile(
                    nd / f"ref_{name}_s{s}.f32"
                )
            np.ascontiguousarray(lo).tofile(nd / f"lo_s{s}.i32")
            np.ascontiguousarray(hi).tofile(nd / f"hi_s{s}.i32")
            np.ascontiguousarray(xeq, np.float32).tofile(nd / f"xeq_s{s}.f32")
            print(
                f"N{n} seam{s} {CYCLIC_PAIRS[s]}: rows {h} corridor {wmax} "
                f"band {100*band.mean():.1f}% xeq {xeq.min():.0f}..{xeq.max():.0f} "
                f"ref_abs finite {np.isfinite(ref).all()}"
            )
        meta[f"n{n}"] = {"h": h, "w": w, "wmax": wmax, "feather": feather,
                         "corridor": corridor}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
