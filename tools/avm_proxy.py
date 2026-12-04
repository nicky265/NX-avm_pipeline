#!/usr/bin/env python3
"""CLI for the G3a proxy-surface (single-depth bowl) reprojection.

Subcommands::

    verify    check the T_cw sign/unit convention of a calibration directory
    build     write proxy LUTs, valid masks and rho maps for four cameras
    selfcheck prove that the baseline (h = infinity) matches geom.py exactly

Examples::

    python3 avm_pipeline/tools/avm_proxy.py verify \
        --calib Calibration/2027-12-4_1_1840

    python3 avm_pipeline/tools/avm_proxy.py build \
        --calib Calibration/2027-12-4_1_1840 --out /tmp/proxy_lab/lut_h1.2 \
        --h 1.2 --weights-from avm_pipeline/20261204-1405_geom_v1

    python3 avm_pipeline/tools/avm_proxy.py build \
        --calib Calibration/2027-12-4_1_1840 --out /tmp/proxy_lab/lut_base \
        --baseline

    python3 avm_pipeline/tools/avm_proxy.py selfcheck \
        --calib Calibration/2027-12-4_1_1840

``build`` writes ``camera_k/lut.bin`` (``lutio.write_lut``),
``camera_k/proxy_field.npz`` (``rho`` in metres and ``valid`` mask),
copies ``intrinsics.yml``/``extrinsics.yml``, optionally copies the shipped
``weight.bin`` (``--weights-from``), and writes ``proxy_manifest.json`` with
coverage and weight/footprint conflict statistics.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    CAMERA_COUNT,
    PANORAMA_HEIGHT,
    PANORAMA_WIDTH,
    atomic_write_json,
    md5_file,
    now_local,
    timestamp_iso,
)
from geom import build_maps, load_calib  # noqa: E402
from lutio import read_weight, write_lut  # noqa: E402
from proxy import build_maps_proxy, verify_extrinsics  # noqa: E402


def _coverage_stats(valid: list[np.ndarray]) -> dict[str, Any]:
    stack = np.stack(valid, axis=0)
    counts = stack.sum(axis=0)
    total = int(counts.size)
    return {
        "total_px": total,
        "no_camera_px": int((counts == 0).sum()),
        "one_camera_px": int((counts == 1).sum()),
        "two_camera_px": int((counts == 2).sum()),
        "three_camera_px": int((counts >= 3).sum()),
        "one_camera_frac": round(float((counts == 1).mean()), 6),
        "two_camera_frac": round(float((counts == 2).mean()), 6),
        "three_camera_frac": round(float((counts >= 3).mean()), 6),
        "covered_frac": round(float((counts > 0).mean()), 6),
        "per_camera_frac": [round(float(mask.mean()), 6) for mask in valid],
    }


def cmd_verify(args: argparse.Namespace) -> int:
    records = load_calib(args.calib)
    report = verify_extrinsics(records)
    report.update(
        {
            "calib_dir": str(Path(args.calib).resolve()),
            "created": timestamp_iso(),
            "cameras": report["cameras"],
        }
    )
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, report)
        print(f"wrote {path}", file=sys.stderr)
    if not report["verdict"].startswith("T_cw is the camera centre"):
        print(
            "WARNING: convention check failed; the bowl model is not applied.",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    if args.baseline and (args.h is not None or args.rho is not None):
        raise SystemExit("--baseline cannot be combined with --h/--rho")
    if args.h is not None and args.rho is not None:
        raise SystemExit("give either --h (bowl) or --rho (constant radius)")
    if not args.baseline and args.h is None and args.rho is None:
        raise SystemExit("give --h H (bowl), --rho R (sphere) or --baseline")

    records = load_calib(args.calib)
    convention = verify_extrinsics(records)
    if not convention["verdict"].startswith("T_cw is the camera centre"):
        print(convention["verdict"], file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    valid_masks: list[np.ndarray] = []
    cameras: list[dict[str, Any]] = []
    for record in records:
        index = int(record["camera"])
        intr = record["intr"]
        extr = record["extr"]
        camera_dir = out / f"camera_{index}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        projected = build_maps_proxy(
            intr,
            extr,
            args.width,
            args.height,
            None if args.baseline else args.h,
            chunk_rows=args.chunk_rows,
            want_rho=True,
            mode="sphere" if args.rho is not None else "bowl",
            rho_const=args.rho,
        )
        mapx, mapy, valid, rho = (
            projected["mapx"],
            projected["mapy"],
            projected["valid"],
            projected["rho"],
        )
        write_lut(camera_dir / "lut.bin", mapx.astype(np.float32), mapy.astype(np.float32), index)
        np.savez_compressed(
            camera_dir / "proxy_field.npz",
            rho=rho.astype(np.float32),
            valid=valid.astype(bool),
        )
        shutil.copy2(Path(args.calib) / f"camera_{index}" / "intrinsics.yml", camera_dir / "intrinsics.yml")
        shutil.copy2(Path(args.calib) / f"camera_{index}" / "extrinsics.yml", camera_dir / "extrinsics.yml")
        entry: dict[str, Any] = {
            "camera": index,
            "mapx_range": [float(mapx[valid].min()), float(mapx[valid].max())] if valid.any() else None,
            "mapy_range": [float(mapy[valid].min()), float(mapy[valid].max())] if valid.any() else None,
            "valid_px": int(valid.sum()),
            "valid_frac": round(float(valid.mean()), 6),
        }
        if args.weights_from:
            source = Path(args.weights_from) / f"camera_{index}" / "weight.bin"
            weight = read_weight(source)
            if weight.shape != (args.height, args.width):
                raise SystemExit(f"weight shape {weight.shape} != panorama size")
            conflict = int(((weight > 0.0) & (~valid)).sum())
            outside = int(((weight > 0.0) & (mapx < 0.0)).sum())
            positive_frac = float((weight > 0.0).mean())
            entry.update(
                {
                    "weight_source": str(source),
                    "weight_positive_frac": round(positive_frac, 6),
                    "weight_outside_new_valid_px": conflict,
                    "weight_outside_new_valid_frac": round(conflict / (args.height * args.width), 6),
                    "weight_where_map_invalid_px": outside,
                }
            )
            shutil.copy2(source, camera_dir / "weight.bin")
        else:
            np.save(camera_dir / "weight.npy", valid.astype(np.float32))
        cameras.append(entry)
        valid_masks.append(valid)
        print(
            f"camera {index}: valid {valid.mean()*100:.3f}%  "
            f"elapsed {time.time()-started:.1f}s",
            file=sys.stderr,
        )

    coverage = _coverage_stats(valid_masks)
    manifest = {
        "created": timestamp_iso(),
        "tool": "avm_proxy.py build",
        "calib_dir": str(Path(args.calib).resolve()),
        "out_dir": str(out.resolve()),
        "width": args.width,
        "height": args.height,
        "fov_h_deg": 360.0,
        "mode": "baseline" if args.baseline else ("sphere" if args.rho is not None else "bowl"),
        "h_m": args.h,
        "rho_const_m": args.rho,
        "rho_definition": (
            "inf (rotation only, byte-identical to geom)"

            if args.baseline
            else (
                f"rho = {args.rho} m for phi > 0 (constant-radius proxy), inf for phi <= 0"
                if args.rho is not None
                else f"rho = h / sin(phi) for phi > 0 (h = {args.h} m), inf for phi <= 0"
            )
        ),
        "sign_convention": "geom frame, +y down; bowl rows are phi > 0 (row >= H/2)",
        "translation": "p_cam = R_cw.T @ (rho*d - T_cw/1000)" if not args.baseline else "p_cam = R_cw.T @ d",
        "coverage": coverage,
        "cameras": cameras,
        "weights": {
            "copied_from": str(Path(args.weights_from).resolve()) if args.weights_from else None,
            "note": "weights are NOT re-solved for the proxy maps (per experiment instruction); see camera conflicts",
        },
        "valid_frac_total": round(float(np.mean([mask.mean() for mask in valid_masks])), 6),
        "elapsed_s": round(time.time() - started, 2),
    }
    atomic_write_json(out / "proxy_manifest.json", manifest)
    print(json.dumps({"coverage": coverage, "out": str(out)}, indent=1))
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    records = load_calib(args.calib)
    ok = True
    for record in records:
        index = int(record["camera"])
        ref = build_maps(record["intr"], record["extr"], args.width, args.height)
        got = build_maps_proxy(
            record["intr"],
            record["extr"],
            args.width,
            args.height,
            None,
            chunk_rows=args.chunk_rows,
            want_rho=True,
        )
        same_x = np.array_equal(ref[0].view(np.uint32), got["mapx"].view(np.uint32))
        same_y = np.array_equal(ref[1].view(np.uint32), got["mapy"].view(np.uint32))
        same_v = np.array_equal(ref[2], got["valid"])
        rho_floor = int(np.isfinite(got["rho"]).sum())
        ok &= same_x and same_y and same_v and rho_floor == 0
        print(
            f"camera {index}: mapx_identical={same_x} mapy_identical={same_y} "
            f"valid_identical={same_v} finite_rho_px={rho_floor}"
        )
    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="check the T_cw sign/unit convention")
    verify.add_argument("--calib", required=True)
    verify.add_argument("--json-out")
    verify.set_defaults(func=cmd_verify)

    build = sub.add_parser("build", help="write proxy LUTs, masks and rho maps")
    build.add_argument("--calib", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--h", type=float, default=None, help="bowl height below the virtual centre (m)")
    build.add_argument("--rho", type=float, default=None, help="constant-radius proxy (m)")
    build.add_argument("--baseline", action="store_true", help="h = infinity (geom.py mapping)")
    build.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    build.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    build.add_argument("--chunk-rows", type=int, default=128)
    build.add_argument("--weights-from", dest="weights_from", help="run dir whose weight.bin is copied verbatim")
    build.set_defaults(func=cmd_build)

    selfcheck = sub.add_parser("selfcheck", help="baseline must equal geom.build_maps")
    selfcheck.add_argument("--calib", required=True)
    selfcheck.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    selfcheck.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    selfcheck.add_argument("--chunk-rows", type=int, default=128)
    selfcheck.set_defaults(func=cmd_selfcheck)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
