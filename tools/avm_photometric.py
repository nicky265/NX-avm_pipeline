#!/usr/bin/env python3
"""Photometric fit/apply CLI.

Examples::

    python3 tools/avm_photometric.py fit \
        --frames hik-quad_gpu/data/audit-1840 \
        --geom-run avm_pipeline/20261204-1405_geom_v1 \
        --out avm_pipeline/20261204-1530_photometric_v1

    python3 tools/avm_photometric.py apply \
        --run avm_pipeline/20261204-1530_photometric_v1 \
        --frames hik-quad_gpu/data/fullres_frames \
        --out /tmp/avm-lib-test/photometric_frames
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import CAMERA_COUNT, get_logger  # noqa: E402
from photometric import load_frames, run_photometric  # noqa: E402
from vignette import apply_vignette_table, read_vignette  # noqa: E402

LOGGER = get_logger("avm_photometric")


def cmd_fit(args: argparse.Namespace) -> int:
    out, model, diag = run_photometric(
        args.frames,
        args.geom_run,
        args.out,
        ridge=args.ridge,
        max_samples=args.max_samples,
        estimate_disparity=not args.no_disparity,
    )
    print(f"photometric: {out}")
    print(f"  gains: {[round(v, 5) for v in diag['gains_luma_linear']]}")
    print(f"  closure: {diag['closure_residual']:.6g}")
    for entry in model["per_camera"]:
        coeff = entry["vignette_coeffs"]
        print(
            f"  cam{entry['camera']}: g={entry['gain_luma_linear']:.5f} "
            f"a2={coeff['a2']:.5f} a4={coeff['a4']:.5f} a6={coeff['a6']:.5f} "
            f"V(1)={entry['vignette_at_q']['1.0']:.4f}"
        )
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    run = Path(args.run)
    frames = load_frames(args.frames, CAMERA_COUNT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for camera, frame in enumerate(frames):
        table = read_vignette(run / f"camera_{camera}" / "vignette.bin")
        corrected = apply_vignette_table(frame, table)
        import cv2

        cv2.imwrite(str(out / f"cam{camera}.png"), corrected)
    print(f"applied photometric tables -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Joint gain+vignette fit/apply")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--frames", required=True)
    fit.add_argument("--geom-run", required=True, dest="geom_run")
    fit.add_argument("--out", required=True)
    fit.add_argument("--ridge", type=float, default=0.01)
    fit.add_argument("--max-samples", type=int, default=60000, dest="max_samples")
    fit.add_argument("--no-disparity", action="store_true")
    fit.set_defaults(func=cmd_fit)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--run", required=True)
    apply_parser.add_argument("--frames", required=True)
    apply_parser.add_argument("--out", required=True)
    apply_parser.set_defaults(func=cmd_apply)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
