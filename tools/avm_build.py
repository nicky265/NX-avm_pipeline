#!/usr/bin/env python3
"""Single-file CLI for the AVM calibration pipeline.

Subcommands::

    geom      build LUT + baseline weights from calibration YAML
    weights   build softmax ramp weights
    gain      estimate photometric gains from rendered camera panoramas
    seam      solve seam paths and bake seam weights
    pack      assemble a self-contained run directory
    selfcheck reproduce the shipped 2027 LUT/weights and compare a render

Run ``python3 avm_pipeline/tools/avm_build.py <cmd> --help`` for details.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    CAMERA_COUNT,
    DEFAULT_CORRIDOR_PX,
    DEFAULT_FEATHER_N,
    DEFAULT_RAMP_DEG,
    DEFAULT_SIGMA_DEG,
    GPU_STITCH_BIN,
    HIK_QUAD_GPU_DIR,
    PANORAMA_HEIGHT,
    PANORAMA_WIDTH,
    SEAM_PAIRS,
    SOURCE_ROI,
    atomic_write_json,
    atomic_write_npy,
    get_logger,
    md5_file,
    now_local,
    parse_run_id,
    timestamp_iso,
)
from energy import energy_terms  # noqa: E402
from gain import estimate_gain, write_gain_json  # noqa: E402
from geom import (  # noqa: E402
    build_maps,
    load_calib,
    seam_eq_locus_all,
    theta_field,
)
from lutio import read_lut, read_weight, write_lut, write_weight  # noqa: E402
from pack import pack_run  # noqa: E402
from photometric import run_photometric  # noqa: E402
from fieldfit import fit_field, materialize_field_run  # noqa: E402
from render import remap_roi, render, save_panorama  # noqa: E402
from seam import (  # noqa: E402
    band_from_weights,
    solve_seam,
    weights_from_seam,
)
from weights import (  # noqa: E402
    assert_weights_within_footprint,
    gauss_weights,
    normalize_weights,
    softmax_weights,
    theta_fields_from_calib,
    weight_stats,
)

LOGGER = get_logger("avm_build")


def _copy_calibration(calib_dir: Path, out_dir: Path) -> None:
    for camera in range(CAMERA_COUNT):
        source = calib_dir / f"camera_{camera}"
        destination = out_dir / f"camera_{camera}"
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml"):
            src = source / name
            dst = destination / name
            if not src.is_file():
                continue
            if src.resolve() == dst.resolve():
                continue  # weights --calib X --out X
            shutil.copy2(src, dst)


def _copy_if_exists(source: Path, destination: Path) -> None:
    """Copy *source* only when *destination* does not exist yet.

    Never overwrite generated calibration data: `geom --height 1166 --out X`
    followed by `weights --out X` must keep the 1166-row LUT.
    """
    if not source.is_file():
        return
    if destination.exists():
        LOGGER.warning("keeping existing %s (not overwriting from %s)", destination, source)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _load_panoramas(directory: str | Path) -> list[np.ndarray]:
    root = Path(directory)
    frames: list[np.ndarray] = []
    for camera in range(CAMERA_COUNT):
        candidates = [
            root / f"panorama_cam{camera}.png",
            root / f"pano_cam{camera}.png",
            root / f"cam{camera}.png",
            root / f"camera_{camera}.png",
        ]
        for candidate in candidates:
            if candidate.is_file():
                image = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
                if image is None:
                    raise OSError(f"cannot read {candidate}")
                frames.append(image)
                break
        else:
            raise FileNotFoundError(
                f"no panorama for camera {camera} in {root} (tried {candidates})"
            )
    return frames


def _load_valid_masks(primary: Path, fallback: Path | None = None) -> list[np.ndarray]:
    """Load per-camera `mapx>=0 and mapy>=0` masks for a run directory."""
    masks: list[np.ndarray] = []
    for camera in range(CAMERA_COUNT):
        candidates = [primary / f"camera_{camera}" / "lut.bin"]
        if fallback is not None:
            candidates.append(fallback / f"camera_{camera}" / "lut.bin")
        for candidate in candidates:
            if candidate.is_file():
                map_x, map_y, _, _ = read_lut(candidate)
                masks.append((map_x >= 0) & (map_y >= 0))
                break
        else:
            raise FileNotFoundError(f"no lut.bin for camera {camera} under {primary}")
    return masks


def _load_disparity(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    value = np.load(path)
    return np.asarray(value, dtype=np.float32)


def _load_weights_for_panoramas(directory: str | Path, calib: str | None) -> list[np.ndarray]:
    if calib:
        return [read_weight(Path(calib) / f"camera_{camera}" / "weight.bin") for camera in range(CAMERA_COUNT)]
    root = Path(directory)
    weights = []
    for camera in range(CAMERA_COUNT):
        candidate = root / f"weight_cam{camera}.bin"
        if not candidate.is_file():
            raise FileNotFoundError(f"{candidate} (or pass --calib)")
        weights.append(read_weight(candidate))
    return weights


def cmd_geom(args: argparse.Namespace) -> int:
    calib_dir = Path(args.calib)
    out_dir = Path(args.out)
    records = load_calib(calib_dir)
    _copy_calibration(calib_dir, out_dir)
    theta_fields = []
    valid_masks = []
    started = time.time()
    for record in records:
        camera = int(record["camera"])
        map_x, map_y, valid, theta_d = build_maps(
            record["intr"],
            record["extr"],
            args.width,
            args.height,
            chunk_rows=args.chunk_rows,
        )
        write_lut(out_dir / f"camera_{camera}" / "lut.bin", map_x, map_y, camera)
        valid_masks.append(valid)
        theta_fields.append(
            theta_field(
                record["intr"],
                record["extr"],
                args.width,
                args.height,
                chunk_rows=args.chunk_rows,
            )
        )
        LOGGER.info(
            "camera %d: valid=%d (%.2f%%), theta_d max=%.3f rad",
            camera,
            int(valid.sum()),
            100.0 * valid.mean(),
            float(np.nanmax(theta_d)) if np.any(np.isfinite(theta_d)) else 0.0,
        )
    baseline, stats = gauss_weights(
        theta_fields, sigma_deg=args.sigma, valid=valid_masks
    )
    baseline = normalize_weights(baseline)
    assert_weights_within_footprint(baseline, valid_masks)
    for camera in range(CAMERA_COUNT):
        write_weight(out_dir / f"camera_{camera}" / "weight.bin", baseline[camera], camera)
    LOGGER.info("geom finished in %.2f s; baseline %s", time.time() - started, stats)
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    calib_dir = Path(args.calib)
    out_dir = Path(args.out)
    valid_masks = _load_valid_masks(out_dir, calib_dir)
    height, width = valid_masks[0].shape
    if (args.width, args.height) != (width, height):
        LOGGER.info(
            "weights: using existing LUT size %dx%d (requested %dx%d)",
            width,
            height,
            args.width,
            args.height,
        )
        args.width, args.height = width, height
    fields, records = theta_fields_from_calib(calib_dir, args.width, args.height)
    weights, stats = softmax_weights(
        fields, ramp_deg=args.ramp, trunc=args.trunc, valid=valid_masks
    )
    assert_weights_within_footprint(weights, valid_masks)
    _copy_calibration(calib_dir, out_dir)
    for camera in range(CAMERA_COUNT):
        write_weight(out_dir / f"camera_{camera}" / "weight.bin", weights[camera], camera)
        _copy_if_exists(
            calib_dir / f"camera_{camera}" / "lut.bin",
            out_dir / f"camera_{camera}" / "lut.bin",
        )
    atomic_write_json(
        out_dir / "weight_stats.json",
        {"ramp_deg": args.ramp, "trunc": args.trunc, "stats": stats, **weight_stats(weights)},
    )
    LOGGER.info("weights ramp=%.3f: %s", args.ramp, stats)
    return 0


def cmd_gain(args: argparse.Namespace) -> int:
    panoramas = _load_panoramas(args.panoramas)
    weights = _load_weights_for_panoramas(args.panoramas, args.calib)
    gains, diag = estimate_gain(
        panoramas,
        weights,
        ramp_deg=args.ramp,
        disparity=_load_disparity(args.disparity),
        band_w_min=args.band_min,
    )
    out_dir = Path(args.out)
    inputs = {
        "calibration": args.calib or "",
        "frames": str(Path(args.panoramas).resolve()),
        "band_ramp_deg": float(args.ramp),
    }
    if not diag["accepted"]:
        atomic_write_json(
            out_dir / "gain_rejected.json",
            {"inputs": inputs, "diag": diag},
        )
        LOGGER.error(
            "gain rejected (status=%s, closure=%s); no gain.json written",
            diag["status"],
            diag["closure_residual"],
        )
        return 2
    payload = write_gain_json(
        out_dir / "gain.json", gains, diag=diag, inputs=inputs
    )
    for camera in range(CAMERA_COUNT):
        camera_payload = dict(payload)
        camera_payload["per_camera"] = [payload["per_camera"][camera]]
        checksum_body = {k: v for k, v in camera_payload.items() if k != "checksum"}
        from common import canonical_json_bytes, sha256_bytes

        camera_payload["checksum"] = "sha256:" + sha256_bytes(
            canonical_json_bytes(checksum_body)
        )
        atomic_write_json(out_dir / f"camera_{camera}" / "gain.json", camera_payload)
    LOGGER.info("gain status=%s closure=%.4f", diag["status"], diag["closure_residual"])
    return 0 if diag["accepted"] else 2


def cmd_seam(args: argparse.Namespace) -> int:
    calib_dir = Path(args.calib)
    out_dir = Path(args.out)
    fields, records = theta_fields_from_calib(calib_dir, args.width, args.height)
    base, _ = softmax_weights(fields, ramp_deg=args.ramp)
    bands = [band_from_weights(base, index, args.band_min) for index in range(len(SEAM_PAIRS))]
    x_eq, tilt = seam_eq_locus_all(
        [record["intr"] for record in records],
        [record["extr"] for record in records],
        args.width,
        args.height,
    )
    if args.panoramas:
        panoramas = _load_panoramas(args.panoramas)
        disparity = _load_disparity(args.disparity)
        energies = [
            energy_terms(
                panoramas[camera_a],
                panoramas[camera_b],
                disparity=disparity,
            )["energy"]
            for camera_a, camera_b in SEAM_PAIRS
        ]
    else:
        energies = [np.zeros((args.height, args.width), dtype=np.float32) for _ in SEAM_PAIRS]
    paths, diag = solve_seam(
        energies,
        bands,
        x_eq,
        N=args.feather,
        lam=args.lam,
        kappa=args.kappa,
        corridor=args.corridor,
        return_diag=True,
    )
    weights, weight_diag = weights_from_seam(
        base,
        paths,
        N=args.feather,
        valid=[weight > 0.0 for weight in base],
        theta_fields=fields,
        return_diag=True,
    )
    seam_valid = _load_valid_masks(out_dir, calib_dir)
    assert_weights_within_footprint(weights, seam_valid)
    _copy_calibration(calib_dir, out_dir)
    for camera in range(CAMERA_COUNT):
        write_weight(out_dir / f"camera_{camera}" / "weight.bin", weights[camera], camera)
        _copy_if_exists(
            calib_dir / f"camera_{camera}" / "lut.bin",
            out_dir / f"camera_{camera}" / "lut.bin",
        )
    atomic_write_npy(out_dir / "seam_paths.npy", paths)
    seam_payload = {
        "version": 1,
        "out_width": int(args.width),
        "out_height": int(args.height),
        "feather_px": int(args.feather),
        "dp": {
            "lambda": float(args.lam),
            "kappa": float(args.kappa),
            "corridor_px": int(args.corridor),
            "sigma_d_px": 24.0,
            "weights": [0.4, 0.4, 0.2],
        },
        "seams": [
            {
                "pair": list(pair),
                "x_eq_top": float(x_eq[0, index]),
                "x_eq_bottom": float(x_eq[-1, index]),
                "path_npy": "seam_paths.npy",
                "path_row": int(index),
                "band_w_min": float(args.band_min),
                "swing_px": float(diag[index]["swing_px"]),
            }
            for index, pair in enumerate(SEAM_PAIRS)
        ],
        "diagnostics": {
            "paths": [
                {key: value for key, value in item.items() if key != "path"}
                for item in diag
            ],
            "weights": weight_diag,
        },
        "created": timestamp_iso(),
    }
    atomic_write_json(out_dir / "seam.json", seam_payload)
    LOGGER.info("seam: %s", weight_diag)
    return 0


def cmd_field(args: argparse.Namespace) -> int:
    started = time.time()
    frames = args.frames[0] if len(args.frames) == 1 else args.frames
    model, diag = fit_field(
        frames,
        args.geom_run,
        max_samples=args.max_samples,
        estimate_disparity=not args.no_disparity,
        dataset=args.dataset,
    )
    out = materialize_field_run(
        args.out,
        args.geom_run,
        model,
        models={args.dataset: model},
        primary_dataset=args.dataset,
        gain_json=args.gain_json,
        run_id=Path(args.out).name,
    )
    print(f"field: {out} ({time.time() - started:.2f}s)")
    print(f"  gains: {[round(v, 6) for v in diag['gains_luma_linear']]}")
    print(f"  closure: {diag['closure_residual']:.6g} shrink={diag['shrink']:.6g}")
    return 0


def cmd_photometric(args: argparse.Namespace) -> int:
    started = time.time()
    out, model, diag = run_photometric(
        args.frames,
        args.geom_run,
        args.out,
        ridge=args.ridge,
        max_samples=args.max_samples,
        estimate_disparity=not args.no_disparity,
    )
    print(f"photometric: {out} ({time.time() - started:.2f}s)")
    print(f"  gains: {[round(v, 6) for v in diag['gains_luma_linear']]}")
    print(f"  closure: {diag['closure_residual']:.6g}")
    for entry in model["per_camera"]:
        coeff = entry["vignette_coeffs"]
        print(
            f"  cam{entry['camera']}: g={entry['gain_luma_linear']:.6f} "
            f"a2={coeff['a2']:.6f} a4={coeff['a4']:.6f} a6={coeff['a6']:.6f} "
            f"V(1)={entry['vignette_at_q']['1.0']:.5f}"
        )
    print(f"  tables: {[str(out / f'camera_{k}' / 'vignette.bin') for k in range(4)]}")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    destination = pack_run(
        src_dir=args.src,
        out_root=args.out_root,
        run_id=args.run_id,
        tech=args.tech,
        version=args.version,
        ramp=args.ramp,
        feather_n=args.feather,
        calibration_src=args.calibration_src,
        force=args.force,
    )
    print(destination)
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    calib_dir = Path(args.calib)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"calib": str(calib_dir), "tmp": str(tmp)}

    # 1. byte-identical lutio round-trip.
    roundtrip: dict[str, Any] = {}
    for kind in ("lut", "weight"):
        source = calib_dir / "camera_0" / f"{kind}.bin"
        if kind == "lut":
            map_x, map_y, header, _ = read_lut(source)
            target = tmp / "roundtrip" / "camera_0" / "lut.bin"
            write_lut(target, map_x, map_y, 0)
            after_x, after_y, after_header, _ = read_lut(target)
            roundtrip[kind] = {
                "source_md5": md5_file(source),
                "written_md5": md5_file(target),
                "byte_identical": md5_file(source) == md5_file(target),
                "header": header,
                "data_identical": bool(
                    np.array_equal(map_x, after_x) and np.array_equal(map_y, after_y)
                ),
            }
        else:
            weight = read_weight(source)
            target = tmp / "roundtrip" / "camera_0" / "weight.bin"
            write_weight(target, weight, 0)
            roundtrip[kind] = {
                "source_md5": md5_file(source),
                "written_md5": md5_file(target),
                "byte_identical": md5_file(source) == md5_file(target),
                "data_identical": bool(np.array_equal(weight, read_weight(target))),
            }
    summary["roundtrip"] = roundtrip

    # 2. geometry vs shipped master LUT.
    records = load_calib(calib_dir)
    record = records[0]
    map_x, map_y, valid, _ = build_maps(
        record["intr"], record["extr"], args.width, args.height
    )
    shipped_x, shipped_y, shipped_header, _ = read_lut(calib_dir / "camera_0" / "lut.bin")
    geometry: dict[str, Any] = {}
    for label, low, high in (("top", 0, args.height // 2), ("bottom", args.height // 2, args.height)):
        mine_valid = (map_x[low:high] >= 0) & (map_y[low:high] >= 0)
        shipped_valid = (shipped_x[low:high] >= 0) & (shipped_y[low:high] >= 0)
        common = mine_valid & shipped_valid
        geometry[label] = {
            "valid_mine": int(mine_valid.sum()),
            "valid_shipped": int(shipped_valid.sum()),
            "mask_diff_pixels": int(np.count_nonzero(mine_valid != shipped_valid)),
            "max_abs_dx": float(np.abs(map_x[low:high][common] - shipped_x[low:high][common]).max())
            if common.any()
            else 0.0,
            "max_abs_dy": float(np.abs(map_y[low:high][common] - shipped_y[low:high][common]).max())
            if common.any()
            else 0.0,
        }
    summary["geometry"] = geometry

    # 3. weights vs shipped ramp8.
    fields = [
        theta_field(r["intr"], r["extr"], args.width, args.height)
        for r in records
    ]
    weights, stats = softmax_weights(fields, ramp_deg=args.ramp)
    ramp_dir = Path(args.ramp_calib or f"{calib_dir}_ramp8")
    weight_report: dict[str, Any] = {"stats": stats, "ship_dir": str(ramp_dir)}
    top_values: list[float] = []
    bottom_values: list[float] = []
    if (ramp_dir / "camera_0" / "weight.bin").is_file():
        for camera in range(CAMERA_COUNT):
            shipped = read_weight(ramp_dir / f"camera_{camera}" / "weight.bin")
            difference = np.abs(weights[camera] - shipped)
            top_values.append(float(difference[: args.height // 2].max()))
            bottom_values.append(float(difference[args.height // 2 :].max()))
    weight_report.update(
        {
            "max_abs_diff_top": max(top_values) if top_values else None,
            "max_abs_diff_bottom": max(bottom_values) if bottom_values else None,
            "max_abs_diff_all": max(top_values + bottom_values) if top_values else None,
            "shipped_stats": weight_stats(
                [read_weight(ramp_dir / f"camera_{camera}" / "weight.bin") for camera in range(CAMERA_COUNT)]
            )
            if all((ramp_dir / f"camera_{camera}" / "weight.bin").is_file() for camera in range(CAMERA_COUNT))
            else None,
        }
    )
    summary["weights"] = weight_report

    # 4. optional render comparison against the C++ stitcher.
    if args.frames:
        render_report: dict[str, Any] = {}
        frame_dir = tmp / "frames1840"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for camera in range(CAMERA_COUNT):
            full = cv2.imread(str(Path(args.frames) / f"cam{camera}.png"), cv2.IMREAD_COLOR)
            if full is None:
                raise OSError(f"cannot read cam{camera}.png")
            roi = remap_roi(full, calib_dir, camera=camera)
            cv2.imwrite(str(frame_dir / f"cam{camera}.png"), roi)
            frames.append(roi)
        maps = []
        shipped_weights = []
        for camera in range(CAMERA_COUNT):
            map_x, map_y, _, _ = read_lut(calib_dir / f"camera_{camera}" / "lut.bin")
            maps.append((map_x, map_y))
            shipped_weights.append(read_weight(calib_dir / f"camera_{camera}" / "weight.bin"))
        started = time.time()
        panorama = render(frames, maps, shipped_weights)
        render_report["numpy_render_s"] = time.time() - started
        gpu_path = Path(args.gpu_out) if args.gpu_out else tmp / "gpu.png"
        if GPU_STITCH_BIN.is_file() and not args.no_gpu:
            command = [
                str(GPU_STITCH_BIN),
                "--calib",
                str(calib_dir),
                "--input",
                str(frame_dir),
                "--out",
                str(gpu_path),
            ]
            result = subprocess.run(
                command, cwd=str(HIK_QUAD_GPU_DIR), capture_output=True, text=True
            )
            render_report["gpu_command"] = " ".join(command)
            render_report["gpu_returncode"] = result.returncode
            render_report["gpu_stdout"] = result.stdout.strip()
            render_report["gpu_stderr"] = result.stderr.strip()
        if gpu_path.is_file():
            gpu = cv2.imread(str(gpu_path), cv2.IMREAD_COLOR)
            difference = np.abs(panorama.astype(np.int16) - gpu.astype(np.int16))
            mse = float(np.mean(difference.astype(np.float64) ** 2))
            psnr = float(10.0 * np.log10(255.0**2 / mse)) if mse > 0 else 99.0
            render_report.update(
                {
                    "shape": list(panorama.shape),
                    "psnr_db": psnr,
                    "mean_abs_diff": float(difference.mean()),
                    "p99_abs_diff": float(np.percentile(difference, 99)),
                    "max_abs_diff": int(difference.max()),
                    "nonzero_diff_pixels": int(np.count_nonzero(difference)),
                }
            )
        summary["render"] = render_report

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    geom = subparsers.add_parser("geom", help="build LUT + baseline weights")
    geom.add_argument("--calib", required=True)
    geom.add_argument("--out", required=True)
    geom.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    geom.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    geom.add_argument("--sigma", type=float, default=DEFAULT_SIGMA_DEG)
    geom.add_argument("--chunk-rows", type=int, default=128)
    geom.set_defaults(func=cmd_geom)

    weights = subparsers.add_parser("weights", help="build softmax ramp weights")
    weights.add_argument("--calib", required=True)
    weights.add_argument("--out", required=True)
    weights.add_argument("--ramp", type=float, default=DEFAULT_RAMP_DEG)
    weights.add_argument("--trunc", type=float, default=1e-3)
    weights.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    weights.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    weights.set_defaults(func=cmd_weights)

    gain = subparsers.add_parser("gain", help="estimate photometric gains")
    gain.add_argument("--panoramas", required=True)
    gain.add_argument("--out", required=True)
    gain.add_argument("--calib")
    gain.add_argument("--disparity")
    gain.add_argument("--ramp", type=float, default=DEFAULT_RAMP_DEG)
    gain.add_argument("--band-min", type=float, default=0.02)
    gain.set_defaults(func=cmd_gain)

    seam = subparsers.add_parser("seam", help="solve seam paths and bake weights")
    seam.add_argument("--calib", required=True)
    seam.add_argument("--out", required=True)
    seam.add_argument("--panoramas")
    seam.add_argument("--disparity")
    seam.add_argument("--N", "--feather", dest="feather", type=int, default=DEFAULT_FEATHER_N)
    seam.add_argument("--lam", type=float, default=0.05)
    seam.add_argument("--kappa", type=float, default=0.05)
    seam.add_argument("--corridor", type=int, default=DEFAULT_CORRIDOR_PX)
    seam.add_argument("--ramp", type=float, default=DEFAULT_RAMP_DEG)
    seam.add_argument("--band-min", type=float, default=0.05)
    seam.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    seam.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    seam.set_defaults(func=cmd_seam)

    photometric = subparsers.add_parser(
        "photometric", help="jointly fit global gain + radial vignette")
    photometric.add_argument("--frames", required=True,
                             help="directory with cam0.png..cam3.png")
    photometric.add_argument("--geom-run", required=True, dest="geom_run",
                             help="geometry run with LUT/weights")
    photometric.add_argument("--out", required=True)
    photometric.add_argument("--ridge", type=float, default=0.01)
    photometric.add_argument("--max-samples", type=int, default=60000,
                             dest="max_samples")
    photometric.add_argument("--no-disparity", action="store_true",
                             help="fit on the whole band without far-field block mask")
    photometric.set_defaults(func=cmd_photometric)

    field = subparsers.add_parser(
        "field", help="jointly fit a 4x4 smooth 2-D gain field (PFLD)")
    field.add_argument("--frames", required=True, nargs="+",
                       help="one frame dir, or a list of frame-set dirs")
    field.add_argument("--geom-run", required=True, dest="geom_run")
    field.add_argument("--out", required=True)
    field.add_argument("--dataset", default="audit-1840")
    field.add_argument("--gain-json", default=None, dest="gain_json")
    field.add_argument("--max-samples", type=int, default=20000,
                       dest="max_samples")
    field.add_argument("--no-disparity", action="store_true")
    field.set_defaults(func=cmd_field)

    pack = subparsers.add_parser("pack", help="assemble a self-contained run")
    pack.add_argument("--src", required=True)
    pack.add_argument("--run-id")
    pack.add_argument("--out-root", default=str(SRC_DIR.parent))
    pack.add_argument("--tech", default="base")
    pack.add_argument("--version", type=int, default=1)
    pack.add_argument("--ramp", type=float, default=DEFAULT_RAMP_DEG)
    pack.add_argument("--feather", type=int, default=DEFAULT_FEATHER_N)
    pack.add_argument("--calibration-src")
    pack.add_argument("--force", action="store_true")
    pack.set_defaults(func=cmd_pack)

    selfcheck = subparsers.add_parser("selfcheck", help="reproduce shipped results")
    selfcheck.add_argument("--calib", default=str(Path("/home/a1/hik-4/Calibration/2027-12-4_1_1840")))
    selfcheck.add_argument("--ramp-calib")
    selfcheck.add_argument("--frames")
    selfcheck.add_argument("--tmp", default=str(Path("/tmp/avm-lib-test")))
    selfcheck.add_argument("--ramp", type=float, default=DEFAULT_RAMP_DEG)
    selfcheck.add_argument("--width", type=int, default=PANORAMA_WIDTH)
    selfcheck.add_argument("--height", type=int, default=PANORAMA_HEIGHT)
    selfcheck.add_argument("--gpu-out")
    selfcheck.add_argument("--no-gpu", action="store_true")
    selfcheck.set_defaults(func=cmd_selfcheck)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
