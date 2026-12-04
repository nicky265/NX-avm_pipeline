#!/usr/bin/env python3
"""Build the motion-oriented N=32 deliverable run from the N=16 seamgain run.

Only the feather width changes; geometry (lut.bin/yml), gain.json and seam
paths are reused byte-for-byte.  Writes only:
  avm_pipeline/output/20261204-1725_seamgain32_v1/
plus scratch under _seamgain_work/n32/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
sys.path.insert(0, str(WORK))
import seamgain_core as sg  # noqa: E402
import seam_core as core  # noqa: E402
from common import sha256_file  # noqa: E402
from lutio import read_lut, write_weight  # noqa: E402
from pack import pack_run  # noqa: E402
from render import render  # noqa: E402

W, H = 3072, 768
N = 32
RUN_ID = "20261204-1725_seamgain32_v1"
SRC = Path("/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1")
GEOM = Path("/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1")
GAIN_RUN = Path("/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1")
OUT_ROOT = Path("/home/a1/hik-4/avm_pipeline/output")
RUN = OUT_ROOT / RUN_ID
SCRATCH = WORK / "n32"
STAGE = SCRATCH / "stage"

SEAM_PAIRS = ((1, 0), (0, 3), (3, 2), (2, 1))
METRIC_PAIRS = ((0, 3), (3, 2), (2, 1), (1, 0))


def break_hardlinks(root: Path) -> int:
    """pack_run hardlinks from the stage tree; make every payload file a private copy."""
    count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        tmp = path.with_name(path.name + ".relink.tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, path)
        count += 1
    return count


def main() -> int:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if STAGE.exists():
        shutil.rmtree(STAGE)
    if RUN.exists():
        raise SystemExit(f"refusing to overwrite existing {RUN}")

    geom = sg.load_geometry()
    paths_metrics = np.load(SRC / "seam_paths.npy").astype(np.float32)
    assert paths_metrics.shape == (H, 4), paths_metrics.shape
    order = [METRIC_PAIRS.index(tuple(p)) for p in SEAM_PAIRS]          # metrics -> internal
    paths = np.ascontiguousarray(paths_metrics[:, order])
    print("paths reordered, columns", [list(p) for p in SEAM_PAIRS], flush=True)

    chk = core.check_paths_on_valid(paths, geom["strict"])
    print("path validity:", chk, flush=True)
    assert chk["invalid_rows"] == 0

    weights, stats = core.synthesize_weights(
        geom["base"], paths, geom["strict"], geom["theta"], N, geom["x_eq"])
    weights = [w.astype(np.float32) for w in weights]
    core.assert_weights(weights, f"N={N}")
    print("weight stats:", {k: v for k, v in stats.items()
                            if k in ("pixels_one", "pixels_two", "pixels_many",
                                     "uncovered_pixels", "zero_camera_pixels",
                                     "sum_error_pixels", "path_rows_missing")}, flush=True)

    # ---- hard assertions (task) -----------------------------------------
    stack64 = np.stack(weights).astype(np.float64)
    total64 = stack64.sum(axis=0)
    max_sum_err = float(np.abs(total64 - 1.0).max())
    holes = int(np.count_nonzero(total64 < 1.0 - 1e-9))
    maps = [read_lut(str(GEOM / f"camera_{c}/lut.bin"))[0:2] for c in range(4)]
    map_valid = np.stack([(maps[c][0] >= 0.0) & (maps[c][1] >= 0.0) for c in range(4)])
    map_bad = int(np.count_nonzero((stack64 > 1e-6) & ~map_valid))
    neg = int(np.count_nonzero(stack64 < 0.0))
    gt1 = int(np.count_nonzero(stack64 > 1.0 + 1e-6))
    print(f"assert: max|sum-1|={max_sum_err:.3e} holes={holes} map_bad={map_bad} "
          f"neg={neg} gt1={gt1}", flush=True)
    assert max_sum_err <= 1e-6, max_sum_err
    assert holes == 0 and map_bad == 0 and neg == 0 and gt1 == 0

    # differences vs N=16 must stay inside the widened skirt (+-16 px around the path)
    n16 = np.stack([sg.read_weight(str(SRC / f"camera_{c}/weight.bin"))
                    for c in range(4)]).astype(np.float64)
    diff = np.abs(stack64 - n16).max(axis=0) > 0.0
    xgrid = np.arange(W, dtype=np.float64)[None, :]
    allowed = np.zeros((H, W), bool)
    count = geom["strict"].sum(axis=0)
    strict = geom["strict"]
    for index, (ca, cb) in enumerate(SEAM_PAIRS):
        pair = (count == 2) & strict[ca] & strict[cb]
        centre = paths[:, index].astype(np.float64)[:, None]
        allowed |= pair & (np.abs(xgrid - centre) <= (N / 2.0 + 0.75))
    outside = int(np.count_nonzero(diff & ~allowed))
    print(f"diff pixels vs N16: {int(diff.sum())}, outside +-16px skirt: {outside}", flush=True)
    assert outside == 0, outside
    np.savez_compressed(SCRATCH / "weights_n32.npz",
                        **{f"w{c}": weights[c] for c in range(4)})

    # ---- stage tree ------------------------------------------------------
    for camera in range(4):
        target = STAGE / f"camera_{camera}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("intrinsics.yml", "extrinsics.yml", "lut.bin"):
            shutil.copy2(GEOM / f"camera_{camera}" / name, target / name)
        write_weight(str(target / "weight.bin"), weights[camera], camera)
        shutil.copy2(SRC / f"camera_{camera}/gain.json", target / "gain.json")
    shutil.copy2(SRC / "gain.json", STAGE / "gain.json")
    shutil.copy2(SRC / "seam.json", STAGE / "seam.json")
    shutil.copy2(SRC / "seam_paths.npy", STAGE / "seam_paths.npy")

    pack_run(STAGE, OUT_ROOT, run_id=RUN_ID, tech="seamgain32", version=1,
             ramp=8.0, feather_n=N, calibration_src=str(GEOM), force=False)
    relinked = break_hardlinks(RUN)
    print("packed + re-linked", relinked, "files", flush=True)

    # ---- render both panos from their shipped run dirs (audit frames) ----
    frames = sg.load_frames()
    panos = {}
    for label, run_dir in (("N16", SRC), ("N32", RUN)):
        run_weights = [sg.read_weight(str(run_dir / f"camera_{c}/weight.bin"))
                       for c in range(4)]
        run_maps = [read_lut(str(run_dir / f"camera_{c}/lut.bin"))[0:2] for c in range(4)]
        run_gain = json.loads((run_dir / "gain.json").read_text(encoding="utf-8"))
        pano = render(frames, run_maps, run_weights, gains=run_gain)
        panos[label] = pano
        print(label, "pano", pano.shape, "mean", round(float(pano.mean()), 3), flush=True)
    np.savez_compressed(SCRATCH / "panos.npz", N16=panos["N16"], N32=panos["N32"])

    # ---- sha256 table for the manifest / answer --------------------------
    sha = {
        "lut_sha256": {f"camera_{c}/lut.bin": sha256_file(str(RUN / f"camera_{c}/lut.bin"))
                       for c in range(4)},
        "gain_json_sha256": sha256_file(str(RUN / "gain.json")),
        "seam_json_sha256": sha256_file(str(RUN / "seam.json")),
        "seam_paths_sha256": sha256_file(str(RUN / "seam_paths.npy")),
        "weight_sha256": {f"camera_{c}/weight.bin": sha256_file(str(RUN / f"camera_{c}/weight.bin"))
                          for c in range(4)},
    }
    (SCRATCH / "build_sha.json").write_text(json.dumps(sha, indent=1) + "\n", encoding="utf-8")

    # cross-check against motion-scout's N=32 trial weight (real file, reference only)
    trial = Path("/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1/runs/hardN32_gain")
    if trial.is_dir():
        for c in range(4):
            mine = (RUN / f"camera_{c}/weight.bin").read_bytes()
            theirs = (trial / f"camera_{c}/weight.bin").read_bytes()
            print(f"weight N32 cam{c} equal to motion trial: {mine == theirs}", flush=True)

    print("RUN", RUN, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
