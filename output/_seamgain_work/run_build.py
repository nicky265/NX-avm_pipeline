#!/usr/bin/env python3
"""Driver: gain panoramas -> gain-domain seam solve -> 3 candidate runs.

Stages:
    panoramas   render per-camera gain / no-gain panoramas and soft variants
    solve       build Ec/Eg/Ed on gain images, solve 4 seam variants, knife stats
    runs        pack <stamp>_seamgain_v1, _ramp4gain_v1, _ramp6gain_v1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
sys.path.insert(0, str(WORK))

import seamgain_core as sg  # noqa: E402

W, H = sg.W, sg.H
STAMP_FILE = WORK / "stamp.txt"


def stage_panoramas() -> dict:
    started = time.time()
    geom = sg.load_geometry()
    frames = sg.load_frames()
    gains = sg.gain_payload()
    onehot = sg.onehot_weights(geom["maps"], geom["strict"])
    per_camera_gain = sg.render_camera_panoramas(frames, geom["maps"], geom["strict"], gains)
    per_camera_nogain = sg.render_camera_panoramas(frames, geom["maps"], geom["strict"], None)

    ramp = {}
    for ramp_deg in (4.0, 6.0, 8.0):
        weights, stats = sg.softmax_weights(geom["theta"], ramp_deg=ramp_deg)
        ramp[ramp_deg] = (weights, stats)
        print(f"ramp {ramp_deg}: {stats}", flush=True)

    pano_geom = sg.render(frames, geom["maps"], ramp[8.0][0])
    pano_r6g = sg.render(frames, geom["maps"], ramp[6.0][0], gains=gains)
    pano_r4g = sg.render(frames, geom["maps"], ramp[4.0][0], gains=gains)

    np.savez_compressed(
        WORK / "panoramas.npz",
        per_camera_gain=np.stack(per_camera_gain),
        per_camera_nogain=np.stack(per_camera_nogain),
        pano_geom_v1=pano_geom,
        pano_ramp6gain=pano_r6g,
        pano_ramp4gain=pano_r4g,
        ramp4=np.stack(ramp[4.0][0]),
        ramp6=np.stack(ramp[6.0][0]),
    )
    for name, pano in (("geom_v1", pano_geom), ("ramp6gain", pano_r6g),
                       ("ramp4gain", pano_r4g)):
        cv2.imwrite(str(WORK / f"pano_{name}.png"), pano)
    for camera in range(4):
        cv2.imwrite(str(WORK / f"percam_gain_{camera}.png"), per_camera_gain[camera])
        cv2.imwrite(str(WORK / f"percam_nogain_{camera}.png"), per_camera_nogain[camera])

    report = {
        "stage": "panoramas",
        "seconds": round(time.time() - started, 2),
        "ramp_stats": {str(k): v[1] for k, v in ramp.items()},
    }
    (WORK / "stage_panoramas.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return report


def _load_panoramas() -> dict:
    data = np.load(WORK / "panoramas.npz")
    return {key: data[key] for key in data.files}


def stage_solve() -> dict:
    started = time.time()
    geom = sg.load_geometry()
    panos = _load_panoramas()
    gain_layers = sg.gray_layers(list(panos["per_camera_gain"]), geom["strict"])
    nogain_layers = sg.gray_layers(list(panos["per_camera_nogain"]), geom["strict"])
    energy = sg.build_energy(gain_layers, geom["strict"], geom["base"])

    # reference measurements (pre gain / pre re-solve)
    old_paths_eval = np.load("/home/a1/hik-4/avm_pipeline/output/20261204-1505_seam_v1/seam_paths.npy")
    metrics_pairs = [(0, 3), (3, 2), (2, 1), (1, 0)]
    source = [tuple(p) for p in sg.SEAM_PAIRS]
    order = [metrics_pairs.index(tuple(p)) for p in sg.SEAM_PAIRS]
    old_paths = old_paths_eval[:, order].astype(np.float32)   # SEAM_PAIRS order
    x_eq = geom["x_eq"]
    ref = {
        "x_eq_nogain": sg.knife_stats(x_eq, nogain_layers, geom["strict"], 16, x_eq),
        "x_eq_gain": sg.knife_stats(x_eq, gain_layers, geom["strict"], 16, x_eq),
        "old_seam_nogain": sg.knife_stats(old_paths, nogain_layers, geom["strict"], 16, x_eq),
        "old_seam_gain": sg.knife_stats(old_paths, gain_layers, geom["strict"], 16, x_eq),
    }

    variants = []
    for corridor in sg.CORRIDORS:
        for N in sg.FEATHERS:
            name = f"c{corridor}_N{N}"
            paths, diags = sg.solve_variant(energy, energy, x_eq, geom["strict"], corridor, N)
            knife = sg.knife_stats(paths, gain_layers, geom["strict"], N, x_eq)
            variants.append({
                "name": name,
                "corridor_px": corridor,
                "feather_N": N,
                "paths": paths,
                "diags": diags,
                "knife": knife,
                "mean_abs_dev_px": float(np.mean([d["mean_abs_dev_px"] for d in diags])),
                "excluded_rows": int(sum(d["excluded_rows"] for d in diags)),
            })
            print(name, "knife", knife["near"],
                  "dev", round(variants[-1]["mean_abs_dev_px"], 2), flush=True)

    # selection: min pooled p95, tie-break min mean |offset|
    # tie-break: on an exact (p95, offset) tie prefer the wider feather: the
    # N=8/N=16 solutions landed on the same path here, and the earlier N scan
    # showed N>=16 is the safer blend (M1/M2 improve, step spreads over more px).
    ranked = sorted(variants, key=lambda v: (v["knife"]["near"]["p95"] or 1e9,
                                             v["mean_abs_dev_px"],
                                             -v["feather_N"]))
    best = ranked[0]
    ranking = [{"name": v["name"], "near_p95": v["knife"]["near"]["p95"],
                "cut_p95": v["knife"]["cut"]["p95"],
                "max": v["knife"]["near"]["max"],
                "rows_gt30": v["knife"]["near"]["rows_gt30"],
                "mean_abs_dev_px": v["mean_abs_dev_px"],
                "excluded_rows": v["excluded_rows"]} for v in ranked]

    # save the selected paths and all variant paths (SEAM_PAIRS order)
    save = {}
    for variant in variants:
        save[f"paths_{variant['name']}"] = variant["paths"]
    np.savez_compressed(WORK / "variant_paths.npz", **save)

    report = {
        "stage": "solve",
        "seconds": round(time.time() - started, 2),
        "frame_set": str(sg.AUDIT),
        "band_w_min": sg.BAND_W_MIN,
        "lam": sg.LAM,
        "kappa": sg.KAPPA,
        "sigma_d": sg.SIGMA_D,
        "energy_weights": list(sg.ENERGY_W),
        "reference": ref,
        "variants": [{
            "name": v["name"],
            "corridor_px": v["corridor_px"],
            "feather_N": v["feather_N"],
            "mean_abs_dev_px": v["mean_abs_dev_px"],
            "excluded_rows": v["excluded_rows"],
            "knife": v["knife"],
            "seams": [{key: (value if not isinstance(value, np.ndarray) else None)
                       for key, value in d.items() if key != "runs"} for d in v["diags"]],
        } for v in variants],
        "ranking": ranking,
        "selected": best["name"],
        "selection_rule": "minimum pooled along-seam knife p95 (equals: minimum mean |path-x_eq|, then wider feather N)",
    }
    (WORK / "solve_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("SELECTED", best["name"], flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["panoramas", "solve", "runs"])
    args = parser.parse_args()
    if args.stage == "panoramas":
        stage_panoramas()
    elif args.stage == "solve":
        stage_solve()
    else:
        stage_runs()
    return 0




# ---------------------------------------------------------------------------
# stage: pack the three candidate runs
# ---------------------------------------------------------------------------
def _stage_common(stage: Path, weights) -> None:
    import shutil
    if stage.exists():
        shutil.rmtree(stage)
    sg.copy_calibration(stage)
    for camera in range(4):
        sg.write_weight(stage / f"camera_{camera}" / "weight.bin",
                        weights[camera], camera)
    sg.attach_gain(stage, sg.gain_payload())


def _lut_hashes() -> dict:
    return {f"camera_{c}/lut.bin": sg.sha256_file(str(sg.GEOM / f"camera_{c}/lut.bin"))
            for c in range(4)}


def stage_runs() -> dict:
    import json as _json
    import time as _time

    geom = sg.load_geometry()
    report = _json.loads((WORK / "solve_report.json").read_text())
    selected = report["selected"]
    variants = {v["name"]: v for v in report["variants"]}
    variant = variants[selected]
    paths = np.load(WORK / "variant_paths.npz")[f"paths_{selected}"]
    panos = np.load(WORK / "panoramas.npz")
    weights_ramp4 = list(panos["ramp4"].astype(np.float32))
    weights_ramp6 = list(panos["ramp6"].astype(np.float32))
    stamp = _time.strftime("%Y%m%d-%H%M")
    print("stamp", stamp, flush=True)

    geometry_extras = {
        "lut_source_run": str(sg.GEOM),
        "lut_sha256": _lut_hashes(),
        "geometry_unchanged": True,
        "lut_byte_identical_to_geom_v1": True,
        "note": "lut.bin / intrinsics.yml / extrinsics.yml copied byte-for-byte from "
                "20261204-1405_geom_v1; only weight.bin and gain.json are new.",
    }
    gain = sg.gain_payload()
    gain_extras = {
        "source_run": str(sg.GAIN_RUN),
        "gain_json_sha256": sg.sha256_file(str(sg.GAIN_RUN / "gain.json")),
        "applied_gain_bgr_linear": {
            str(entry["camera"]): entry["gain_bgr_linear"]
            for entry in gain["per_camera"]
        },
        "closure_residual_bgr": gain.get("diagnostics", {}).get("closure_residual_bgr"),
        "closure_residual_luma": gain.get("diagnostics", {}).get("closure_residual_luma"),
        "values_changed": False,
        "note": "calibrated product; applied multiplicatively by render.py; no value edited.",
    }

    runs = {}

    # --- seamgain ---------------------------------------------------------
    weights_seam, wstats = sg.build_seam_weights(
        paths, geom["strict"], geom["theta"], geom["base"], geom["x_eq"],
        variant["feather_N"])
    weights_seam = [w.astype(np.float32) for w in weights_seam]
    seam_assert = sg.weight_assertions(weights_seam, geom["maps"])
    if seam_assert["map_invalid_where_weight_positive"] or seam_assert["holes"]:
        raise AssertionError(f"seamgain weights invalid: {seam_assert}")

    stage = WORK / "stage_seamgain"
    _stage_common(stage, weights_seam)

    target_pairs = [(0, 3), (3, 2), (2, 1), (1, 0)]
    order = [sg.SEAM_PAIRS.index(tuple(p)) for p in target_pairs]
    paths_eval = np.ascontiguousarray(paths[:, order].astype(np.float32))
    np.save(stage / "seam_paths.npy", paths_eval)
    seam_rows = []
    for row, pair in enumerate(target_pairs):
        diag = variant["seams"][sg.SEAM_PAIRS.index(tuple(pair))]
        knife = variant["knife"]["per_seam"][sg.SEAM_PAIRS.index(tuple(pair))]
        seam_rows.append({
            "pair": list(pair),
            "path_row": row,
            "x_eq_top": diag["x_eq_top"],
            "x_eq_bottom": diag["x_eq_bottom"],
            "path_top": diag["path_top"],
            "path_bottom": diag["path_bottom"],
            "path_median": diag["path_median"],
            "path_min": diag["path_min"],
            "path_max": diag["path_max"],
            "swing_px": diag["swing_px"],
            "mean_offset_px": diag["mean_offset_px"],
            "mean_abs_dev_px": diag["mean_abs_dev_px"],
            "rows_with_inset_run": diag.get("rows_with_inset_run", 0),
            "knife_near_p50": knife["near"]["p50"],
            "knife_near_p95": knife["near"]["p95"],
            "knife_near_max": knife["near"]["max"],
            "knife_near_rows_gt30": knife["near"]["rows_gt30"],
            "knife_cut_p95": knife["cut"]["p95"],
        })
    seam_payload = {
        "version": 1,
        "out_width": W,
        "out_height": H,
        "feather_px": variant["feather_N"],
        "mode": "dp_on_gain",
        "column_order": {
            "pairs": [list(p) for p in target_pairs],
            "source": "metrics.compute_seams cyclic panorama order starting at cam0",
        },
        "dp": {
            "corridor_px": variant["corridor_px"],
            "lambda": sg.LAM,
            "kappa": sg.KAPPA,
            "sigma_d_px": sg.SIGMA_D,
            "energy_weights": list(sg.ENERGY_W),
            "band_w_min": sg.BAND_W_MIN,
            "path_source": "strict-valid DP on gain-applied per-camera panoramas "
                           "(Ec/Eg/Ed recomputed after gain)",
            "variant_selected": selected,
            "variant_ranking": report["ranking"],
        },
        "seams": seam_rows,
        "diagnostics": {
            "knife_stats": {
                "near": variant["knife"]["near"],
                "cut": variant["knife"]["cut"],
                "definition": {
                    "near": "nearest columns across the seam centre: "
                            "|I_a(round(xs)-1) - I_b(round(xs)+1)|",
                    "cut": "nearest pure-camera columns outside the N px feather: "
                           "|I_a(floor(xs-N/2)-1) - I_b(ceil(xs+N/2)+1)|",
                },
            },
            "weights": wstats,
        },
        "created": sg.timestamp_iso(),
    }
    sg.atomic_write_json(stage / "seam.json", seam_payload)

    run_id = f"{stamp}_seamgain_v1"
    destination = sg.pack_run(str(stage), str(sg.OUT_ROOT), run_id=run_id,
                              tech="seamgain", version=1, ramp=8.0,
                              feather_n=variant["feather_N"],
                              calibration_src=str(sg.GEOM), force=True)
    extras = {
        "calibration_src_run": str(sg.GEOM),
        "geometry": geometry_extras,
        "gain": gain_extras,
        "weights": {"scheme": "dp seam feather on ramp8 soft base",
                    "feather_N": variant["feather_N"],
                    "assertions": seam_assert,
                    "diagnostics": wstats},
        "seam": {
            "mode": "dp_on_gain",
            "selected_variant": selected,
            "corridor_px": variant["corridor_px"],
            "feather_N": variant["feather_N"],
            "selection_rule": report["selection_rule"],
            "variant_ranking": report["ranking"],
            "column_order_pairs": [list(p) for p in target_pairs],
            "seam_paths_sha256": sg.sha256_file(str(Path(destination) / "seam_paths.npy")),
            "knife_stats": {"near": variant["knife"]["near"],
                            "cut": variant["knife"]["cut"]},
        },
        "seam_mode_note": "dp seam re-solved on the gain-applied photometric domain",
    }
    sg.finalize_manifest(Path(destination), extras)
    runs[run_id] = {"path": str(destination), "weights": "seam", "assertions": seam_assert,
                    "feather_N": variant["feather_N"]}

    # --- ramp4gain / ramp6gain -------------------------------------------
    for ramp_deg, weights, tech in ((4.0, weights_ramp4, "ramp4gain"),
                                    (6.0, weights_ramp6, "ramp6gain")):
        weights = [w.astype(np.float32) for w in weights]
        assert_ = sg.weight_assertions(weights, geom["maps"])
        if assert_["map_invalid_where_weight_positive"] or assert_["holes"]:
            raise AssertionError(f"{tech} weights invalid: {assert_}")
        stage = WORK / f"stage_{tech}"
        _stage_common(stage, weights)
        run_id = f"{stamp}_{tech}_v1"
        destination = sg.pack_run(str(stage), str(sg.OUT_ROOT), run_id=run_id,
                                  tech=tech, version=1, ramp=ramp_deg,
                                  feather_n=16, calibration_src=str(sg.GEOM), force=True)
        extras = {
            "calibration_src_run": str(sg.GEOM),
            "geometry": geometry_extras,
            "gain": gain_extras,
            "weights": {"scheme": f"softmax ramp {ramp_deg:g} deg",
                        "assertions": assert_,
                        "stats": report.get("ramp_stats", {}).get(f"{ramp_deg:g}")},
            "seam": {"mode": "soft", "note": "no seam DP; photometric gain only"},
        }
        sg.finalize_manifest(Path(destination), extras)
        runs[run_id] = {"path": str(destination), "weights": f"ramp{ramp_deg:g}",
                        "assertions": assert_, "feather_N": 16}

    summary = {"stamp": stamp, "selected_variant": selected, "runs": runs,
               "solve_report": str(WORK / "solve_report.json")}
    (WORK / "runs_report.json").write_text(_json.dumps(summary, indent=1, ensure_ascii=False))
    print(_json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
