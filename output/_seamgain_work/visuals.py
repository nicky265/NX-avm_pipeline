"""Visual evidence for the seam+gain candidate runs (combiner agent).

Every panel is rendered 1:1 from the *shipped* run weights (weight.bin) plus
the calibrated gain.json; only the 4x zoom comparisons are resampled (INTER_CUBIC).
Output PNGs live in the seamgain run directory and are prefixed with its run id.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
import seamgain_core as sg  # noqa: E402

OUT = Path("/home/a1/hik-4/avm_pipeline/output")
GEOM = OUT.parent / "20261204-1405_geom_v1"
RUN_SEAM = OUT / "20261204-1527_seamgain_v1"
RUN_R6 = OUT / "20261204-1527_ramp6gain_v1"
RUN_R4 = OUT / "20261204-1527_ramp4gain_v1"
GEOM_RUN = OUT.parent / "20261204-1405_geom_v1"
RID = "20261204-1527_seamgain_v1"
W, H = 3072, 768

VARIANTS = [
    ("geom_v1 ramp8 nogain", GEOM_RUN, False),
    ("ramp6gain ramp6", RUN_R6, True),
    ("ramp4gain ramp4", RUN_R4, True),
    ("seamgain N16 c96", RUN_SEAM, True),
]

# 200x300 crop windows (x0, y0) for the three named trouble spots.
ZOOMS = [
    ("doorframe", 350, 140),
    ("window_blinds", 1840, 250),
    ("tissue_blackpsu", 1040, 330),
]


def load_run_panorama(run: Path, gains: dict | None, frames, maps):
    weights = [sg.read_weight(str(run / f"camera_{c}/weight.bin")) for c in range(4)]
    return sg.render(frames, maps, weights, gains=gains), weights


def label(image: np.ndarray, text: str, scale: float = 0.55) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = 6, 6
    cv2.rectangle(image, (x - 3, y - 3), (x + tw + 3, y + th + base + 3),
                  (255, 255, 255), -1)
    cv2.putText(image, text, (x, y + th), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def main() -> int:
    frames = sg.load_frames()
    geom = sg.load_geometry()
    maps = geom["maps"]
    gain = sg.gain_payload()

    # Render every variant from its SHIPPED weight.bin (self-check against cache).
    panos = {}
    for name, run, use_gain in VARIANTS:
        pano, weights = load_run_panorama(run, gain if use_gain else None, frames, maps)
        panos[name] = pano
        print(f"render {name:22s} from {run.name}  sha256 weight ok={len(weights)}")
    cached = {
        "geom_v1 ramp8 nogain": cv2.imread(str(WORK / "pano_geom_v1.png")),
        "ramp6gain ramp6": cv2.imread(str(WORK / "pano_ramp6gain.png")),
        "ramp4gain ramp4": cv2.imread(str(WORK / "pano_ramp4gain.png")),
        "seamgain N16 c96": cv2.imread(str(WORK / "pano_seamgain.png")),
    }
    for name in panos:
        d = np.abs(panos[name].astype(np.int16) - cached[name].astype(np.int16))
        # PNG is lossless; allow at most 1 LSB float->uint8 rounding on a few px.
        ok = int(d.max()) <= 1 and float(d.mean()) < 1e-3
        print(f"cache-check {name:22s} ok={ok} max={int(d.max())} mean={float(d.mean()):.2e}")
        assert ok, name

    # Selected seam paths (SEAM_PAIRS order) used for strip centring / full pano.
    report = json.loads((WORK / "solve_report.json").read_text(encoding="utf-8"))
    sel = report["selected"]
    paths = np.load(WORK / "variant_paths.npz")[f"paths_{sel}"]
    medians = [int(round(float(np.nanmedian(paths[:, i])))) for i in range(4)]

    written = []
    # ---- 4-column strips, one per seam, 4 x (450 x 768) -> 1800 x 768 ----
    for i, (a, b) in enumerate(sg.SEAM_PAIRS):
        x0 = int(np.clip(medians[i] - 225, 0, W - 450))
        panels = []
        for name, _run, _g in VARIANTS:
            panel = panos[name][:, x0:x0 + 450].copy()
            label(panel, name)
            panels.append(panel)
        strip = np.hstack(panels)
        fname = f"{RID}_seam{i}_pair{a}-{b}_strip4_450x768x4.png"
        path = RUN_SEAM / fname
        cv2.imwrite(str(path), strip)
        written.append({"file": fname, "kind": "strip4", "seam": i, "pair": [a, b],
                        "crop_x0": x0, "size": [int(strip.shape[1]), int(strip.shape[0])]})
        print("wrote", fname, strip.shape)

    # ---- 4x bicubic zoom pairs (200x300 -> 800x1200), left geom_v1 / right seamgain ----
    for tag, x0, y0 in ZOOMS:
        left = panos["geom_v1 ramp8 nogain"][y0:y0 + 300, x0:x0 + 200]
        right = panos["seamgain N16 c96"][y0:y0 + 300, x0:x0 + 200]
        big_l = cv2.resize(left, (800, 1200), interpolation=cv2.INTER_CUBIC)
        big_r = cv2.resize(right, (800, 1200), interpolation=cv2.INTER_CUBIC)
        label(big_l, "geom_v1 ramp8 nogain (4x)")
        label(big_r, "seamgain N16 c96 (4x)")
        pair = np.hstack([big_l, big_r])
        fname = f"{RID}_zoom4x_{tag}_800x1200.png"
        path = RUN_SEAM / fname
        cv2.imwrite(str(path), pair)
        written.append({"file": fname, "kind": "zoom4x", "crop": [x0, y0, 200, 300],
                        "size": [1600, 1200]})
        print("wrote", fname, pair.shape)

    # ---- seamgain panorama with the four resolved seam polylines ----
    pano = panos["seamgain N16 c96"].copy()
    for i in range(4):
        path = paths[:, i]
        finite = np.isfinite(path)
        pts = np.stack([np.round(path[finite]).astype(np.int32),
                        np.flatnonzero(finite).astype(np.int32)], axis=1)
        pts[:, 0] %= W
        cv2.polylines(pano, [pts.reshape(-1, 1, 2)], False, (0, 0, 255), 2,
                      cv2.LINE_AA)
    label(pano, "seamgain N16 c96 - red lines = resolved seam paths", 0.65)
    fname = f"{RID}_panorama_seamlines_3072x768.png"
    cv2.imwrite(str(RUN_SEAM / fname), pano)
    written.append({"file": fname, "kind": "panorama_seamlines",
                    "size": [W, H]})
    print("wrote", fname, pano.shape)

    manifest = {"run_id": RID, "selected_variant": sel,
                "seam_paths_medians": medians, "files": written}
    (RUN_SEAM / f"{RID}_visuals.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print("visuals:", len(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
