"""B-class indicators: moving object crossing the seam, measured as a PAIR.

Single-number trap (why this module exists)
-------------------------------------------
`gap_frac` = fraction of the object's nominal panorama footprint that is NOT
covered by a bright (object) pixel, i.e. the *missing* fraction.  This is the
same definition as the motion lab's historical `gap_frac_at_nominal` column
(ramp8 peak 0.926, hard N=32 peak 0.778), so numbers stay comparable.

The trap: the nominal footprint is a +-40 px window around the object's true
azimuth, but each camera renders the object at its OWN parallax offset
(~ +18 / -33 px at 3 m), so a soft ramp8 blend shows the object TWICE,
half-transparent on either side of the window: a large `gap_frac` is mostly
"diluted object", not "no object".  A hard N=32 seam instead keeps one
full-contrast copy and cuts the other: it scores a *smaller* gap while
dropping half the object.  Ranking by `gap_frac` alone therefore mixes
"ghosted" with "missing".  So B is reported as a pair and improvement
requires BOTH:

  B.gap_frac     nominal-footprint MISSING fraction, lower is better (a ghost
                 lowers it as well, so it must never be read alone);
  B.coverage     1 - gap_frac, kept for readers who think in coverage;
  B.inband_M1    ghost energy inside the seam band produced by the object
                 (mean min(w_a,w_b)*|Y_a-Y_b| over object pixels), lower is
                 better; a hard seam scores ~0 here because min(w) = 0;
  B.split_px     distance between the object's two halves (median), a
                 *geometric* quantity that is independent of the fusion
                 weights: it changes only when the LUT/calibration changes.

The scene is synthesised analytically on top of a real static frame: a
235-level bar of width `obj_w` is painted into each camera's panorama layer at
the parallax offset of a 3 m deep point, then fused with the run's own weights
- the same construction used by the motion-design lab, reproduced here so the
numbers are regression-testable without re-rendering the runtime.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

OBJ_VAL = 235.0
OBJ_W = 80              # nominal width in panorama px
ROWS_OBJ = (100, 668)   # vertical extent of the staged bar
ROWS_GAP = (220, 548)   # rows used for the nominal-footprint coverage
BAND_HALF = 200         # observed region half width around the object
THRESH = 40.0           # |dY| above which a pixel counts as "object"
DEPTH_MM = 3000.0
CAM_RADIUS_MM = 220.0


def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.114 * rgb[..., 0] + 0.587 * rgb[..., 1]
            + 0.299 * rgb[..., 2]).astype(np.float32)


def parallax_offset_px(run, x_pano: float, depth_mm: float = DEPTH_MM) -> np.ndarray:
    """Panorama-x displacement (px) of each camera's view of a 3 m point.

    Mirrors the motion lab: the point is placed on the panorama azimuth
    theta = (x - W/2)/focal, at range depth, in the rig frame; each camera
    centre is offset by `CAM_RADIUS_MM` along its own optical axis, so the
    camera sees the point at a slightly different azimuth.
    """
    W = run.W
    focal = W / (2.0 * math.pi)
    pxdeg = focal * math.pi / 180.0
    th = (x_pano - 0.5 * W + 0.5) / focal  # radians (azimuth is linear in x)
    D = float(depth_mm)
    P = np.array([D * math.sin(th), D * math.cos(th)], np.float64)
    out = np.zeros(len(run.calibs), np.float64)
    for k, c in enumerate(run.calibs):
        ck = math.radians(float(c.get("center_angle_deg", 0.0)))
        C = CAM_RADIUS_MM * np.array([math.cos(ck), math.sin(ck)])
        v = P - C
        thk = math.atan2(v[0], v[1])
        dd = (thk - th + math.pi) % (2.0 * math.pi) - math.pi
        out[k] = math.degrees(dd) * pxdeg
    return out


def stage_crossing(frames: Sequence[np.ndarray], run, ctx,
                   seam_pair: Tuple[int, int] = (2, 1),
                   depth_mm: float = DEPTH_MM, obj_w: int = OBJ_W,
                   speed_px: float = 20.0, n_frames: int = 19,
                   half: int = 16) -> dict:
    """Synthesise a bar crossing the seam and return the paired B indicators."""
    pairs = list(ctx.seams.pairs)
    p = None
    for i, (a, b) in enumerate(pairs):
        if {a, b} == set(seam_pair):
            p = i
            break
    if p is None:
        return {"flag": "seam_pair_not_found", "gap_frac": float("nan"),
                "inband_M1": float("nan"), "split_px": float("nan")}
    a, b = pairs[p]
    H, W = ctx.H, ctx.W
    xeq = np.asarray(ctx.seams.xeq[:, p], np.float64)
    xs_med = float(np.nanmedian(xeq))
    Ybg = [luma(L) for L in ctx.layers]
    Pbg = ctx.P
    Yp0 = luma(Pbg)
    rows = np.arange(ROWS_OBJ[0], ROWS_OBJ[1])
    wt = ctx.Wt
    per_frame: List[dict] = []
    x_start = xs_med - 200.0
    for t in range(int(n_frames)):
        x_obj = x_start + speed_px * t
        offs = parallax_offset_px(run, x_obj, depth_mm)
        layers = [L.copy() for L in ctx.layers]
        dY_layer = np.zeros((len(layers), H, W), np.float32)
        cols = np.arange(-obj_w // 2, obj_w // 2)
        for k in range(len(layers)):
            xk = int(round(x_obj + offs[k]))
            cs = np.mod(xk + cols, W)
            idx = (rows[:, None], cs[None, :])
            ok = ctx.oks[k][idx]
            cur = layers[k][idx]
            layers[k][idx] = np.where(ok[..., None], OBJ_VAL, cur)
            dY_layer[k][idx] = np.where(ok, OBJ_VAL - Ybg[k][idx], 0.0)
        P = np.zeros_like(Pbg)
        for k in range(len(layers)):
            P += wt[k][..., None] * layers[k]
        Yp = luma(P)
        dY = Yp - Yp0
        nom_c = np.mod(np.arange(int(round(x_obj - obj_w / 2)),
                                 int(round(x_obj + obj_w / 2)) + 1), W)
        nominal = dY[ROWS_GAP[0]:ROWS_GAP[1], nom_c]
        cover = float(np.mean(nominal > THRESH)) if nominal.size else float("nan")
        gap_frac = float(1.0 - cover) if np.isfinite(cover) else float("nan")
        band_c = np.mod(np.arange(int(round(x_obj - BAND_HALF)),
                                  int(round(x_obj + BAND_HALF)) + 1), W)
        cover = float(np.mean(dY[:, band_c] > THRESH))
        # in-band ghost energy caused by the object
        band = np.abs(np.arange(W)[None, :] - xeq[:, None])
        band = np.mod(band + W / 2.0, W) - W / 2.0
        band_m = np.abs(band) <= half
        obj_m = np.zeros((H, W), bool)
        for k in (a, b):
            obj_m |= (dY_layer[k] > THRESH) & ctx.oks[k]
        m = band_m & obj_m
        if m.sum() >= 8:
            mg = np.minimum(wt[a], wt[b])[m] * np.abs(Ybg[a] - Ybg[b])[m]
            inb = float(np.mean(mg))
        else:
            inb = float("nan")
        # geometric split: where each camera's copy of the object landed
        cen = []
        for k in (a, b):
            colmax = dY_layer[k].max(axis=0)
            near = np.abs((np.arange(W) + W / 2.0) % W - (x_obj + W / 2.0) % W) <= 160.0
            cc = np.where((colmax > THRESH) & near)[0]
            cen.append(float(np.median(cc)) if cc.size else float("nan"))
        split_model = abs(float(offs[a]) - float(offs[b]))
        split_meas = abs(cen[0] - cen[1]) if all(np.isfinite(cen)) else float("nan")
        per_frame.append({"t": t, "x_obj": round(x_obj, 2),
                          "gap_frac": gap_frac, "coverage": cover,
                          "inband_M1": inb,
                          "split_px": split_model, "split_measured": split_meas,
                          "cover_frac": cover,
                          "off_a": round(float(offs[a]), 2),
                          "off_b": round(float(offs[b]), 2)})
    def agg(key, how):
        vals = [d[key] for d in per_frame if np.isfinite(d[key])]
        if not vals:
            return float("nan")
        return float(max(vals)) if how == "max" else float(np.median(vals))
    out = {
        "gap_frac": agg("gap_frac", "max"),
        "gap_frac_median": agg("gap_frac", "med"),
        "coverage": agg("coverage", "med"),
        "gap_frac_frame_min": float(min(d["gap_frac"] for d in per_frame
                                        if np.isfinite(d["gap_frac"]))),
        "inband_M1": agg("inband_M1", "max"),
        "inband_M1_median": agg("inband_M1", "med"),
        "split_px": agg("split_px", "med"),
        "split_px_measured": agg("split_measured", "med"),
        "cover_frac": agg("cover_frac", "med"),
        "seam_index": int(p),
        "seam_pair": [int(a), int(b)],
        "seam_x_p50": round(xs_med, 2),
        "depth_mm": float(depth_mm),
        "frames": len(per_frame),
        "per_frame": per_frame,
        "definition": {
            "gap_frac": "fraction of the object's nominal +-40 px footprint "
                        "NOT covered by dY>40 gray, i.e. the MISSING fraction "
                        "(lower is better); matches the motion lab's historical "
                        "gap_frac_at_nominal (ramp8 0.926, N=32 0.778).  A soft "
                        "blend dilutes the object into two half-transparent "
                        "copies, so a large gap_frac can mean 'ghosted', not "
                        "'gone' -- never read it alone",
            "coverage": "1 - gap_frac, median over frames",
            "inband_M1": "mean min(w_a,w_b)*|Y_a-Y_b| over the object's pixels "
                         "inside the seam band (+-%d px): the ghost energy the "
                         "fuser injects; lower is better" % half,
            "split_px": "distance between the object's two halves (median of "
                        "per-camera column medians); geometry only, weight-"
                        "invariant",
            "cover_frac": "object pixels observed anywhere in +-200 px at "
                          "dY>40, over the whole 768-row frame (diluted by the "
                          "object's vertical extent, so ~0.15 for a bar)",
            "pair_rule": "improvement requires gap_frac down AND inband_M1 "
                         "down; one alone does not count",
        },
    }
    if not np.isfinite(out["gap_frac"]):
        out["flag"] = "no_object_visible"
    return out


def paired_verdict(new: dict, base: dict) -> dict:
    """Joint verdict for the B pair: both must improve (one alone does not)."""
    ng, bg = new.get("gap_frac"), base.get("gap_frac")
    ni, bi = new.get("inband_M1"), base.get("inband_M1")
    out: dict = {"rule": "gap_frac down AND inband_M1 down; one alone is "
                         "not an improvement"}
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in (ng, bg)):
        out["gap_frac"] = {"verdict": "na"}
    else:
        d = float(ng) - float(bg)
        out["gap_frac"] = {"new": round(float(ng), 4), "base": round(float(bg), 4),
                           "delta": round(d, 4),
                           "verdict": "better" if d < -0.01 else
                                      ("worse" if d > 0.01 else "same")}
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in (ni, bi)):
        out["inband_M1"] = {"verdict": "na"}
    else:
        d = float(ni) - float(bi)
        rel = d / float(bi) if float(bi) > 1e-9 else float("nan")
        out["inband_M1"] = {"new": round(float(ni), 4), "base": round(float(bi), 4),
                            "delta": round(d, 4), "rel": round(rel, 4),
                            "verdict": "better" if rel < -0.05 else
                                       ("worse" if rel > 0.05 else "same")}
    g = out["gap_frac"].get("verdict")
    i = out["inband_M1"].get("verdict")
    if g == "better" and i == "better":
        out["joint"] = "improved"
    elif g == "worse" and i == "worse":
        out["joint"] = "worse"
    else:
        out["joint"] = "mixed"
    return out
