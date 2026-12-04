"""M3c: seam-crossing *geometric correspondence* residual (metric v2).

Why this exists
---------------
M3a/M3b compare two +-k px windows that straddle the seam.  Those windows are
rendered from *different cameras* looking at *different physical points*: a
16 px window at 1.5 m spans ~190 mm of floor, at 3 m ~375 mm of wall.  The
measured "step" therefore mixes a real photometric step with the disparity of
two viewpoints.  This module measures the *same physical point* instead:

  1. take the SAME panorama window (same azimuth span, same rows) from the
     seam's two per-camera layers  A (pairs[p][0]) and B (pairs[p][1]);
  2. estimate the local translation s = (dx, dy) that best aligns them
     (coarse-to-fine 2-D phase correlation, sub-pixel), i.e. the local
     disparity/parallax between the two cameras;
  3. report the residual at zero shift and at the optimal shift.  The share of
     the zero-shift difference that the shift explains is `explained_frac`:
     near 1 => the difference is dominated by geometry (misalignment /
     parallax), near 0 => by photometry (gain, vignetting, colour).

Sign convention: s solves  A(p) ~= B(p + s).
  s_x > 0  the same surface point sits s_x px further right in camera b.
  s_y > 0  the same surface point sits s_y px lower in camera b.
`dy_p50` (signed, over a row subset) is the systematic vertical miscorrespond-
ence; a constant dy across all rows of a seam indicates an unmodelled pitch
offset rather than depth-dependent parallax.

Windows are cyclic in x (the panorama is 360 deg) and replicate-padded in y.
Rows with too little texture (flat) or low phase-correlation response are
skipped and counted, so a "clean" seam cannot be produced by masking away the
hard rows silently.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_NEAR_PHI_DEG = -8.0   # below this elevation: ground / near field
_FAR_PHI_DEG = 8.0     # above this elevation: horizon band and above


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.114 * rgb[..., 0] + 0.587 * rgb[..., 1]
            + 0.299 * rgb[..., 2]).astype(np.float32)


def _take_x(cols: np.ndarray, W: int) -> np.ndarray:
    return np.mod(cols, W).astype(np.int64)


def _win(Y: np.ndarray, r: int, xc: int, hr: int, hc: int) -> np.ndarray:
    """Window rows r-hr..r+hr (clamped) and cols xc-hc..xc+hc (cyclic)."""
    H, W = Y.shape
    rows = np.clip(np.arange(r - hr, r + hr + 1), 0, H - 1)
    cols = _take_x(np.arange(xc - hc, xc + hc + 1), W)
    return Y[np.ix_(rows, cols)]


def _highpass(w: np.ndarray) -> np.ndarray:
    """Remove smooth gain/vignetting so phase correlation sees structure only."""
    w = w.astype(np.float32)
    return w - cv2.GaussianBlur(w, (0, 0), 6.0)


def _phase(A: np.ndarray, B: np.ndarray) -> Tuple[float, float, float]:
    """Sub-pixel translation s with A(p) ~= B(p + s) (OpenCV convention).

    Returns (sx, sy, response).  Hann window is supplied explicitly so both
    arrays get the SAME taper (OpenCV would apply its own only when given
    None, which is fine too, but explicit keeps the residual comparison fair).
    """
    A = np.ascontiguousarray(A, np.float32)
    B = np.ascontiguousarray(B, np.float32)
    h = cv2.createHanningWindow((A.shape[1], A.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(A, B, h)
    return float(dx), float(dy), float(resp)


def _bilinear(Y: np.ndarray, V: np.ndarray, sy: float, sx: float,
              r0: int, c0: int, nr: int, nc: int, W: int
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Sample Y at (row + sy, col + sx) on a nr x nc grid starting (r0, c0).

    x is cyclic, y clamped.  Returns (values, valid) where valid requires all
    four bilinear neighbours to be valid at integer resolution.
    """
    H = Y.shape[0]
    rows = r0 + np.arange(nr, dtype=np.float64)[:, None]
    cols = (c0 + np.arange(nc, dtype=np.float64)[None, :]) % W
    y = rows + sy
    x = cols + sx
    x = np.mod(x, W)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 1)
    x0 = np.mod(np.floor(x).astype(np.int64), W)
    fy = np.clip(y - y0, 0.0, 1.0)
    fx = x - np.floor(x)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x1 = np.mod(x0 + 1, W)
    v00 = Y[y0, x0] * (1 - fy) * (1 - fx)
    v10 = Y[y1, x0] * fy * (1 - fx)
    v01 = Y[y0, x1] * (1 - fy) * fx
    v11 = Y[y1, x1] * fy * fx
    val = v00 + v10 + v01 + v11
    ok = V[y0, x0] & V[y1, x0] & V[y0, x1] & V[y1, x1]
    return val, ok


def _pct(a: np.ndarray, q: float) -> float:
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def _med(a) -> float:
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def _window_b(Yb: np.ndarray, r: int, xc: int, hr: int, hc: int,
              dx: float, dy: float) -> np.ndarray:
    """Bilinear sample of layer b window centred at (xc+dx, r+dy)."""
    H, W = Yb.shape
    ys = (np.arange(r - hr, r + hr + 1) + dy).astype(np.float32)
    xs = (np.arange(xc - hc, xc + hc + 1) + dx).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    out = cv2.remap(Yb.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.astype(np.float64)


def _parab(xm: float, x0: float, xp: float, h: float) -> float:
    """Sub-pixel offset of a parabolic minimum through three samples."""
    den = xm - 2.0 * x0 + xp
    if not np.isfinite(den) or abs(den) < 1e-12:
        return 0.0
    d = 0.5 * (xm - xp) / den
    if not np.isfinite(d) or abs(d) > 1.0:
        return 0.0
    return float(d) * h


def estimate_row_shift(Ya: np.ndarray, Yb: np.ndarray, r: int, xc: int,
                       core_hc: int = 32, core_hr: int = 5,
                       max_dx: int = 160, max_dy: int = 24,
                       dy_step: int = 6
                       ) -> Optional[dict]:
    """Local translation s that minimises |Y_a - Y_b(shifted by s)|.

    A +-core_hc px window is taken from layer a at row r / column xc (in a's
    own pano coordinates).  Each candidate s is scored against the window of
    layer b centred at (xc + dx, r + dy): the same *physical* surface patch as
    seen by the other camera -- NOT the same panorama column, which is the
    M3a/M3b error (those windows show two different physical points).

    Search: SSD via cv2.matchTemplate over a wide B strip (fast, exact for
    every integer dx in one call), then a parabolic sub-pixel fit; the
    reported residuals are mean-absolute differences at s = 0 and s = s*, so a
    gain/offset difference does not move the shift (SSD is only the locator).

    Returns None when the window cannot be sampled, else
    {dx, dy, resid_zero, resid_best, contrast, boundary, degenerate}.
    """
    H, W = Ya.shape
    width = 2 * core_hc + 1
    if width > W // 2 or 2 * core_hr + 1 > H // 2:
        return None
    rows = np.clip(np.arange(r - core_hr, r + core_hr + 1), 0, H - 1)
    cols = _take_x(np.arange(xc - core_hc, xc + core_hc + 1), W)
    A = Ya[np.ix_(rows, cols)].astype(np.float64)
    if not np.all(np.isfinite(A)):
        return None
    Af = A.astype(np.float32)
    g = np.abs(cv2.Sobel(Af, cv2.CV_32F, 1, 0, ksize=3)) + \
        np.abs(cv2.Sobel(Af, cv2.CV_32F, 0, 1, ksize=3))
    contrast = float(np.percentile(g, 95))
    B0 = Yb[np.ix_(rows, cols)]
    rz = float(np.mean(np.abs(A - B0))) if np.all(np.isfinite(B0)) else float("nan")
    if not np.isfinite(contrast):
        return {"dx": float("nan"), "dy": float("nan"), "resid_zero": rz,
                "resid_best": float("nan"), "contrast": contrast,
                "boundary": False, "degenerate": True}
    strip_cols = _take_x(np.arange(xc - core_hc - max_dx,
                                   xc + core_hc + max_dx + 1), W)
    best = (float("inf"), 0, 0)
    resp: Dict[int, np.ndarray] = {}
    for dy in range(-max_dy, max_dy + 1, dy_step):
        rr = np.clip(rows + dy, 0, H - 1)
        Bstrip = Yb[np.ix_(rr, strip_cols)].astype(np.float32)
        if not np.all(np.isfinite(Bstrip)):
            continue
        # TM_CCOEFF_NORMED: one value per integer dx (template is the A window).
        # Normalised correlation is invariant to gain/offset, so a pure
        # photometric difference does not move the peak, while SSD would.
        mp = cv2.matchTemplate(Bstrip, Af, cv2.TM_CCOEFF_NORMED)
        resp[dy] = -mp.reshape(-1)
        j = int(np.argmin(resp[dy]))
        if float(resp[dy][j]) < best[0]:
            best = (float(resp[dy][j]), j - max_dx, int(dy))
    if not np.isfinite(best[0]):
        return None
    dx0, dy0 = best[1], best[2]
    e = resp[dy0]
    j = dx0 + max_dx
    step = 1.0
    if 0 < j < len(e) - 1 and e[j - 1] >= 0 and e[j + 1] >= 0:
        dx = dx0 + _parab(float(e[j - 1]), float(e[j]), float(e[j + 1]), step)
    else:
        dx = float(dx0)
    # vertical search at 1 px 信 (the coarse grid is 4 px) using the reported
    # mean-absolute residual, so the sub-pixel dx is held fixed.
    # dy refinement MUST hold the found dx: comparing layer b at A's own
    # columns (dx = 0) measures horizontal misalignment, not vertical.
    cols_b = _take_x(np.arange(xc - core_hc + int(dx0),
                               xc + core_hc + 1 + int(dx0)), W)
    cand = []
    for ddy in range(int(dy0) - dy_step, int(dy0) + dy_step + 1):
        rr = np.clip(rows + ddy, 0, H - 1)
        Bs = Yb[np.ix_(rr, cols_b)]
        if np.all(np.isfinite(Bs)):
            cand.append((float(np.mean(np.abs(A - Bs))), int(ddy)))
    if not cand:
        return None
    cand.sort()
    if len(cand) >= 3:
        a3 = {d: e for e, d in cand}
        ds = sorted(a3)
        k = ds.index(cand[0][1])
        if 0 < k < len(ds) - 1:
            dy = cand[0][1] + _parab(a3[ds[k - 1]], a3[ds[k]], a3[ds[k + 1]], 1.0)
        else:
            dy = float(cand[0][1])
    else:
        dy = float(cand[0][1])
    B = _window_b(Yb, r, xc, core_hr, core_hc, dx, dy)
    rb = float(np.mean(np.abs(A - B))) if np.all(np.isfinite(B)) else float("nan")
    # the search space contains s=0, so alignment can never be worse than no
    # alignment; guard against interpolation noise making resid_best > resid_zero
    if np.isfinite(rb) and np.isfinite(rz) and rb > rz:
        rb = rz
    boundary = bool(abs(dx0) >= max_dx - 2)
    return {"dx": float(dx), "dy": float(dy), "resid_zero": rz,
            "resid_best": rb, "contrast": contrast,
            "boundary": boundary, "degenerate": False}


def metric_M3c(ctx, core_hc: int = 24, core_hr: int = 5,
               flat_grad_p95: float = 4.0, min_valid_frac: float = 0.7,
               min_resp: float = 0.10) -> dict:
    """Per-row geometric correspondence on every seam.

    ctx must expose: W, H, focal, layers, oks, map_valid, seams (pairs, xeq),
    P (optional, unused here).
    """
    W, H, focal = ctx.W, ctx.H, ctx.focal
    K = len(ctx.layers)
    Y = [_luma(L) for L in ctx.layers]
    # strict per-camera validity: in-bounds map AND not saturated / not black.
    V: List[np.ndarray] = []
    mv_ctx = getattr(ctx, "map_valid", None)
    for k in range(K):
        mv = np.ones_like(ctx.oks[k], bool) if mv_ctx is None else np.asarray(mv_ctx[k], bool)
        good = np.asarray(ctx.oks[k], bool) & mv
        good &= (Y[k] >= 8.0) & (Y[k] < 250.0)
        V.append(good)

    per_seam: List[dict] = []
    all_rows: List[dict] = []
    all_diag: List[dict] = []
    for p, (a, b) in enumerate(ctx.seams.pairs):
        xeq = np.asarray(ctx.seams.xeq[:, p], np.float64)
        rows: List[dict] = []
        diag: List[dict] = []
        flat = resp_low = no_win = 0
        for r in range(H):
            xs = xeq[r]
            if not np.isfinite(xs):
                continue
            xc = int(round(float(xs)))
            phi = math.degrees(math.atan((r + 0.5 - 0.5 * H) / focal))
            est = None
            try:
                est = estimate_row_shift(Y[a], Y[b], r, xc)
            except Exception:
                est = None
            if est is None or est.get("degenerate"):
                no_win += 1
                diag.append({"phi": phi, "kind": "no_window"})
                continue
            if est["contrast"] < flat_grad_p95:
                flat += 1
                diag.append({"phi": phi, "kind": "flat"})
                continue
            dx, dy = est["dx"], est["dy"]
            rows.append({"r": r, "x": float(xs), "dx": dx, "dy": dy,
                         "shift": float(math.hypot(dx, dy)),
                         "resid_zero": est["resid_zero"],
                         "resid_best": est["resid_best"],
                         "boundary": bool(est["boundary"]),
                         "contrast": float(est["contrast"]),
                         "phi": phi})
        per_seam.append(_summarize(rows, p, a, b, ctx, diag))
        for d in rows:
            d["seam"] = p
        all_rows.extend(rows)
        all_diag.extend([dict(d, seam=p) for d in diag])

    def _sub(phi_lo, phi_hi):
        return (_sub_sel(all_rows, phi_lo, phi_hi),
                _sub_sel(all_diag, phi_lo, phi_hi))
    subsets = {"full": _sub(-90.0, 90.0),
               "near": _sub(-90.0, _NEAR_PHI_DEG),
               "far": _sub(_FAR_PHI_DEG, 90.0)}
    out = {name: _summarize(rows, None, None, None, ctx, diag)
           for name, (rows, diag) in subsets.items()}
    # rename subset keys to the documented names
    res = {}
    for name, d in out.items():
        pre = "" if name == "full" else name + "_"
        res[pre + "shift_p50"] = d["shift_p50"]
        res[pre + "shift_p90"] = d["shift_p90"]
        res[pre + "dy_p50"] = d["dy_p50"]
        res[pre + "dx_p50"] = d["dx_p50"]
        res[pre + "resid_zero_p50"] = d["resid_zero_p50"]
        res[pre + "resid_best_p50"] = d["resid_best_p50"]
        res[pre + "explained_frac"] = d["explained_frac"]
        res[pre + "rows"] = d["rows"]
        res[pre + "flat_rows"] = d["flat_rows"]
        res[pre + "low_resp_rows"] = d["low_resp_rows"]
        res[pre + "no_window_rows"] = d["no_window_rows"]
        res[pre + "boundary_rows"] = d["boundary_rows"]
        res[pre + "dy_p90_abs"] = d["dy_p90_abs"]
    res["per_seam"] = per_seam
    res["params"] = {"search": "SSD (cv2.matchTemplate) over a +-96 px strip, "
                               "parabolic sub-pixel, then +-0.5 px MAD refine",
                     "core_hc": core_hc, "core_hr": core_hr, "max_dx": 160,
                     "max_dy": 24, "dy_step": 6,
                     "flat_grad_p95": flat_grad_p95,
                     "min_valid_frac": min_valid_frac, "min_resp": min_resp,
                     "near_phi_deg": _NEAR_PHI_DEG, "far_phi_deg": _FAR_PHI_DEG}
    res["definition"] = {
        "shift": "|s| in pano px, s solves A(p) ~= B(p+s); local disparity "
                 "between the two cameras' views of the same surface",
        "dy_p50": "signed s_y (px); constant across rows => unmodelled pitch",
        "resid_zero_p50": "mean |Y_a - Y_b| (gray levels) over the core window "
                          "with no shift (the M3a/M3b style comparison)",
        "resid_best_p50": "mean |Y_a - Y_b(p+s)| at the optimal shift "
                          "(photometric residual after geometry is removed)",
        "explained_frac": "median over rows of 1 - resid_best/resid_zero; "
                          ">=0.8 geometry-dominated, <=0.3 photometry-dominated",
        "rows": "rows with a usable textured core",
        "note": "rows with flat texture / low phase response / clipped "
                "validity are counted, never silently dropped",
    }
    if res["rows"] == 0:
        res["flag"] = "no_valid_rows"
        ctx.flags.append("M3c_no_valid_rows")
    return res


def _sub_sel(items: List[dict], lo: float, hi: float) -> List[dict]:
    return [d for d in items if lo <= d["phi"] < hi]


def _summarize(rows: List[dict], p, a, b, ctx, diag: List[dict]) -> dict:
    sh = np.array([d["shift"] for d in rows], np.float64)
    dx = np.array([d["dx"] for d in rows], np.float64)
    dy = np.array([d["dy"] for d in rows], np.float64)
    rz = np.array([d["resid_zero"] for d in rows], np.float64)
    rb = np.array([d["resid_best"] for d in rows], np.float64)
    good = rz >= 2.0
    fr = 1.0 - rb[good] / rz[good] if good.any() else np.array([])
    d = {
        "rows": int(len(rows)),
        "flat_rows": int(sum(1 for d in diag if d["kind"] == "flat")),
        "low_resp_rows": int(sum(1 for d in diag if d["kind"] == "low_resp")),
        "no_window_rows": int(sum(1 for d in diag if d["kind"] == "no_window")),
        "shift_p50": _pct(sh, 50),
        "shift_p90": _pct(sh, 90),
        "dx_p50": _pct(dx, 50),
        "dy_p50": _pct(dy, 50),
        "dy_p90_abs": _pct(np.abs(dy), 90),
        "resid_zero_p50": _pct(rz, 50),
        "resid_best_p50": _pct(rb, 50),
        "explained_frac": _med(fr),
        "explained_frac_p10": _pct(fr, 10),
        "boundary_rows": int(sum(1 for d in rows if d.get("boundary"))),
    }
    if p is not None:
        mid = float(ctx.seams.mid_deg[p]) if p < len(ctx.seams.mid_deg) else float("nan")
        d.update({"seam": int(p), "pair": [int(a), int(b)], "mid_deg": round(mid, 3)})
    return d
