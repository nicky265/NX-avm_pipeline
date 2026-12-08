#!/usr/bin/env python3
"""Build all CSV/PNG deliverables for 20261208-1905_motionreal_v1 from cached passes."""
import json, os, pickle, csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RUN = "20261208-1905_motionreal_v1"
D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, RUN)
VIDEO = "/home/a1/hik-4/output/pano-20261207-222727.mp4"
F_PX_RAD, PX_DEG, SPS = 488.923985, 8.5333, 10.0
W, H, BAND = 3072, 768, 64
ROWS = (160, 600)


def P(n):
    return f"{OUT}_{n}"


motion = np.load(P("motion.npy"))            # frame, dx, dy, resp, gray-mean
seam = np.load(P("seam_meas.npy"))           # frame, seam, dx, dy, resid, contrast, gx, gd, gstrength
prof = np.load(os.path.join(D, "_probe/prof.npy"))
cut = np.load(os.path.join(D, "_probe/cut.npz"))
tstats = pickle.load(open(os.path.join(D, "temporal_stats.pkl"), "rb"))
sharp = np.load(os.path.join(D, "frames_sharp.npy"))
seamdet = list(csv.DictReader(open(P("detect_seams.csv"))))
_paths = np.load("/home/a1/hik-4/avm_pipeline/output/20261204-1457_seam-scan16_v1/seam_paths.npy")
SEAMX = [int(round(np.median(_paths[200:600, k]))) for k in range(4)]
ORDER = [int(i) for i in np.argsort(SEAMX)]
LAB = {k: "ABCD"[i] for i, k in enumerate(ORDER)}   # A..D left->right
print("seam columns", {k: SEAMX[k] for k in range(4)}, "labels", LAB)

# ---------- frame-level motion table
fr = motion[:, 0].astype(int)
dx, dy = motion[:, 1], motion[:, 2]
speed = np.hypot(dx, dy)
yaw = dx / PX_DEG * SPS                     # content-shift rate in deg/s
cum = np.cumsum(dx)
mf = {}
for k, f in enumerate(fr):
    mf[int(f)] = (dx[k], dy[k], speed[k], yaw[k])
mx = np.abs(dx).max()


def fr_val(f, i, dflt=0.0):
    return mf[int(f)][i] if int(f) in mf else dflt


with open(P("motion.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "dx", "dy", "speed_px_per_frame", "yaw_rate_deg_s", "cum_dx_px"])
    for k, f in enumerate(fr):
        w.writerow([int(f), round(float(dx[k]), 3), round(float(dy[k]), 3),
                    round(float(speed[k]), 3), round(float(yaw[k]), 3),
                    round(float(cum[k]), 2)])

# ---------- motion curve png
fig, ax = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)
ax[0].plot(fr, speed, lw=0.9, color="#1f77b4")
ax[0].axhline(np.percentile(speed, 95), ls="--", c="r", lw=0.7,
              label=f"p95={np.percentile(speed,95):.1f} px/f")
ax[0].set_ylabel("|v| [panorama px/frame]")
ax[0].legend(loc="upper left", fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_title("20261208-1905_motionreal_v1 global motion (768x192 phase correlation, 3x2 block median)")
ax[1].plot(fr, yaw, lw=0.9, color="#d62728")
ax[1].set_ylabel("yaw rate [deg/s]"); ax[1].set_xlabel("frame")
ax[1].grid(alpha=.3)
for a in ax:
    a.axvspan(56, 115, color="orange", alpha=.12)
    a.axvspan(402, 444, color="orange", alpha=.12)
plt.tight_layout(); plt.savefig(P("motion_curve.png"), dpi=110); plt.close()

# ---------- static / motion split
NF = 623
sp_f = np.array([fr_val(f, 2) for f in range(NF)], float)
mov_mask = sp_f > 6.0
sta_mask = sp_f < 0.5
print("motion frames", mov_mask.sum(), "static", sta_mask.sum())

# ---------- ghost delta from the stored shift profiles:
#   per frame+seam: local minimum of the normalised self-shift residual over d in [4,40]
d_axis = np.arange(prof.shape[2])
gdelta = np.full((prof.shape[0], 4), np.nan)
gresid = np.full((prof.shape[0], 4), np.nan)
for f in range(prof.shape[0]):
    for s in range(4):
        pr = prof[f, s]
        ok = np.isfinite(pr) & (d_axis >= 4)
        if ok.sum() < 8:
            continue
        cand = np.where(ok)[0]
        j = int(cand[np.argmin(pr[cand])])
        gdelta[f, s] = j
        gresid[f, s] = pr[j]

# static-vs-motion profile difference (the decisive test for a repeated copy)
prof_static_diff = {}
for s in range(4):
    Ps = np.nanmedian(prof[sta_mask, s], axis=0)
    Pm = np.nanmedian(prof[mov_mask, s], axis=0)
    dd = Ps - Pm
    valid = np.isfinite(dd) & (d_axis >= 4)
    j = int(np.where(valid, dd, -9).argmax())
    prof_static_diff[f"s{s}"] = {
        "best_delta_px": int(j), "Ps_minus_Pm": round(float(dd[j]), 4),
        "Ps": round(float(Ps[j]), 3), "Pm": round(float(Pm[j]), 3),
        "max_abs_diff_4_40": round(float(np.nanmax(np.abs(dd[4:]))), 4),
        "any_dip": bool(np.nanmax(np.abs(dd[4:])) > 0.08),
    }

# ---------- ghost.csv (per frame per seam: doublet-based + profile-based)
with open(P("ghost.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "seam", "seam_x", "yaw_rate_deg_s", "doublet_x_px", "doublet_delta_px",
                "doublet_strength", "profile_delta_px", "profile_resid_norm"])
    for r in seam[np.lexsort((seam[:, 1], seam[:, 0]))]:
        f, s = int(r[0]), int(r[1])
        w.writerow([f, LAB[s], SEAMX[s], round(float(fr_val(f, 3)), 2),
                    ("" if not np.isfinite(r[6]) else round(float(r[6]), 1)),
                    ("" if not np.isfinite(r[7]) else int(r[7])),
                    ("" if not np.isfinite(r[8]) else round(float(r[8]), 3)),
                    ("" if not np.isfinite(gdelta[f, s]) else int(gdelta[f, s])),
                    ("" if not np.isfinite(gresid[f, s]) else round(float(gresid[f, s]), 3))])

# ---------- seam_shift.csv + per-seam stats + correlation with yaw
seam_shift_rows = []
stats_out = {"technique": "self-similarity (NCC-type) inside +-64 px per-row seam band, rows 160-600",
             "note": "a fused panorama has no per-camera reference; the only recoverable signature "
                     "of a mis-registration is a repeated copy (ghost, delta < feather) or a lateral "
                     "cut (delta > feather). feather = 16 px (N16).",
             "seams": {}}
for s in range(4):
    b = seam[seam[:, 1] == s]
    bb = b[np.argsort(b[:, 0])]
    for r in bb:
        f = int(r[0])
        seam_shift_rows.append([f, s, r[2], r[3], r[4], r[5], r[7] if np.isfinite(r[7]) else ""])
with open(P("seam_shift.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "seam", "seam_x", "dx_px", "dy_px", "resid_norm", "contrast", "doublet_delta_px"])
    for row in sorted(seam_shift_rows, key=lambda r: (r[0], SEAMX[int(r[1])])):
        w.writerow([row[0], LAB[int(row[1])], SEAMX[int(row[1])]] +
                   [round(float(v), 3) if v != "" else "" for v in row[2:]])

for s in range(4):
    b = seam[seam[:, 1] == s]
    bb = b[np.argsort(b[:, 0])]
    f = bb[:, 0].astype(int)
    yd = np.array([fr_val(x, 3) for x in f])
    bb_ = bb[np.isfinite(bb[:, 2])]
    fy = np.array([fr_val(x, 3) for x in bb_[:, 0].astype(int)])
    sp_ = np.array([fr_val(x, 2) for x in bb_[:, 0].astype(int)])
    a = np.abs(bb_[:, 2])
    mo = sp_ > 6
    r_signed = stats.pearsonr(fy, bb_[:, 2]) if len(fy) > 10 else (np.nan, np.nan)
    r_abs = stats.pearsonr(np.abs(fy), a) if len(fy) > 10 else (np.nan, np.nan)
    rs_abs = stats.spearmanr(np.abs(fy), a) if len(fy) > 10 else (np.nan, np.nan)
    bm = ~np.isfinite(bb_[:, 2])
    stats_out["seams"][f"seam{LAB[s]}"] = {
        "seam_x_px": SEAMX[s], "seam_col_index": s,
        "n_frames": int(len(bb_)),
        "dx_p50_px": round(float(np.nanmedian(a)), 2),
        "dx_p95_px": round(float(np.nanpercentile(a, 95)), 2),
        "dx_max_px": round(float(np.nanmax(a)), 2),
        "dx_p50_motion_px": round(float(np.nanmedian(a[mo])), 2) if mo.sum() else None,
        "dx_p50_static_px": round(float(np.nanmedian(a[~mo])), 2),
        "dy_p50_px": round(float(np.nanmedian(np.abs(bb_[:, 3]))), 2),
        "resid_norm_p50": round(float(np.nanmedian(bb_[:, 4])), 3),
        "resid_motion_p50": round(float(np.nanmedian(bb_[mo, 4])), 3) if mo.sum() else None,
        "resid_static_p50": round(float(np.nanmedian(bb_[~mo, 4])), 3),
        "doublet_delta_p50_motion": (round(float(np.nanmedian(bb_[mo, 7])), 1) if mo.sum() else None),
        "doublet_delta_p50_static": round(float(np.nanmedian(bb_[~mo, 7])), 1),
        "pearson_r_signed_dx_vs_yaw": round(float(r_signed[0]), 3),
        "pearson_p_signed": float(r_signed[1]),
        "pearson_r_abs_dx_vs_abs_yaw": round(float(r_abs[0]), 3),
        "pearson_p_abs": float(r_abs[1]),
        "spearman_rho_abs": round(float(rs_abs[0]), 3),
        "verdict": ("measurable: motion/static separated" if
                    (mo.sum() and np.nanmedian(a[mo]) > 1.3 * np.nanmedian(a[~mo])) else
                    "NOT measurable: no motion-vs-static separation (values track scene texture)"),
    }
json.dump(stats_out, open(P("seam_shift_stats.json"), "w"), indent=1, ensure_ascii=False)

# ---------- cut-line detector table (the signature that DID separate static/motion)
Dc = cut["D"]
det = []
for s in range(4):
    c = SEAMX[s]
    w = Dc[max(0, c - 60):c + 60]
    det.append({"seam": f"seam{LAB[s]}", "path_x": c, "seam_x_prior": SEAMX[s], "cut_z_in_band": round(float((w.max() - np.median(Dc)) / (np.median(np.abs(Dc - np.median(Dc))) + 1e-9)), 1),
                "cut_x": int(max(0, c - 60) + w.argmax())})
json.dump({"method": "column-wise fraction of rows where |dI/dx| is a local max, motion-minus-static",
           "detected": det}, open(P("cut_detection.json"), "w"), indent=1, ensure_ascii=False)

# ---------- temporal.csv
tm = tstats
with open(P("temporal.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["item", "class", "stat", "value"])
    for cls in ["static", "mid", "motion"]:
        v = tm[cls]
        w.writerow([f"global_mean_brightness", cls, "median", round(float(np.median(v["mean"])), 2)])
        w.writerow(["frame_absdiff_mean", cls, "p50", round(float(np.median(v["absdiff"])), 3)])
        w.writerow(["frame_absdiff_mean", cls, "p95", round(float(np.percentile(v["absdiff"], 95)), 3)])
        w.writerow(["sharpness_laplacian", cls, "median", round(float(np.median(v["sharp"])), 3)])
        w.writerow(["col_temporal_std", cls, "p50", round(float(np.median(v["cstd"])), 3)])
        w.writerow(["col_temporal_std", cls, "p95", round(float(np.percentile(v["cstd"], 95)), 3)])
        for s in range(4):
            bs = v["bstd"][s]
            w.writerow([f"seam{LAB[s]}(x{SEAMX[s]})_band_temporal_std", cls, "p50", round(float(np.median(bs)), 3)])
            w.writerow([f"seam{s}_band_temporal_std", cls, "p95", round(float(np.percentile(bs, 95)), 3)])
            st = v["step"][s]
            w.writerow([f"seam{LAB[s]}(x{SEAMX[s]})_step_jump", cls, "p95", round(float(np.percentile(np.abs(np.diff(st)), 95)), 3)])
# per-column temporal std cs
np.savetxt(P("temporal_colstd.csv"),
           np.c_[np.arange(W), tm["static"]["cstd"], tm["motion"]["cstd"],
                 tm["static"]["cmean"], tm["motion"]["cmean"]],
           delimiter=",", header="x,col_std_static,col_std_motion,col_mean_static,col_mean_motion",
           comments="", fmt=["%d", "%.4f", "%.4f", "%.3f", "%.3f"])

fig, ax = plt.subplots(3, 1, figsize=(13, 7.5))
ax[0].plot(tm["static"]["cstd"], lw=.7, label="static frames (n=%d)" % tm["static"]["n"])
ax[0].plot(tm["motion"]["cstd"], lw=.7, alpha=.8, label="motion frames (n=%d)" % tm["motion"]["n"])
ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_ylabel("per-column temporal std (log)"); ax[0].set_xlim(0, W)
ax[1].plot(np.arange(4), [np.median(tm["static"]["bstd"][s]) for s in range(4)], "o-", label="static")
ax[1].plot(np.arange(4), [np.median(tm["motion"]["bstd"][s]) for s in range(4)], "s-", label="motion")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([f"{LAB[s]}\nx{SEAMX[s]}" for s in range(4)], fontsize=7)
ax[1].set_ylabel("seam band temporal std (p50)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ax[2].plot(sharp[:, 0], sharp[:, 2], lw=.7, label="Laplacian sharpness")
ax[2].set_ylabel("sharpness"); ax[2].set_xlabel("frame"); ax[2].grid(alpha=.3); ax[2].legend(fontsize=8)
ax2 = ax[2].twinx(); ax2.plot(fr, speed, "r-", lw=.6, alpha=.6, label="|v| px/frame")
ax2.set_ylabel("|v| px/frame", color="r")
plt.tight_layout(); plt.savefig(P("temporal_plot.png"), dpi=110); plt.close()

# ---------- worst / best frames -> 1:1 x2 strips
paths = np.load("/home/a1/hik-4/avm_pipeline/output/20261204-1457_seam-scan16_v1/seam_paths.npy")
resid_f = np.full(623, np.nan)
for s in range(4):
    b = seam[seam[:, 1] == s]
    for r in b:
        resid_f[int(r[0])] = np.nanmax([resid_f[int(r[0])] if np.isfinite(resid_f[int(r[0])]) else -1, r[4]])
ys = np.arange(200, 600)


def strips(frame, tag):
    cap2 = cv2.VideoCapture(VIDEO); cap2.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, f = cap2.read(); cap2.release()
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] * 2.0, 0, 255)          # lift for viewing
    fb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    gb = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
    panels = []
    for s in range(4):
        xc = int(round(np.median(paths[ys, s])))
        crop = fb[200:600, xc - BAND:xc + BAND]
        up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.line(up, (BAND * 2, 0), (BAND * 2, up.shape[0]), (0, 0, 255), 1)
        cv2.putText(up, f"seam {LAB[s]} x={xc}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
        panels.append(up)
        cv2.imwrite(P(f"{tag}_seam{LAB[s]}_1to1.png"),
                    cv2.copyMakeBorder(up, 0, 0, 0, 0, cv2.BORDER_CONSTANT))
    panels = [panels[k] for k in ORDER]
    return np.hstack([np.hstack([p, np.full((p.shape[0], 4, 3), 255, np.uint8)]) for p in panels])


cand = np.where(mov_mask & np.isfinite(resid_f))[0]
cand = cand[np.argsort(resid_f[cand])[::-1][:12]]
worst = sorted(cand[:3].tolist())
best = int(np.where(sta_mask)[0][np.nanargmin(resid_f[np.where(sta_mask)[0]])])
print("worst frames", worst, "best", best)
manifest_frames = {}
for k, f in enumerate(worst, 1):
    cv2.imwrite(P(f"worst{k}_1to1.png"), strips(f, f"worst{k}"))
    manifest_frames[f"worst{k}"] = {"frame": int(f), "yaw_deg_s": round(float(fr_val(f, 3)), 2),
                                     "resid_norm": round(float(resid_f[f]), 3)}
cv2.imwrite(P("best1_1to1.png"), strips(best, "best1"))
manifest_frames["best1"] = {"frame": int(best), "yaw_deg_s": round(float(fr_val(best, 3)), 2),
                            "resid_norm": round(float(resid_f[best]), 3)}

json.dump({"worst_best_frames": manifest_frames,
           "selection": "worst = 3 highest mean per-seam residual among frames with |v|>6 px/frame; "
                        "best = lowest residual among static frames"},
          open(P("frames_selected.json"), "w"), indent=1, ensure_ascii=False)
print("built CSVs/PNGs")
