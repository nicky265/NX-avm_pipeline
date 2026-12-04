#!/usr/bin/env python3
"""Figures for the 20261204-1640_motion_v1 deliverable (ASCII labels only)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1"
ORDER = ["sigma35_old", "ramp8", "ramp6_gain", "ramp4_gain", "hard_N16_gain", "hard_N32_gain"]
COL = {"sigma35_old": "#888888", "ramp8": "#1f77b4", "ramp6_gain": "#2ca02c",
       "ramp4_gain": "#98df8a", "hard_N16_gain": "#d62728", "hard_N32_gain": "#ff7f0e",
       "old_sigma35": "#888888"}
LAB = {"sigma35_old": "sigma35 (old)", "ramp8": "ramp8 soft", "ramp6_gain": "ramp6+gain",
       "ramp4_gain": "ramp4+gain", "hard_N16_gain": "hard N=16 + gain",
       "hard_N32_gain": "hard N=32 + gain",
       "old_sigma35": "sigma35 (old)"}


def fig_sens():
    d = json.load(open(os.path.join(OUT, "sensitivity_table.json"), encoding="utf-8"))
    rows = d["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex="col")
    for col, sweep in enumerate(("yaw", "translation")):
        for row, (key, title) in enumerate((("M1_mean", "M1.mean (lower=better)"),
                                            ("M7_p95", "M7.residual p95 (lower=better)"))):
            ax = axes[row][col]
            for name in ORDER:
                pts = [(r["delta_px"], r[key]) for r in rows
                       if r["strategy"] == name and r["sweep"] == sweep and r[key] is not None]
                if not pts:
                    continue
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3.5,
                        label=LAB[name], color=COL[name],
                        lw=2.2 if "hard" in name or name == "ramp8" else 1.4)
            ax.set_title(f"{title}  vs  {sweep} delta", fontsize=10)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("delta (px)" + ("  = platform yaw" if sweep == "yaw" else
                                              "  = single-camera parallax"))
            if col == 0 and row == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Motion sensitivity of blend weight variants (audit-1840, synthetic warp)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig1_sensitivity.png"), dpi=130)
    plt.close(fig)


def fig_object():
    d = json.load(open(os.path.join(OUT, "object_crossing.json"), encoding="utf-8"))
    rows = d["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in ("ramp8", "hard_N16_gain", "hard_N32_gain"):
        sel = [r for r in rows if r["strategy"] == name]
        x = [r["obj_x_pano"] for r in sel]
        axes[0].plot(x, [r["split_px"] for r in sel], marker="o", ms=3,
                     color=COL[name], label=LAB[name])
        axes[1].plot(x, [r["visible_extent_px"] for r in sel], marker="o", ms=3,
                     color=COL[name], label=LAB[name])
    for ax in axes:
        ax.axvline(d["seam_x_median"], color="k", ls="--", lw=1)
        ax.set_xlabel("object centre pano x (seam 2-1 at dashed line)")
        ax.grid(alpha=0.3)
    axes[0].set_title("camera-to-camera parallax split at seam (px)")
    axes[0].set_ylim(0, 70)
    axes[1].set_title("visible bright extent (px); a single object is 80 px")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("80 px bright bar at 3 m crossing seam (2,1): displacement jump, not missing pixels",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig2_object_crossing.png"), dpi=130)
    plt.close(fig)


def fig_motion():
    d = json.load(open(os.path.join(OUT, "motion_ab_metrics.json"), encoding="utf-8"))
    rows = d["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.2), sharex=True)
    for j, name in enumerate(("old_sigma35", "hard_N16_gain")):
        sel = [r for r in rows if r["strategy"] == name]
        x = [r["frame"] for r in sel]
        axes[0][j].plot(x, [r["M1_mean"] for r in sel], color=COL[name], lw=1.6)
        axes[0][j].set_title(f"{LAB[name]}: M1.mean")
        axes[1][j].plot(x, [r["M7_p95"] for r in sel], color=COL[name], lw=1.6)
        axes[1][j].set_title(f"{LAB[name]}: M7.residual p95")
        axes[1][j].set_xlabel("frame (20 fps)")
        for i in range(2):
            axes[i][j].grid(alpha=0.3)
    fig.suptitle("Synthetic platform motion (yaw 20 deg/s + 0.3 m/s) on replay frames", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig3_motion_ab.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_sens()
    fig_object()
    fig_motion()
    print("figures written")
