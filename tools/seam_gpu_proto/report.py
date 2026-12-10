#!/usr/bin/env python3
"""Turn the bench logs into the deliverable timing.csv / parity tables / arch.png.

  python3 report.py --out avm_pipeline/output/20261210-1450_seamgpu_v1

Reads /tmp/bench_run1.log, /tmp/bench_run2.log, /tmp/bench_n1.log and
/tmp/parity_all.log (paths overridable with --logs).
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

STAGE_LABEL = {
    "A_remap": "A remap 1/N grey (4 cams)",
    "B_abs": "B cost |Ia-Ib|",
    "B_grad": "B cost 0.4Ec+0.4Eg + band p5/p95",
    "C_dp": "C DP (block/seam)",
    "C_dp1w": "C DP (warp/seam, 1 SM)",
    "C_filter": "C median9+MA9+clip",
    "C_dp_filter": "C DP+filter",
    "D_offsets": "D int16 offsets 768x4",
    "D_bandw": "D band feather weights",
    "D_bandw16": "D band feather weights feather=16",
    "D_fullw": "D full feather fill",
    "U_off_pin": "upload 6KB int16 pinned",
    "U_off_page": "upload 6KB int16 pageable",
    "U_w_pin": "upload 37.7MB weights pinned",
    "U_w_page": "upload 37.7MB weights pageable",
    "E2E": "end-to-end (block DP)",
    "E2E_1w": "end-to-end (warp DP)",
    "E2E_1seam": "end-to-end (1 seam only)",
}


def parse_bench(paths):
    rows = []
    for path in paths:
        run = os.path.basename(path).replace("bench_", "").replace(".log", "")
        n = None
        with open(path) as f:
            for line in f:
                parts = line.strip().split(",")
                if parts[0] == "SCALE":
                    n = int(parts[1])
                elif parts[0] == "TIMING":
                    rows.append(
                        dict(run=run, n=int(parts[2]), stage=parts[1], seams=int(parts[3]),
                             p50=float(parts[4]), p95=float(parts[5]), iters=int(parts[6]),
                             note=",".join(parts[7:])))
                elif parts[0] == "DEVICE":
                    print("device:", line.strip())
    return rows


def write_timing(rows, out):
    path = os.path.join(out, "20261210-1450_seamgpu_v1_timing.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scale_N", "grid_h", "grid_w", "stage", "label", "seams", "p50_ms",
                    "p95_ms", "iters", "note", "run"])
        for r in rows:
            h = {4: 192, 2: 384, 1: 768}[r["n"]]
            wd = {4: 768, 2: 1536, 1: 3072}[r["n"]]
            w.writerow([r["n"], h, wd, r["stage"], STAGE_LABEL.get(r["stage"], ""),
                        r["seams"], f"{r['p50']:.4f}", f"{r['p95']:.4f}", r["iters"],
                        r["note"], r["run"]])
    return path


def write_parity(path, out):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if p[0] != "PARITY":
                continue
            kv = dict(x.split("=", 1) for x in p[2:])
            rows.append(dict(check=p[1], n=int(kv["n"]), vmax=float(kv["max"]),
                             mean=float(kv["mean"]), p95=float(kv["p95"]),
                             gt05=int(kv["gt0.5"]), gt1=int(kv["gt1"])))
    csvp = os.path.join(out, "20261210-1450_seamgpu_v1_parity.csv")
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "rows_or_px", "max_abs_diff", "mean_abs_diff", "p95_abs_diff",
                    "rows_gt_0.5", "rows_gt_1.0"])
        for r in rows:
            w.writerow([r["check"], r["n"], f"{r['vmax']:.6f}", f"{r['mean']:.6f}",
                        f"{r['p95']:.6f}", r["gt05"], r["gt1"]])
    return rows, csvp


def draw_arch(out):
    fig, ax = plt.subplots(figsize=(12.2, 5.0), dpi=150)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                    linewidth=1.2, edgecolor="#333", facecolor=color))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10,
                fontweight="bold")
        ax.text(x + w / 2, y + h - 0.50, sub, ha="center", va="top", fontsize=7.4,
                linespacing=1.35)

    box(0.15, 2.55, 1.55, 1.9, "4x BGR 1840²", "cam0..cam3\n(GPU textures,\nbilinear)",
        "#e8eef7")
    box(2.05, 2.45, 2.35, 2.1, "A  low-res grey remap", "per camera, 1/N grid\n"
        "tex2D(map/N) -> grey,valid\nN=4: 768x192 (0.56 ms)\nN=2: 1536x384", "#dcebdc")
    box(4.75, 2.45, 2.5, 2.1, "B  per-seam cost map", "band = corridor mask\n"
        "abs: |Ia-Ib|\ngrad: 0.4Êc+0.4Êg\n(hist p5/p95 in band)", "#fdf1d6")
    box(7.6, 2.45, 2.45, 2.1, "C  DP (Viterbi)", "1 block per seam, cols parallel\n"
        "rows serial, shared D(r,x)\n1/4: 0.30 ms  |  1/2: 0.60 ms", "#f6dcdc")
    box(10.35, 2.45, 1.7, 2.1, "D  outputs", "int16 offs 768x4\n6 KB\n(opt) feather\n"
        "3072x768x4 = 37.7 MB\nband rewrite 0.11 ms", "#e6e0f2")

    for x0, x1 in [(1.70, 2.05), (4.40, 4.75), (7.25, 7.60), (10.05, 10.35)]:
        ax.annotate("", xy=(x1, 3.5), xytext=(x0, 3.5),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444"))

    box(4.75, 0.25, 2.5, 1.75, "post-filter (in C block)", "median9 -> MA9 -> clip\n"
        "to x_eq +- corridor\n0.04 ms (1/4)", "#f0f0f0")
    ax.annotate("", xy=(8.0, 2.45), xytext=(8.0, 2.03),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#666"))
    ax.text(8.12, 2.12, "path rows", fontsize=7.2, color="#555")

    ax.text(6.1, 4.85, "seam_gpu_proto: per-frame seam placement on GPU (Orin, 4 SM)",
            ha="center", fontsize=11.5, fontweight="bold")
    ax.text(6.1, 0.05, "measured 1/4 grid, 4 seams: 1.52 ms end-to-end  "
            "(A 0.57 + B 0.56 + DP 0.30 + filter 0.04 + offsets 0.01)",
            ha="center", fontsize=8.2, style="italic", color="#333")
    p = os.path.join(out, "20261210-1450_seamgpu_v1_arch.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/a1/hik-4/avm_pipeline/output/20261210-1450_seamgpu_v1")
    ap.add_argument("--logs", nargs="*", default=["/tmp/bench_run1.log", "/tmp/bench_run2.log",
                                                  "/tmp/bench_run3.log", "/tmp/bench_n1.log"])
    ap.add_argument("--parity", default="/tmp/parity_all.log")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = parse_bench(a.logs)
    print("timing rows:", len(rows), write_timing(rows, a.out))
    prow, pcsv = write_parity(a.parity, a.out)
    print("parity rows:", len(prow), pcsv)
    print("arch:", draw_arch(a.out))

    # stability: same stage/scale/seams in run1 vs run2
    key = {}
    for r in rows:
        key.setdefault((r["run"], r["n"], r["stage"], r["seams"]), r["p50"])
    print("\nrun-vs-run p50 ms (run1 / run2):")
    for k, v in sorted(key.items()):
        if k[0] != "run1":
            continue
        other = key.get(("run2", k[1], k[2], k[3]))
        if other is None:
            continue
        print(f"  N={k[1]} {k[2]:10s} seams={k[3]}: {v:.4f} / {other:.4f} "
              f"({100 * (other - v) / v:+.1f}%)")


if __name__ == "__main__":
    main()
