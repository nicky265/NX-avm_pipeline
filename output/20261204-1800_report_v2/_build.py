#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the machine-readable metrics table + two collages for
20261204-1800_report_v2.  Read-only w.r.t. all existing runs."""
import json, os, csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/a1/hik-4/avm_pipeline"
OUT = os.path.join(ROOT, "output/20261204-1800_report_v2")
EVAL = os.path.join(ROOT, "output/20261204-1610_eval_v1/20261204-1610_eval_v1_final_table.json")
N32 = os.path.join(ROOT, "output/20261204-1725_seamgain32_v1/metrics.json")

ev = json.load(open(EVAL))
rm = ev["raw_metrics"]
m32 = json.load(open(N32))["metrics"]

COLS = ["base_sigma35", "geom_v1_ramp8", "seam_v1_N16", "seamgain_v1_N16",
        "seamgain32_v1_N32", "ramp4gain_v1", "ramp6gain_v1"]
RUN = {"base_sigma35": "base_v1", "geom_v1_ramp8": "geom_v1", "seam_v1_N16": "seam_v1",
       "seamgain_v1_N16": "seamgain_v1", "ramp4gain_v1": "ramp4gain_v1",
       "ramp6gain_v1": "ramp6gain_v1"}


def get(key, fs, path):
    if key == "seamgain32_v1_N32":
        return get32(fs, path)
    d = rm["%s/%s" % ("audit1840" if fs == "audit1840" else "fullres", RUN[key])]
    m = d["metrics"]
    on = m["M3"].get("onpath") or {}
    return {
        "M1.mean": m["M1"]["mean"], "M1.p90": m["M1"]["p90"],
        "M1*.band": m["M1_star"]["band"], "M2.frac": m["M2"]["frac"],
        "M2*.frac": m["M2_star"]["frac"], "M3.onpath.p95": on.get("step_p95"),
        "M3a.step_p50": m["M3"]["a_step_p50"], "M3b.step_p50": m["M3"]["b_step_p50"],
        "M4.med_far": m["M4"]["med_far"], "M5.spread(band25)": m["M5"]["band25"],
        "M6.psnr": m["M6"]["psnr"], "M7.residual_p95": m["M7"]["residual_p95"],
    }[path]


# N=32: audit 全量来自 metrics.json；fullres 只评了 README 里那几项
N32_FULLRES = {
    "M1.mean": 8.0324, "M1.p90": 21.5678, "M1*.band": 0.2045, "M2.frac": 0.0021,
    "M2*.frac": 0.1159, "M3.onpath.p95": 2.0312, "M6.psnr": 32.4174,
    "M7.residual_p95": 0.8121,
    # 权重只与 weight.bin 有关，与帧集无关
    "M5.spread(band25)": 0.021553,
    # M3a/M3b 依赖帧，N=32 的 fullres 未评；M4 依赖被测权重，也未评
    "M3a.step_p50": None, "M3b.step_p50": None, "M4.med_far": None,
}
N32_AUDIT = {
    "M1.mean": m32["M1"]["mean"], "M1.p90": m32["M1"]["p90"],
    "M1*.band": m32["M1_star"]["band"], "M2.frac": m32["M2"]["frac"],
    "M2*.frac": m32["M2_star"]["frac"],
    "M3.onpath.p95": m32["M3"]["onpath"]["step_p95"],
    "M3a.step_p50": m32["M3"]["a_step_p50"], "M3b.step_p50": m32["M3"]["b_step_p50"],
    "M4.med_far": m32["M4"]["med_far"], "M5.spread(band25)": m32["M5"]["band25"],
    "M6.psnr": m32["M6"]["psnr"], "M7.residual_p95": m32["M7"]["residual_p95"],
}


def get32(fs, path):
    return N32_AUDIT[path] if fs == "audit1840" else N32_FULLRES[path]


ROWS = [
    ("M1.mean", "灰阶", "带内加权两路亮度差绝对均值；硬缝后活跃像素变少，允许升高"),
    ("M1.p90", "灰阶", "同上 p90"),
    ("M1*.band", "灰阶", "固定参考带(8°,w_min=0.05,735,035 px=31.155%)归一的重影能量，验收主指标"),
    ("M2.frac", "占比", "min(w_a,w_b)>0.05 且 |ΔI|>25 灰的像素占参考带比例"),
    ("M2*.frac", "占比", "权重无关的潜在重影（场景/几何变化检查，同 LUT 组内比）"),
    ("M3.onpath.p95", "灰阶", "沿实际缝路径相邻两列台阶 p95，硬缝版主指标"),
    ("M3a.step_p50", "%", "缝 ±16px 等权窗口相对亮度差中位；窗口会跨到不同场景列"),
    ("M3b.step_p50", "%", "缝两侧带宽窗口总亮度差中位；同上，内容驱动"),
    ("M4.med_far", "px", "远场(|d|<=1px)块相位相关位移中位；同 LUT 组内可比"),
    ("M5.spread(band25)", "占比", "次大权重 >=0.25 的像素占比 = 双影带面积；只由 weight.bin 决定"),
    ("M6.psnr", "dB", "与固定参考真值(geom_v1 max-weight 单相机)的 PSNR；硬缝换相机后偏低"),
    ("M7.residual_p95", "灰阶", "输出与参考 top-2 单路取较近者的残差 p95；硬缝恒低"),
]

if __name__ == "__main__":
    rows = []
    for fs in ("audit1840", "fullres"):
        for key, unit, note in ROWS:
            rec = {"frame_set": fs, "metric": key, "unit": unit}
            for c in COLS:
                v = get(c, fs, key)
                rec[c] = "" if v is None else ("%.4f" % v if isinstance(v, float) else v)
            rec["note"] = note.replace(",", "；")
            rows.append(rec)
    p = os.path.join(OUT, "20261204-1800_report_v2_table_metrics.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame_set", "metric", "unit"] + COLS + ["note"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", p, len(rows), "rows")

    # ---- 图 1：四阶段全景（从 eval montage 裁 4 格 1024x256）----
    mon = Image.open(os.path.join(ROOT, "output/20261204-1610_eval_v1/"
                                 "20261204-1610_eval_v1_panorama_montage_audit1840.png")).convert("RGB")
    assert mon.size == (3072, 512), mon.size
    cells = [("base_v1", 0, 0, "① 旧 LUT + σ35° 宽高斯（缺陷版）"),
             ("geom_v1", 1024, 0, "② 几何重投影 + ramp8° 软权重"),
             ("seam_v1", 2048, 0, "③ DP 硬缝 N=16（无增益）"),
             ("seamgain_v1", 0, 256, "④ 硬缝 + 增益 N=16（交付版仅差羽化 16→32）")]
    W, H, BAR = 1024, 256, 30
    fig = Image.new("RGB", (W * 2, (H + BAR) * 2 + 34), "white")
    d = ImageDraw.Draw(fig)
    F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    try:
        font = ImageFont.truetype(F, 19, index=2)   # index 2 = SC
        font2 = ImageFont.truetype(F, 21, index=2)
    except Exception:
        font = font2 = ImageFont.load_default()
    d.text((10, 8), "Figure 1  audit-1840 全景：四阶段（每格 1024x256，原图 1:3 缩）", fill="black", font=font2)
    for i, (name, x0, y0, desc) in enumerate(cells):
        cx, cy = (i % 2) * W, 34 + (i // 2) * (H + BAR)
        crop = mon.crop((x0, y0, x0 + W, y0 + H))
        fig.paste(crop, (cx, cy + BAR))
        d.rectangle([cx, cy, cx + W - 1, cy + BAR - 1], fill=(24, 24, 24))
        d.text((cx + 8, cy + 5), desc, fill=(255, 220, 120), font=font)
    p1 = os.path.join(OUT, "20261204-1800_report_v2_fig1_four_stages.png")
    fig.save(p1, optimize=True)
    print("wrote", p1, fig.size)

    # ---- 图 2：实拍运动 A/B 1:1 局部（f0077 左半，A 上 B 下）----
    src = Image.open(os.path.join(ROOT, "output/20261204-1740_motionab_v1/"
                                  "20261204-1740_motionab_v1_f0077_AB_3072x1536.png")).convert("RGB")
    assert src.size == (3072, 1536), src.size
    x0, x1 = 0, 1536
    A = src.crop((x0, 0, x1, 768))
    B = src.crop((x0, 768, x1, 1536))
    LBL = 34
    f2 = Image.new("RGB", (x1 - x0, LBL * 2 + 768 * 2), "white")
    d2 = ImageDraw.Draw(f2)
    d2.text((8, 6), "A  旧 LUT + sigma35  (Calibration/2027-12-4_1_1840)", fill=(200, 30, 30), font=font2)
    f2.paste(A, (0, LBL))
    d2.text((8, LBL + 768 + 6), "B  交付版：geom_v1 + gain + DP 接缝 N=32", fill=(20, 110, 20), font=font2)
    f2.paste(B, (0, LBL * 2 + 768))
    p2 = os.path.join(OUT, "20261204-1800_report_v2_fig2_motion_ab_f0077.png")
    f2.save(p2, optimize=True)
    print("wrote", p2, f2.size)
