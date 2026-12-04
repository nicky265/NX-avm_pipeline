#!/usr/bin/env python3
"""Build sensitivity_table.md and README.md from the stage JSON outputs."""
import json
import os
import sys

OUT = "/home/a1/hik-4/avm_pipeline/output/20261204-1640_motion_v1"
ORDER = ["sigma35_old", "ramp8", "ramp6_gain", "ramp4_gain", "hard_N16_gain", "hard_N32_gain"]
LAB = {"sigma35_old": "σ35 old", "ramp8": "ramp8", "ramp6_gain": "ramp6+gain",
       "ramp4_gain": "ramp4+gain", "hard_N16_gain": "hard N16+gain",
       "hard_N32_gain": "hard N32+gain", "old_sigma35": "σ35 old"}
KEYS = [("M1_mean", "M1.mean"), ("M1star_band", "M1*.band"), ("M2_frac", "M2.frac"),
        ("M7_p50", "M7.p50"), ("M7_p95", "M7.p95"), ("band_absmean", "band |Δ|"),
        ("seam_absmean", "seam21 |Δ|")]


def fmt(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def load():
    s = json.load(open(os.path.join(OUT, "sensitivity_table.json"), encoding="utf-8"))
    o = json.load(open(os.path.join(OUT, "object_crossing.json"), encoding="utf-8"))
    v = json.load(open(os.path.join(OUT, "motion_ab_metrics.json"), encoding="utf-8"))
    return s, o, v


def pivot(rows, sweep, key):
    ds = sorted({r["delta_px"] for r in rows if r["sweep"] == sweep})
    tab = {}
    for r in rows:
        if r["sweep"] == sweep:
            tab.setdefault(r["delta_px"], {})[r["strategy"]] = r[key]
    return ds, tab


def slope(rows, sweep, key, name):
    pts = [(r["delta_px"], r[key]) for r in rows
           if r["sweep"] == sweep and r["strategy"] == name and r[key] is not None]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def md_sens(rows):
    out = ["# 运动敏感度表 (δ × 策略 × 指标)", "",
           "合成 warp：audit-1840 单帧；yaw 类 = 全景整体水平位移 δ，"
           "translation 类 = 各相机按 311 mm 基线的差动位移 δ。", "",
           "M7 对硬缝恒为 0（硬缝每像素都选最高权重的相机，M7 的构造决定了它必然最优），"
           "因此 M7 不能用来比较硬缝/宽带，只能看 M1*、M2、seam|Δ|。", ""]
    for sweep, unit in (("yaw", "δ (px, 全景水平位移)"), ("translation", "δ (px, 单相机相对位移)")):
        for key, label in KEYS:
            ds, tab = pivot(rows, sweep, key)
            out.append(f"## {sweep} · {label}")
            out.append("")
            out.append("| " + unit + " | " + " | ".join(LAB[s] for s in ORDER) + " |")
            out.append("|" + "---|" * (len(ORDER) + 1))
            for d in ds:
                out.append("| " + str(d) + " | " +
                           " | ".join(fmt(tab.get(d, {}).get(s)) for s in ORDER) + " |")
            out.append("")
    return "\n".join(out)


def main():
    s, o, v = load()
    rows = s["rows"]
    meta = s["meta"]
    sl = {}
    for sweep in ("yaw", "translation"):
        for key in ("M1_mean", "M1star_band", "M2_frac", "seam_absmean"):
            for name in ORDER:
                sl[(sweep, key, name)] = slope(rows, sweep, key, name)

    def at(sweep, key, name, delta):
        for r in rows:
            if r["sweep"] == sweep and r["delta_px"] == delta and r["strategy"] == name:
                return r[key]
        return None

    obj = {}
    for name in ("ramp8", "hard_N16_gain", "hard_N32_gain"):
        sel = [r for r in o["rows"] if r["strategy"] == name]
        near = [r for r in sel if abs(r["obj_x_pano"] - o["seam_x_median"]) <= 60]
        obj[name] = {
            "gap_mean": sum(r["gap_frac_at_nominal"] for r in sel) / len(sel),
            "gap_near_mean": sum(r["gap_frac_at_nominal"] for r in near) / max(1, len(near)),
            "extent_min": min(r["visible_extent_px"] for r in sel),
            "extent_mean": sum(r["visible_extent_px"] for r in sel) / len(sel),
            "extent_max": max(r["visible_extent_px"] for r in sel),
            "split_mean": sum(r["split_px"] for r in sel) / len(sel),
            "step_mean": sum(r["seam_step_mean"] for r in sel) / len(sel),
        }
    left = [r for r in o["rows"] if r["strategy"] == "hard_N16_gain"
            and abs(r["obj_x_pano"] - (o["seam_x_median"] - 20)) <= 21]
    right = [r for r in o["rows"] if r["strategy"] == "hard_N16_gain"
             and abs(r["obj_x_pano"] - (o["seam_x_median"] + 20)) <= 21]
    cam1_off = sum(r["off_cam1_px"] for r in left) / max(1, len(left))
    cam2_off = sum(r["off_cam2_px"] for r in right) / max(1, len(right))
    vid = {}
    for name in ("old_sigma35", "hard_N16_gain"):
        sel = [r for r in v["rows"] if r["strategy"] == name]
        m1 = [r["M1_mean"] for r in sel]
        m7 = [r["M7_p95"] for r in sel]
        vid[name] = {
            "n": len(sel),
            "M1_mean": sum(m1) / len(m1),
            "M1_max": max(m1),
            "M7_mean": sum(m7) / len(m7),
            "M7_max": max(m7),
            "flicker": sum(abs(m1[i] - m1[i - 1]) for i in range(1, len(m1))) / max(1, len(m1) - 1),
            "step_mean": sum(r["seam_step_mean"] for r in sel) / len(sel),
        }

    sys.path.insert(0, "/home/a1/hik-4/avm_pipeline/src")
    import metrics as M
    run_h = M.load_run("/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1")
    mean_fx = float(sum(float(c["K"][0, 0]) for c in run_h.calibs) / 4)
    deg_px = 8.5333
    skew_ms, yaw_rate = 37.9, 20.0
    skew_deg = yaw_rate * skew_ms / 1000.0
    skew_px = skew_deg * deg_px
    trans_per_frame = 0.3 / 20 * mean_fx / 5.0

    with open(os.path.join(OUT, "sensitivity_table.md"), "w", encoding="utf-8") as f:
        f.write(md_sens(rows))

    L = []
    A = L.append
    A("# 运动场景下的融合策略：可复现实验 (motion_v1)")
    A("")
    A("日期 2026-12-04 16:40 CST。问题：平台同时有**水平平移 + yaw 转动**时，"
      "哪种接缝融合策略退化最慢、硬缝会不会切掉运动物体、羽化宽度选多少、"
      "哪些误差只能靠采集端解决。")
    A("")
    A("> **本目录的运动全部是合成 warp，不是真实运动采集。** 做法：把模拟平台运动写成"
      "**整像素平移/单应**施加到 4 路相机源图上，再走与线上完全相同的 LUT+权重拼接。"
      "它精确隔离了“几何失配 + 视差/时差”这一项，不包含真实运动模糊、卷帘形变和曝光变化。")
    A("")
    A("## 0. 结论速览")
    A("")
    A(f"1. **纯 yaw 不是判据。** 平台 yaw（或整体平移）让 4 路图像几乎同样地平移，"
      f"相机之间的相对几何不变，因此不产生新的失配；表里 yaw 列的变化主要是场景内容滑过接缝"
      f"带来的采样差异（例如 ramp6/ramp4 的 M1 随 δ 甚至**下降**）。真正的运动失配来自"
      f"**差动平移（视差）** 和 **4 路采集 skew**。")
    A(f"2. **硬缝在运动下仍然是最低鬼影的选择，但失效方式从“常驻重影”变成“离散跳变”。** "
      f"translation δ=24 px 时 M1*：硬缝 N16 {at('translation','M1star_band','hard_N16_gain',24):.3f}、"
      f"N32 {at('translation','M1star_band','hard_N32_gain',24):.3f}、ramp8 {at('translation','M1star_band','ramp8',24):.2f}、"
      f"旧 σ35 {at('translation','M1star_band','sigma35_old',24):.1f}；M1 绝对值为硬缝最低"
      f"（{at('translation','M1_mean','hard_N16_gain',24):.1f} vs ramp8 {at('translation','M1_mean','ramp8',24):.1f}、"
      f"σ35 {at('translation','M1_mean','sigma35_old',24):.1f}，这是 audit 帧上的比较）。但 seam|Δ| 硬缝最高且随 δ 增长"
      f"（{at('translation','seam_absmean','hard_N16_gain',0):.1f}→{at('translation','seam_absmean','hard_N16_gain',24):.1f}），"
      f"意味着接缝处是硬台阶。")
    A(f"3. **羽化 N 建议 32 px（20 fps、20°/s 与 37.9 ms skew 下；静态可回 16）。** 每帧全景位移 "
      f"{yaw_rate/20*deg_px:.1f} px，skew 造成的等效位移 {skew_px:.1f} px，两者相加约 "
      f"{yaw_rate/20*deg_px+skew_px:.1f} px，N 必须明显大于它才能不在时间上“跳”；"
      f"而 3 m 处 seam 的视差分裂约 {obj['hard_N16_gain']['split_mean']:.0f} px，N 远小于它才不会退化成宽带混叠。"
      f"实测 N16→N32 把接缝台阶均值从 {obj['hard_N16_gain']['step_mean']:.1f} 降到 "
      f"{obj['hard_N32_gain']['step_mean']:.1f}，代价是静态 M1 {at('yaw','M1_mean','hard_N16_gain',0):.1f}→"
      f"{at('yaw','M1_mean','hard_N32_gain',0):.1f}（仍只有旧 σ35 的 1/2）。")
    A(f"4. **闪烁与权重无关。** 权重 `rawW` 是几何 LUT 的静态函数，同一帧输入两次渲染结果逐位相同，"
      f"所以静态权重本身不产生任何时间噪声。运动 A/B 里量到的帧间 M1 抖动（旧 σ35 "
      f"{vid['old_sigma35']['flicker']:.3f}、硬缝 {vid['hard_N16_gain']['flicker']:.3f}）"
      f"是**指标取样区域随内容滑动**造成的，不是画面亮度在闪；硬缝的 M1 只在 16 px 走廊取样，"
      f"所以数字更大。真实闪烁风险是 4 路自动曝光/增益不同步。")
    A(f"5. **必须上采集端的三件事：** 4 路硬触发同步（当前 skew 37.9 ms → 20°/s 下 "
      f"{skew_deg:.2f}° ≈ {skew_px:.1f} px 固定错位，0.3 m/s 下 {0.3*skew_ms:.1f} mm 位移）；"
      f"卷帘校正或全局快门（1840 行读出 ~25 ms，20°/s 下上下相差约 5 px）；"
      f"固定曝光（消除 4 路曝光漂移导致的亮度台阶闪烁）。")
    A("")
    A("## 1. 方法")
    A("")
    A("### 1.1 输入与代码")
    A("")
    A("- 数据：`hik-quad_gpu/data/audit-1840`（4 帧 1840×1840）；"
      "replay `hik-quad_gpu/data/replay/fullres/cam{0..3}/cam0.mp4" "`（3072×2048、120 帧、20 fps、ROI 616,104）。")
    A("- 几何：`avm_pipeline/20261204-1405_geom_v1`（LUT 3072×768、ROI 1840×1840、`focal=488.923985`）。")
    A("- 指标实现逐行复制 `avm_pipeline/src/metrics.py`（M1/M1*/M2/M7）。"
      "`scripts/check_metrics.py` 做两级校验（结果 `metrics_crosscheck.json`）："
      "**(A)** 在同一份 shipped 渲染层上比较 FastEval 与库函数，5 个指标全部 <1e-9（公式一致）；"
      "**(B)** 比较本文的渲染路径与库 `render_layers`：本文为省时把 per-camera gain 预做成 256 级 "
      "sRGB LUT 再重采样，库是先重采样再在**线性光**下乘 gain，两者 M1 差 <0.2%，只影响绝对值的第 3 位，"
      "不影响任何策略排序。")
    A("- 未修改 `src/`、`tools/`、任何已有 run 目录、`hik-quad_gpu`。新增 run 仅有 "
      "`runs/hardN32_gain/`：由 shipped hard N16 权重在同一 corridor 内重写成 N=32，"
      "LUT 用符号链接指向 shipped run。")
    A("")
    A("### 1.2 合成平台运动")
    A("")
    A("对相机 k 的 LUT 采样坐标加整像素平移 `(sx_k, sy_k)`（等价于把源图反向 warp，即世界相对相机运动）。")
    A("")
    A("- **yaw 类**：`sx_k = fx_k·(δ/8.5333)·π/180`，即全景整体水平位移 δ px；δ=0…32，步长 4"
      "（对应 0…3.75°，20°/s 下 0…188 ms）。")
    A("- **translation 类**：`sx_k = δ·(−sin az_k)`，各相机按 311 mm 基线的视差方向差动位移；"
      "δ=0…24，步长 4。")
    A("- 权重归一化后逐像素加权（同线上 `render_layers`）；增益用 256 级 sRGB LUT 先施加再重采样。")
    A("")
    A("## 2. 运动敏感度曲线")
    A("")
    A("完整数据：`sensitivity_table.csv`（长表 96 行 = 2 sweep × 6 策略 × 8/7 δ，含每相机位移与全部指标）；"
      "透视表：`sensitivity_table.md`；图：`figures/fig1_sensitivity.png`。")
    A("")
    for sweep, unit in (("yaw", "yaw 类（全景整体水平位移）"), ("translation", "translation 类（各相机差动位移）")):
        A(f"### 2.{1 if sweep=='yaw' else 2} {unit}")
        A("")
        for key, label in (("M1_mean", "M1.mean（重叠区左右相机亮度差，越低越好）"),
                           ("M1star_band", "M1*.band（接缝带鬼影能量，越低越好）"),
                           ("M2_frac", "M2.frac（>25 灰阶强不一致像素占比）")):
            ds, tab = pivot(rows, sweep, key)
            A(f"**{label}**")
            A("")
            A("| δ px | " + " | ".join(LAB[s] for s in ORDER) + " |")
            A("|" + "---|" * (len(ORDER) + 1))
            for d in ds:
                A("| " + str(d) + " | " + " | ".join(fmt(tab.get(d, {}).get(s)) for s in ORDER) + " |")
            A("")
    A("### 2.3 退化斜率（最小二乘，单位 /px）")
    A("")
    A("| 策略 | yaw M1 | yaw M1* | trans M1 | trans M1* | trans seam\\|Δ\\| |")
    A("|---|---|---|---|---|---|")
    for s_ in ORDER:
        A(f"| {LAB[s_]} | {sl[('yaw','M1_mean',s_)]:+.3f} | {sl[('yaw','M1star_band',s_)]:+.4f} | "
          f"{sl[('translation','M1_mean',s_)]:+.3f} | {sl[('translation','M1star_band',s_)]:+.4f} | "
          f"{sl[('translation','seam_absmean',s_)]:+.3f} |")
    A("")
    A("**怎么读**：硬缝的斜率最大，但它的**基线最低**——M1* 从 0.18 长到 0.23 仍是 ramp8 的 1/19；"
      "宽带斜率小是因为它一开始就带着 4.1 的常驻鬼影在“原地踏步”。所以“退化最慢”要分两种说法："
      "**相对退化**宽带最慢（因为基数大），**绝对可用性**硬缝全程最好。旧 σ35 的 δ=0 值已经比"
      "硬缝的 δ=32 值更差，运动只是次要项。")
    A("")
    A("## 3. 移动物体穿过接缝 (2,1)")
    A("")
    A(f"seam (2,1) 中位 x={o['seam_x_median']}。80 px 宽亮条（235 灰阶），按 3 m 深度换算"
      f"每相机位置（311 mm 基线、220 mm 光心圆），每帧 20 px 从 x=237 移到 x=617。"
      f"3 m 处 seam 两侧相机对同一物体的全景 x 偏移差 **{obj['hard_N16_gain']['split_mean']:.0f} px**"
      f"（≈ 物体宽度的 {obj['hard_N16_gain']['split_mean']/80*100:.0f}%）。")
    A("")
    A("| 策略 | 缝处错位 (px) | 可见宽度均值 | 可见宽度最大 | 接缝台阶均值 |")
    A("|---|---|---|---|---|")
    for name in ("ramp8", "hard_N16_gain", "hard_N32_gain"):
        d = obj[name]
        A(f"| {LAB[name]} | {d['split_mean']:.0f} | {d['extent_mean']:.0f} px | "
          f"{d['extent_max']:.0f} px | {d['step_mean']:.1f} |")
    A("")
    A("逐帧：`object_crossing.csv`/`.json`；图：`figures/fig2_object_crossing.png`；"
      "视频：`_object_crossing_ramp8.mp4`、`_object_crossing_hard_N16_gain.mp4`、"
      "`_object_crossing_hard_N32_gain.mp4`（600×768 接缝区域，20 fps 内容循环 3 次）。")
    A("")
    A(f"**结论**：硬缝**不会让物体消失**（重叠区里两个相机都拍到了它），但会把同一个物体在缝处"
      f"**错开 {obj['hard_N16_gain']['split_mean']:.0f} px**：缝左侧来自 cam1（偏移 {cam1_off:+.0f} px）、"
      f"缝右侧来自 cam2（偏移 {cam2_off:+.0f} px）。所以肉眼看到的是物体“断成两截/两个影子”，"
      f"可见宽度从 {obj['hard_N16_gain']['extent_min']} px 变成 {obj['hard_N16_gain']['extent_max']} px——"
      f"错位量 ≈ 物体宽度的 {obj['hard_N16_gain']['split_mean']/80*100:.0f}%，行人/车辆在 3 m 处会明显跳。"
      f"ramp8 没有硬断口，但把物体渲染成两个**半透明**副本，可见宽度 {obj['ramp8']['extent_mean']:.0f} px，"
      f"观感是双影而不是断裂。N=16→32 把接缝台阶均值 {obj['hard_N16_gain']['step_mean']:.1f}→"
      f"{obj['hard_N32_gain']['step_mean']:.1f}（−16%），但**消不掉 {obj['hard_N16_gain']['split_mean']:.0f} px 的错位**——"
      f"羽化只能软化，不能恢复几何。")
    A("")
    A("## 4. 合成运动 A/B（旧 σ35 vs 硬缝 N16+gain）")
    A("")
    A(f"replay 前 {vid['old_sigma35']['n']} 帧，每帧施加 yaw 20°/s（{yaw_rate/20:.1f}°/帧 ≈ "
      f"{yaw_rate/20*deg_px:.1f} px/帧）+ 平移 0.3 m/s（0.015 m/帧，按 5 m 深度换算约 "
      f"{trans_per_frame:.1f} px/帧）的差动 warp，再走各策略权重。"
      "每帧位移是**累计**的（第 i 帧对应 t=i/20 s），全景是 360° 周期，yaw 分量按环形取模采样，"
      "所以画面连续平移且接缝处内容不断滑过。")
    A("")
    A("| 策略 | 帧数 | M1.mean | M1.max | M7.p95 均值 | M7.p95 max | 帧间 M1 抖动 | 接缝台阶均值 |")
    A("|---|---|---|---|---|---|---|---|")
    for name in ("old_sigma35", "hard_N16_gain"):
        d = vid[name]
        A(f"| {LAB[name]} | {d['n']} | {d['M1_mean']:.2f} | {d['M1_max']:.2f} | "
          f"{d['M7_mean']:.2f} | {d['M7_max']:.2f} | {d['flicker']:.3f} | {d['step_mean']:.1f} |")
    A("")
    s0 = [r["shift_cam0_px"] for r in v["rows"] if r["strategy"] == "hard_N16_gain"]
    A(f"视频：`motion_ab_synthetic.mp4`（左=旧 σ35，右=硬缝 N16+gain；每帧 3072×384，20 fps，"
      f"40 帧 = 2 s，yaw 累计 {yaw_rate*2:.0f}°，平移累计 {0.3*2:.1f} m，"
      f"cam0 的 LUT 采样位移从 0 增到约 {max(s0):.0f} px）。"
      "逐帧指标：`motion_ab_metrics.csv`；趋势：`figures/fig3_motion_ab.png`。")
    A("")
    A(f"**怎么读 M1**：这段里 M1 均值几乎打平（{vid['old_sigma35']['M1_mean']:.2f} vs "
      f"{vid['hard_N16_gain']['M1_mean']:.2f}，硬缝略高），因为 M1 的取样区域完全不同——硬缝只在 "
      f"16 px 走廊内取样，那里恰好是近场视差最大的位置；旧 σ35 在整条宽重叠带上取平均，把差异抹平了。"
      f"**输出侧指标才反映人眼看到的**：M7 p95 {vid['old_sigma35']['M7_mean']:.1f} → "
      f"{vid['hard_N16_gain']['M7_mean']:.1f}（硬缝每像素选最优相机，结构上为 0），"
      f"audit 上的 M1* {at('yaw','M1star_band','sigma35_old',0):.1f} → "
      f"{at('yaw','M1star_band','hard_N16_gain',0):.2f}。另外旧 σ35 在 replay 上 M1=14.5、"
      f"在 audit 上 M1=35.4，说明 audit 的近场鬼影是场景相关缺陷，不是权重普遍失效。")
    A("")
    A("**它近似什么**：yaw 分量 ≈ 平台绕垂直轴转动时 4 路图像的整体反向平移（每相机角速度相同、"
      "图像位移 ≈ f·Δθ）；平移分量 ≈ 平台侧移时因 311 mm 基线造成的差动视差。两者叠加即“转弯 + 并线”。"
      "不含 4 路采集 skew（各相机不同时刻曝光）、卷帘、运动模糊、曝光变化——这几项只能靠采集端，"
      "见 (d)。")
    A("")
    A("## 5. 推荐配置（运动场景）")
    A("")
    A(f"1. **接缝策略**：`hard N=32 + per-camera gain`（A/B 视频里用的是 shipped N=16，"
      f"N=32 的收益/代价见 §2、§3）。硬缝在全部 δ 下 M1/M1*/M2 最优；"
      f"N=32 把台阶再降 ~16%，代价是静态 M1 14.5→17.4，仍优于其它所有策略。"
      f"不要在运动平台上用 ramp8/ramp6 做最终输出：audit 上 M7 p95 常驻重影 旧 σ35 37.8 / ramp8 16.8 / "
      f"ramp6 23.2 / ramp4 16.6，而硬缝 N16 为 0.0、N32 为 1.1。"
      f"N=32 的旁证：3 m 物体穿缝时台阶均值 5.0→4.2、错位仍是 52 px，说明加宽只软化不修复。")
    A(f"2. **羽化宽度**：20 fps、20°/s 时 N=32；平台速度 < 10°/s 且无 skew 时可回 N=16。"
      f"判据：N ≥ 2–3 ×（每帧位移 + skew 位移）≈ 20–40 px，同时 N ≤ 0.5 × 近距视差分裂"
      f"（3 m 处 ≈ {obj['hard_N16_gain']['split_mean']:.0f} px）。")
    A("3. **增益**：保留 per-camera gain（只影响亮度台阶，不影响几何）；但必须**锁定**增益/曝光，"
      "否则 4 路曝光漂移会以 1–2 Hz 的频率产生亮度台阶闪烁。")
    A(f"4. **采集端（必须做，融合权重无能为力）**：")
    A(f"   - 4 路硬触发同步，目标 skew < 5 ms。当前 37.9 ms → 20°/s 下 {skew_deg:.2f}° ≈ {skew_px:.1f} px 全景错位，"
      f"0.3 m/s 下 {0.3*skew_ms:.1f} mm 视差变化；")
    A(f"   - 卷帘校正或全局快门：1840 行 @ ~25 ms 读出，20°/s 下上下边缘相差约 "
      f"{yaw_rate*0.025*deg_px:.1f} px，单应 warp 无法在帧内同时对齐；")
    A(f"   - 固定曝光 + 短曝光（≤10 ms）减少运动模糊，避免自动曝光在 4 路间漂移；")
    A(f"   - 带宽：4 路 1840@20 fps 目前不足，优先保证**同步 20 fps**，降分辨率比降帧率代价小。")
    A("")
    A("## 6. 局限")
    A("")
    A("- 运动是整像素平移/单应合成，真实运动还有亚像素相位、卷帘、模糊与曝光变化；"
      "因此本目录的绝对指标偏乐观，**趋势**（硬缝 vs 宽带、N 的影响）是可用的。")
    A("- 敏感度只用 audit-1840 单帧；该帧接缝区纹理较平滑，所以 δ 增大时指标变化不大——"
      "这本身也是结论：纯 yaw 不制造新的失配。")
    A("- 物体实验固定 3 m 深、80 px 宽、20 px/帧；其它参数可用脚本改。")
    A("- 合成运动把 360° 全景当周期环处理（yaw 分量环形取模），平移分量不取模但 2 s 内只有 ~76 px，"
      "对结论无影响。")
    A("")
    A("## 7. 文件清单")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `README.md` | 本文件 |")
    A("| `sensitivity_table.csv` / `.json` / `.md` | δ×策略×指标 全量（96 行）与透视表 |")
    A("| `object_crossing.csv` / `.json` | 移动物体穿缝逐帧指标 |")
    A("| `motion_ab_metrics.csv` / `.json` | 合成运动 A/B 逐帧指标 |")
    A("| `figures/fig1_sensitivity.png` | M1/M7 vs δ（yaw / translation） |")
    A("| `figures/fig2_object_crossing.png` | 物体缺失率/可见宽度 vs 位置 |")
    A("| `figures/fig3_motion_ab.png` | A/B 逐帧 M1、M7 趋势 |")
    A("| `motion_ab_synthetic.mp4` | 合成运动 A/B 视频 |")
    A("| `_object_crossing_*.mp4` | 3 个策略的物体穿缝视频 |")
    A("| `scripts/motion_lab.py` | 复现 sens/object/video 三阶段 |")
    A("| `scripts/check_metrics.py` / `metrics_crosscheck.json` | 两级校验：FastEval vs 库函数（同层，精确）；本文渲染路径 vs 库 render_layers（差 <0.2%） |")
    A("| `scripts/make_figs.py` / `make_readme.py` | 生成图 / 本文件 |")
    A("| `runs/hardN32_gain/` | 新增 N=32 run（LUT 符号链接到 shipped run） |")
    A("")
    A("复现：`python3 scripts/motion_lab.py --stage sens object video && python3 scripts/make_figs.py "
      "&& python3 scripts/make_readme.py`")
    A("")
    A(f"关键常数：px_per_deg={deg_px}，seam21_x={o['seam_x_median']}，focal={meta['focal']}，"
      f"skew={skew_ms} ms，mean_fx={mean_fx:.2f}。")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("README + md written")


if __name__ == "__main__":
    main()
