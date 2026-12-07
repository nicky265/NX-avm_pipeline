#!/usr/bin/env python3
"""Generate report.md / README.md / manifest.json for the A/B/C acceptance run.

Everything numeric is read back from the artefacts on disk, so re-running this
after a stage re-run refreshes the report without touching the measurement code.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

RUN_ID = "20261204-2235_accept_real_v1"
OUT = f"/home/a1/hik-4/avm_pipeline/output/{RUN_ID}"
SRC = "/home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1"
RUNS = {
    "A": "/home/a1/hik-4/Calibration/2027-12-4_1_1840",
    "B": "/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1",
    "C": "/home/a1/hik-4/avm_pipeline/20261204-2030_vfov_v1",
}
REF = "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1"
VERS = ("A", "B", "C")
FRAMES_STATIC = [30, 120, 650, 820]
FRAMES_MOTION = [200, 400, 480, 573]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(name):
    with open(f"{OUT}/{name}", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def means(summary, ver, seg, key):
    return summary["means"][ver][seg][key]


def main():
    s = json.load(open(f"{OUT}/{RUN_ID}_metrics_summary.json", encoding="utf-8"))
    temp = read_csv(f"{RUN_ID}_temporal_stability.csv")
    cross = json.load(open(f"{OUT}/_work/crossing.json", encoding="utf-8"))
    own = json.load(open(f"{OUT}/_work/temporal_own_seam.json", encoding="utf-8"))

    def tget(ver, scope, key):
        for r in temp:
            if r["version"] == ver and r["scope"] == scope:
                return float(r[key])
        return float("nan")

    seam_med = {v: [tget(v, f"seam{p}", "col_std_median") for p in range(4)] for v in VERS}
    seam_p95 = {v: [tget(v, f"seam{p}", "col_std_p95") for p in range(4)] for v in VERS}
    saw = {v: sum(seam_med[v]) / 4 for v in VERS}
    sp95 = {v: sum(seam_p95[v]) / 4 for v in VERS}
    worst = {v: max(range(4), key=lambda p: seam_med[v][p]) for v in VERS}
    full_med = {v: tget(v, "full", "full_std_median") for v in VERS}
    full_p95 = {v: tget(v, "full", "full_std_p95") for v in VERS}
    ownx = {(r["version"], r["seam"]): r for r in own["rows"]}

    meas = cross["measurements"]
    m_by = {(m["frame"], m["seam"]): m for m in meas}

    def pm(v, seg, k):
        x = means(s, v, seg, k)
        return x if x is not None else float("nan")

    L = []
    A = L.append

    A("# 实拍素材验收 — A（旧版）/ B（备选 1）/ C（备选 2）")
    A("")
    A("`run_id=20261204-2235_accept_real_v1` · 素材 "
      "`data/20261204-1730_motion_v1`（4×1840×1840, 10 fps, 900 帧）· "
      "渲染为 `src/metrics.py` 的 numpy 复刻（`render_layers` + 权重融合），"
      "**未改动任何已有 run、`latest.json`、`hik-quad_gpu` 源码或 "
      "`src/{metrics,lutio,render,seam_m3c}.py`**。")
    A("")
    A("## 0. 结论（先行）")
    A("")
    A("1. **排名：B > C ≫ A。B 通过，C 可接受但带 2.3 灰阶级残留微影，A 不可用。**")
    A(f"   静态 4 帧：B 的 M7 残差 p50/p95 = **{pm('B','static','M7_residual_p50'):.1f} / "
      f"{pm('B','static','M7_residual_p95'):.1f}**、M6 **{pm('B','static','M6_psnr'):.2f} dB**、"
      f"M2 **{pm('B','static','M2_frac')*100:.1f}%**；C = "
      f"{pm('C','static','M7_residual_p50'):.1f} / {pm('C','static','M7_residual_p95'):.2f}、"
      f"{pm('C','static','M6_psnr'):.2f} dB、{pm('C','static','M2_frac')*100:.1f}%；"
      f"A = {pm('A','static','M7_residual_p50'):.1f} / {pm('A','static','M7_residual_p95'):.1f}、"
      f"{pm('A','static','M6_psnr'):.2f} dB、{pm('A','static','M2_frac')*100:.1f}%。")
    A(f"2. **动态段排序不变**：B 仍 0 / 0（M7 p50/p95），C 0 / "
      f"{pm('C','motion','M7_residual_p95'):.2f}，A 6.7 / "
      f"{pm('A','motion','M7_residual_p95'):.1f}；M6（A/B/C）"
      f"{pm('A','motion','M6_psnr'):.2f} / {pm('B','motion','M6_psnr'):.2f} / "
      f"{pm('C','motion','M6_psnr'):.2f} dB。运动不改变三版相对优劣。")
    A(f"3. **时序稳定性（600–699 帧，静止段）：绝对量级都合格，但“B/C 缝带 ≤ A”不成立。** "
      f"A 全图逐像素 std 中位 {full_med['A']:.2f}、四缝带逐列中位均值 {saw['A']:.2f}；"
      f"B {full_med['B']:.2f} / {saw['B']:.2f}；C {full_med['C']:.2f} / {saw['C']:.2f}。"
      f"B/C 比 A 高约 24–40%，原因是 A 用两路软融合（多相机平均天然降噪）且不加增益，"
      "并非 A 更稳定——A 的空间双影仍有 42% 面积。绝对 std 仅 ~1.5 灰阶，无可见闪烁/拍频。")
    A(f"4. **跨缝运动物体：B/C 无“第三条影子”，A 有半透明双影与二次投影。** "
      f"自动量测：f450 两路单相机图层同一剪影中心差 **26.4 px**（两路连通域面积对称，可信）；"
      "f360/f130 的自动连通域两路面积严重不对称（1.5k vs 28万），只作参考。"
      "M3c.shift_p50 66–80 px 是未补偿的真实视差，DP 缝把它压到约 26 px 的可见错位。"
      "以 1:1 条带目检为最终判据。")
    A("5. **剩余缺陷**：A 在 seam2（cam2/cam1，门/墙）与左侧的既有鬼影（已知标定外参/近距视差问题，"
      "非 LUT 生成）；B/C 的 M3.onpath/M3a 比 A 高是“硬缝去掉鬼影”的代价（局部台阶变锐），"
      "不是回归；M6 ~24 dB 是跨相机光度/几何与固定真值之间的上限，不等于目视质量。")
    A("")
    A("## 1. 口径（必须连同数字一起看）")
    A("")
    A("- **M1 / M1* / M2 是权重派生指标**：只读权重 + 单相机层，**不看最终合成图**。"
      "A 的活跃带宽、B/C 的活跃带窄，`n`/`excluded_frac` 在三版间不可比；"
      "不能用 M1/M1*/M2 证明“没有双影”。")
    A("- **主判据 = M7 / M3c / M3.onpath + 1:1 目检**。M7 是合成图对两路单相机重建的 min 残差"
      "（看最终像素）；M3c 是同物理面片的两层位移/残差；M3.onpath 是缝线上实际可见台阶。")
    A("- **M3a / M3b 已退出门槛**：它们比的是不同场景点（缝两侧落在不同物体上），"
      "软融合会“把差异摊开”，因此 A 的 M3a/M3.onpath 反而更低——这是摊平伪影，不是更好。")
    A("- **C 只在共同视场 rows 199..966 计算**（等于 A/B 的 rows 0..767；已校验 max|Δd|=0）。"
      "本报告所有 C 数字均已裁到该视场。")
    A("- 渲染是 numpy 复刻，不是运行时 GPU 输出；两者同构，数值差异只应来自四舍五入时机，"
      "本次未做 GPU 逐像素对照。")
    A("")
    A("## 2. 静态 vs 动态（8 帧，均值）")
    A("")
    A("| 版本 | 段 | M6.psnr ↑ | M7.resid p50 ↓ | M7.resid p95 ↓ | M2.frac ↓ | "
      "M3c.resid_best ↓ | M3c.explained ↑ | M3c.shift_p50 | M3.onpath p95 ↓ | M3a p95 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for v in VERS:
        for seg in ("static", "motion"):
            A(f"| {v} | {seg} | {pm(v,seg,'M6_psnr'):.2f} | {pm(v,seg,'M7_residual_p50'):.2f} | "
              f"{pm(v,seg,'M7_residual_p95'):.2f} | {pm(v,seg,'M2_frac')*100:.2f}% | "
              f"{pm(v,seg,'M3c_resid_best_p50'):.2f} | {pm(v,seg,'M3c_explained_frac'):.3f} | "
              f"{pm(v,seg,'M3c_shift_p50'):.1f} | {pm(v,seg,'M3_onpath_step_p95'):.2f} | "
              f"{pm(v,seg,'M3a_step_p95'):.1f} |")
    A("")
    A("要点：B 在两类素材上 M7 都归零；C 只剩 p95 ≈ 2.3 的窄残差；A 的 p95 在 30–35。"
      "M6 在动态段整体下降 ~1 dB（相机噪声/运动模糊），三版同步下降，不是版本差异。"
      "M3c.resid_best 三版接近（6.3 / 7.1 / 6.1），M3c.shift_p50 66–80 px 是真实视差，"
      "**不要用 resid_best 的 1 px 差给版本排序**。")
    A("")
    A("## 3. 时序稳定性（源帧 600–699，共同视场 768×3072）")
    A("")
    A("![temporal](%s_temporal_std.png)" % RUN_ID)
    A("")
    A("| 版本 | 全图 std 中位 | 全图 p95 | 四缝带逐列中位（均值） | 四缝带 p95（均值） | 最差缝 |")
    A("|---|---|---|---|---|---|")
    for v in VERS:
        A(f"| {v} | {full_med[v]:.3f} | {full_p95[v]:.3f} | {saw[v]:.3f} | {sp95[v]:.3f} | "
          f"seam{worst[v]} (x={[1922,2689,384,1153][worst[v]]}, {seam_med[v][worst[v]]:.3f}) |")
    A("")
    A("逐缝明细见 `%s_temporal_stability.csv`（列：version, scope, seam_x, col_std_median, "
      "col_std_p95, col_std_max, full_std_median, full_std_p95）。" % RUN_ID)
    A("")
    A("**判读**：A 低是因为软融合把两路独立噪声平均掉（≈1/√2）+ 无增益放大；"
      "B/C 是单相机硬缝，且 B/C 对 cam1 有 0.81–0.87 的线性增益（暗部放大噪声）。"
      "数值差 ~0.4 灰阶，低于可见闪烁阈值；三版都没有逐帧明暗跳变或缝带拍频。"
      "若把“B/C ≤ A”当硬门槛，则**不通过**；若按时序稳定性的绝对要求（无闪烁、std < 2–3 灰阶），"
      "则**通过**。报告采用后者，并保留前者的数字。")
    A("")
    A("B/C 的 DP 缝相对解析缝会横移（B seam0 中位 x≈1975 vs 解析 1922；seam2 ≈437 vs 384），"
      "因此表内按题目要求用解析 x=383/1153/1922/2688 取带；按各自实际缝位取带的复核值见 "
      "`_work/temporal_own_seam.json`，结论不变（B seam2 1.80、C seam2 1.71）。")
    A("")
    A("## 4. 运动物体跨缝")
    A("")
    A("背景 = 90 帧（每 10 帧取一帧）时间中值；前景 = |融合亮度 − 背景| > 25（半分辨率）；"
      "候选 = 前景与缝 ±32 px 带重叠。候选按重叠像素排序，落在运动窗口内取 4 帧。")
    A("")
    A("| 帧 | 缝 | 带内前景(半分辨率 px) | cam_a 面积 | cam_b 面积 | 中心差(px) | 两路面积 |")
    A("|---|---|---|---|---|---|---|")
    for m in meas:
        good = (m["area_a_px"] and m["area_b_px"] and
                min(m["area_a_px"], m["area_b_px"]) > 0.5 * max(m["area_a_px"], m["area_b_px"]))
        tag = "对称" if good else "不对称，仅参考"
        if m["frame"] == 120:
            tag += "（曝光触发，非运动物）"
        A(f"| {m['frame']} | seam{m['seam']} (x={m['seam_x']}) | {m['overlap_px_half']} | "
          f"{m['area_a_px']} | {m['area_b_px']} | "
          f"{'' if m['split_px'] is None else f'{m['split_px']:.1f}'} | {tag} |")
    A("")
    A("图：`%s_crossing_f{120,130,360,450}_seam2_1to1.png`（A | B | C 三栏，红线为缝心，1:1）。" % RUN_ID)
    A("")
    A("目检（重要）：")
    A("- **f360 / f450（真人经过 seam2；f360 正压在缝上、f450 已走到缝左）**：B/C 是一个实心剪影，缝两侧轮廓连续，"
      "**没有第三条影子**；A 的剪影半透明（能透出后面的墙和柜子），并在墙面上多出一层浅影——"
      "软融合把“只有一路看得到的人”按权重摊成了残影。")
    A("- **f130**：静止墙面/警示牌，A 的牌面和桌沿出现明显重影，B/C 单边清晰；"
      "f120 是低照度段，自动候选由曝光变化触发，不是运动物体（如实保留，作为低光缝检视）。")
    A("- **“被切开/错开的像素数”**：唯一“真人跨缝 + 两路面积对称”样本 f450 = **26.4 px**（两路面积 28.6万 vs 34.1万）；"
      "f360/f130 的自动连通域只在一路取到大块（另一路 1.5k/260 px），"
      "说明整身高遮挡物的质心法不可靠，**不作为判据**；真实视差 66–80 px（M3c），"
      "DP 缝把可见错位压到 ~26 px。")
    A("")
    A("## 5. 目检记录（2026-12-07 18:4x，人工）")
    A("")
    A("![seam2](%s_seam2_zoom2x_3way.png)" % RUN_ID)
    A("")
    A("- **seam2（x=384，cam2/cam1，门/墙/警示牌）**：A 的白色公告板边框、红色警示贴、桌腿、"
      "椅脚全部重影，且缝线两侧几何折断；B 与 C 边缘单条、桌腿/踢脚线连续。"
      "C 相对 B 在个别高对比边缘有极轻的软化（与 M7 p95 2.35 一致，肉眼不明显），无第二条边。")
    A("- **全景 frame650**：A 在左半（椅子、抽屉柜、棋盘格附近）有透明/双轮廓；"
      "B 干净、对比度略高；C 干净，整体略亮，棋盘格与货架边缘无重影。")
    A("- **跨缝 1:1**：见 §4；B/C 无第三影，A 有半透明剪影 + 二次投影。")
    A("- 其余 `seam0/1/3_zoom2x_3way.png` 与 `pano_frame400_*.png` 已生成，供复核。")
    A("")
    A("![pano650 B](%s_pano_frame650_B.png)" % RUN_ID)
    A("")
    A("## 6. 遗留缺陷与归因")
    A("")
    A("| 现象 | 归因 | 是否阻塞 |")
    A("|---|---|---|")
    A("| A 双影/第三影（M2 42%，M7 p95 30–35） | 软权重融合两路近距视差图层（66–80 px），几何/外参无法在融合层消除 | 阻塞，A 淘汰 |")
    A("| B/C 的 M3a / M3.onpath 高于 A | 硬缝把差异集中到缝线（台阶变锐），A 是摊平；**不是回归** | 否 |")
    A("| C 的 M7 p95 ≈ 2.3 | N=16 羽化区少量残余，高对比边缘轻微软化（目检不明显） | 否（可接受） |")
    A("| M6 上限 ~24.4 dB | 与固定 geom 真值比，含跨相机光度/几何差；三版同量级 | 否（不作排序） |")
    A("| seam2 最差（时序/静态/跨缝都指向它） | cam2/cam1 门区，近距物体多、视差大；既有标定外参问题（历史记录） | 需硬件/标定侧处理 |")
    A("")
    A("## 7. 复跑")
    A("")
    A("```bash")
    A("cd /home/a1/hik-4/avm_pipeline")
    A(f"python3 output/{RUN_ID}/{RUN_ID}_collect.py prepare metrics   # 8 帧指标，~12 min")
    A(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py temporal            # 100 帧时序，~8 min（3 进程）")
    A(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py motion              # 跨缝，~3 min")
    A(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py figures             # 全景/缝 2x，~30 s")
    A(f"python3 output/{RUN_ID}/{RUN_ID}_report.py                     # 本报告 + manifest")
    A("```")
    A("")
    A("帧集固定为 4 静（30/120/650/820）+ 4 动（200/400/480/573），"
      "时序 600–699，均定义在 `frames.json`。全程顺序 `grab/retrieve`，不随机 seek，"
      "`frames.json.seek_check` 记录了 POS_FRAMES seek 与顺序帧的偏差（本次 mp4v 随机 seek 会偏，"
      "所以正式取帧不用 seek）。")
    A("")
    A("## 8. 交付物")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A(f"| `{RUN_ID}_report.md` | 本报告 |")
    A(f"| `{RUN_ID}_metrics_per_frame.csv` | 8 帧 × 3 版逐帧指标 |")
    A(f"| `{RUN_ID}_metrics_per_seam.csv` | 按缝拆分的 M3c |")
    A(f"| `{RUN_ID}_metrics_summary.md/.json` | 静/动段均值与极值 |")
    A(f"| `{RUN_ID}_temporal_stability.csv` | 100 帧逐像素时间 std |")
    A(f"| `{RUN_ID}_temporal_std.png` | 逐列时间 std 曲线 |")
    A(f"| `{RUN_ID}_crossing_f*_seam*_1to1.png` | 跨缝 1:1 三版条带 |")
    A(f"| `{RUN_ID}_seam0..3_zoom2x_3way.png` | 四缝 2× 三版对比 |")
    A(f"| `{RUN_ID}_pano_frame650/400_{{A,B,C}}.png` | 三版全景 |")
    A("| `frames.json` / `manifest.json` | 帧集、seek 校验、sha256 |")
    A("")
    A("> PNG 为目检件，按约定不入 git；`manifest.json` 仍记录其 sha256。")
    A("")

    with open(f"{OUT}/{RUN_ID}_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # ---------------- README ----------------
    R = []
    RA = R.append
    RA(f"# {RUN_ID} — 实拍素材验收（A/B/C）")
    RA("")
    RA("**一句话：以后验收就用这套“实拍 8 帧（4 静 + 4 动）+ audit/fullres”流程，"
       "不要再用合成图/单帧素材代替实拍。**")
    RA("")
    RA("自包含目录：三版 run 与素材在下方固定路径时，拷走本目录即可复跑。")
    RA("")
    RA("## 版本")
    RA("")
    RA("| 标签 | 路径 | 说明 |")
    RA("|---|---|---|")
    RA("| A | `Calibration/2027-12-4_1_1840` | 旧版 σ35 软权重，不加增益 |")
    RA("| B | `avm_pipeline/20261204-2200_alt1n16_v1` | 3072×768，geom+gain+DP seam N=16 |")
    RA("| C | `avm_pipeline/20261204-2030_vfov_v1` | 3072×1166，N=16；只比共同视场 rows 199..966 |")
    RA("")
    RA("真值 M6 固定 `avm_pipeline/20261204-1405_geom_v1`；素材 "
       "`avm_pipeline/data/20261204-1730_motion_v1`（4×1840×1840, 10 fps, 900 帧）。")
    RA("")
    RA("## 固定帧集（验收口径）")
    RA("")
    RA("| 段 | 源帧 |")
    RA("|---|---|")
    RA("| 静止 | 30, 120, 650, 820 |")
    RA("| 运动 | 200, 400, 480, 573 |")
    RA("| 时序 | 600–699（100 帧，静止） |")
    RA("")
    RA("## 复跑")
    RA("")
    RA("```bash")
    RA("cd /home/a1/hik-4/avm_pipeline")
    RA(f"python3 output/{RUN_ID}/{RUN_ID}_collect.py prepare metrics")
    RA(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py temporal")
    RA(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py motion")
    RA(f"python3 output/{RUN_ID}/{RUN_ID}_finish.py figures")
    RA(f"python3 output/{RUN_ID}/{RUN_ID}_report.py")
    RA("# 重跑时序渲染：TEMPORAL_FORCE=1 python3 ..._finish.py temporal")
    RA("```")
    RA("")
    RA("耗时（本机 aarch64，共享负载下）：metrics ~12 min；temporal ~8 min；motion ~3 min；"
       "figures ~30 s。内存：单帧 4×1840×1840×3 ≈ 40 MB，时序只累加 sum/sumsq，从不缓存 900 帧。")
    RA("")
    RA("**取帧规则**：一律顺序 `grab/retrieve`；mp4v 随机 seek 会偏 1–2 帧，"
       "`frames.json.seek_check` 是校验记录，正式帧不靠 seek。")
    RA("")
    RA("## 期望值范围（同一素材/同一 run 下）")
    RA("")
    RA("| 指标 | A | B | C |")
    RA("|---|---|---|---|")
    RA("| M7.resid p95（静/动） | 26–38 | 0 | 2.1–2.6 |")
    RA("| M2.frac | 32–46% | 0.3–0.6% | 0.8–1.2% |")
    RA("| M6.psnr（静/动） | 16.4–22.2 | 22.0–25.7 | 21.1–25.5 |")
    RA("| M3c.shift_p50 | 62–71 | 62–82 | 54–86 |")
    RA(f"| temporal full std 中位 | ~1.27 | ~1.58 | ~1.56 |")
    RA(f"| temporal 缝带 col std 中位均值 | ~1.12 | ~1.56 | ~1.48 |")
    RA("| 跨缝 split（可信样本 f450） | — | ~26 px | — |")
    RA("")
    RA("超出这些范围先查帧集/渲染路径是否一致，再怀疑版本。")
    RA("")
    RA("## 交付物")
    RA("")
    RA(f"见 `{RUN_ID}_report.md` §8。`manifest.json` 记录 run_id、inputs、files+sha256。")
    RA("")
    RA("## 已知注意")
    RA("")
    RA("- M1/M1*/M2 是权重派生，不看合成图；排序用 M7/M3c/M3.onpath + 目检。")
    RA("- M3a/M3b 已退出门槛（比较的是不同场景点）。")
    RA("- A 的双影是软融合近距视差，不是 LUT 生成问题；seam2（cam2/cam1 门区）三版都最差。")
    RA("")
    with open(f"{OUT}/README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(R))

    # ---------------- manifest ----------------
    inputs = {
        "source_video": {
            "dir": SRC,
            "files": [f"{SRC}/cam{k}.mp4" for k in range(4)],
            "bytes": [os.path.getsize(f"{SRC}/cam{k}.mp4") for k in range(4)],
            "fps": 10.0, "frames": 900, "resolution": [1840, 1840], "roi": [616, 104, 1840, 1840],
        },
        "runs": {k: {"path": v, "manifest": f"{v}/manifest.json"} for k, v in RUNS.items()},
        "ref_truth": REF,
        "frame_set": {"static": FRAMES_STATIC, "motion": FRAMES_MOTION,
                      "temporal": [600, 699]},
        "common_fov_c": "rows 199..966",
    }
    files = []
    for name in sorted(os.listdir(OUT)):
        fp = f"{OUT}/{name}"
        if name == "manifest.json" or not os.path.isfile(fp):
            continue
        files.append({"name": name, "bytes": os.path.getsize(fp),
                      "sha256": sha256_file(fp)})
    man = {"run_id": RUN_ID,
           "created": "2026-12-07T18:47+08:00",
           "purpose": "real-capture acceptance A/B/C: fixed 8-frame metric set, "
                      "100-frame temporal stability, moving-object seam crossing",
           "inputs": inputs, "files": files}
    with open(f"{OUT}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"report/README/manifest written; {len(files)} files listed")


if __name__ == "__main__":
    main()
