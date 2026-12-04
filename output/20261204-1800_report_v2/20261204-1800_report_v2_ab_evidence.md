# A/B 证据清单（看什么 → 文件路径）

- run_id：`20261204-1800_report_v2`
- 日期：2026-12-04
- 路径规则：**所有路径从 `/home/a1/hik-4` 起算**；`avm` = `/home/a1/hik-4/avm_pipeline`（下表中写作 `avm/...`，展开即 `/home/a1/hik-4/avm_pipeline/...`）。
- 约定：A = 旧版（`Calibration/2027-12-4_1_1840`，σ=35° 高斯 + 下半幅拉伸 LUT），B = 交付版（`avm/20261204-1755_final_v1`：几何 v1 + 逐相机增益 + DP 硬缝 + 羽化 N=32）。凡标注 A/B 的图，**左边/上边是 A**；视频是**上半幅 A、下半幅 B**（3072×1536 = 两幅 3072×768 上下叠），或并排（3072×384 带）。
- 所有 A/B 都是**同一帧**渲染，不存在"不同时刻"的干扰。

---

## 1. 全景级：旧版 vs 交付版（先看这个）

| 看什么 | 文件 | 怎么比 / 该看见什么 |
|---|---|---|
| 四阶段全景对照（旧 σ35 → 几何 v1 → 硬缝 N16 → 硬缝+增益 N16） | `avm/output/20261204-1610_eval_v1/20261204-1610_eval_v1_panorama_montage_audit1840.png`（3072×512，2×3 网格，每格 1024×256，1:3 缩） | 上排 base_v1 / geom_v1 / seam_v1，下排 seamgain_v1 / ramp4gain_v1 / ramp6gain_v1。桌沿、门框、棋盘格、配电箱边缘：base 处双线 → seam 起单线；ramp4/ramp6 仍双线 |
| 交付版全幅静帧（本报告的图 1） | `avm/output/20261204-1800_report_v2/20261204-1800_report_v2_fig1_four_stages.png`（2048×606） | 从上面那张 montage 裁 4 格（base/geom/seam/seamgain）并加中文标签，竖排 3 行便于在报告里对照 |
| 旧版全景（缺陷版，单张 1:1，fullres 帧） | `avm/output/20261204-1400_base_v1/20261204-1400_base_v1_pano_sigma35.png`（3072×768） | 底行（地面）比新版更"高/更近"，因为底行 elev 是 48.49° 而不是 38.11° |
| 旧版全景（同一场景，audit-1840 帧集，报告 §5 的基线就来自这组帧） | `avm/output/20261204-1400_base_v1/20261204-1400_base_v1_pano_sigma35_audit1840.png`（3072×768）；同目录还有 `..._pano_ramp8_audit1840.png` 与 `..._diff_sigma35_vs_ramp8.png` | 与新版比几何/双影；`diff_sigma35_vs_ramp8.png` 是两版权重的差值图，能看出 σ35 的混合区有多宽 |
| 新版全景（单张 1:1） | `avm/output/20261204-1405_geom_v1/20261204-1405_geom_v1_pano_new.png`（3072×768） | 上下半幅同一投影；底行 elev 38.11°、J=0.847 |
| 新旧全景上下叠（同帧） | `avm/output/20261204-1405_geom_v1/20261204-1405_geom_v1_ab_old.png`（3072×768，上半旧 `_ramp8` 下半新） | 只看**几何**时用这张（两者都是 ramp8，排除了权重差异）；分界处地面/货架的行位置不再有折点 |
| 下半幅专项（row 391 以下） | `avm/output/20261204-1405_geom_v1/20261204-1405_geom_v1_ab_bottom.png` | 上=旧下=新，同一列；旧版货架被竖向拉长 1.5–1.85×，新版恢复正常比例 |

---

## 2. 几何缺陷专项：行 391 跃变与下半幅拉伸

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| 逐行密度曲线（J 与 \|dy/drow\| 随行号） | `avm/output/20261204-1405_geom_v1/geom_v1_density.png` | 旧版在 row 391 处 J 从 1.70 突变到 1.57–2.15 的台阶；新版全程平滑下降 1.70→0.85 |
| 逐行数值表（每 32 行） | `avm/output/20261204-1405_geom_v1/density_by_row.csv` | 直接查 row 384/416/512/640/767 的 elev 与 J（报告 §2.1 的表就是这张表） |
| mapx 差图 | `avm/output/20261204-1405_geom_v1/diff_mapx.png` | 蓝色 = 新版减去旧版；row 392 以下出现整片非零，row 0–391 全零 |
| mapy 差图 | `avm/output/20261204-1405_geom_v1/diff_mapy.png` | 同上；底行差最大（旧 v=402 vs 新 v=532，共 130 行源像素 ≈ 10.38° 视场） |
| 门缝处放大 | `avm/output/20261204-1405_geom_v1/zoom_door.png` | 旧版门框上下段接不上（下半幅被拉伸）；新版门框是一条直线 |
| 椅子边缘鬼影 | `avm/output/20261204-1405_geom_v1/zoom_chair_ghost.png` | 旧版椅子靠背有 3 px 级重影边；几何修复后重影边位置随之外移（权重问题仍未解决） |
| 棋盘格 | `avm/output/20261204-1405_geom_v1/zoom_checker.png` | 旧版格线发虚；新版格线锐利，但格线跨缝处仍有 1–2 px 错位（视差，§6.3） |

---

## 3. 缝区：硬缝 vs 软 ramp（最直观的一组）

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| 门缝 2 栏对照（ramp8 软 vs 硬缝+增益） | `avm/output/20261204-1610_eval_v1/20261204-1610_eval_v1_seam_zoom_audit1840_geom_vs_seamgain.png`（1600×1200，左右各 800×1200） | 左 "geom_v1 (ramp8 soft)"：门框是**两条软线**；右 "seamgain_v1 (gain+DP hard)"：门框是**一条线**。这是"双影→单线"最干净的一张 |
| 4 条缝在生成时实际走过的位置（画在全景上） | `avm/output/20261204-1505_seam_v1/20261204-1505_seam_v1_panorama_seamlines.png` | 4 条绿/黄线即 DP 路径；看它们是否绕开了门、椅子、棋盘格（报告 §3.2 的 jseam） |
| 4 条缝的条带（1350×768，三栏） | `avm/output/20261204-1505_seam_v1/20261204-1505_seam_v1_strip_{0..3}_{pair}.png`（pair ∈ `0-3`、`3-2`、`2-1`、`1-0`） | 左栏 = ramp8 软融合结果；中栏 = 该缝两侧两台相机各自的成像（各半幅，标题写 `cam2-cam1` 这种）；右栏 = 两路亮度差热图，叠加 **green = DP 缝路径、orange = 等权线 x_eq、white = ±N/2 羽化边界**。看中栏两路门框/墙角错开多少，再看 green 是否落在错位最小的列上 |
| 4 条缝的 4× 放大 | `avm/output/20261204-1505_seam_v1/20261204-1505_seam_v1_zoom4x_{0..3}_{pair}.png` | 4 倍最近邻放大，能数出错位像素；seam21 是唯一有 −14.9% 台阶的一条（cam2 偏亮） |
| 接缝笔记（人写的判定） | `avm/output/20261204-1505_seam_v1/SEAM_NOTES.md` | 每条缝的 jseam、肉眼结论、遗留双曝光位置 |

---

## 4. 羽化宽度：N=16 vs N=32（交付版的唯一改动）

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| seam21 缝 2× 放大，上 N16 下 N32 | `avm/output/20261204-1725_seamgain32_v1/20261204-1725_seamgain32_v1_seam21_N16_vs_N32_2x.png`（1000×2000） | N32 的过渡带更宽、更平；N16 在梯子/门框处更快"切过去"，但台阶更陡 |
| seam10 缝 2× 放大 | `avm/output/20261204-1725_seamgain32_v1/20261204-1725_seamgain32_v1_seam10_N16_vs_N32_2x.png` | 同上；这条缝是 cam1/cam0 的亮场缝，N32 的亮度斜坡可见 |

---

## 5. 静态 A/B：同帧全图 + 视频（120 帧 fullres 回放）

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| 静帧 A/B（3072×768 上下两幅，最清晰的一张） | `avm/output/20261204-1530_video_v1/20261204-1530_video_v1_f0060_AB_3072x768_still.png`（3072×1536） | 上半 A 下半 B，全幅 1:1；门框、桌沿、椅子、棋盘格逐处看双线 vs 单线 |
| A/B 视频（20 fps，120 帧，3072×384 带） | `avm/output/20261204-1530_video_v1/20261204-1530_video_v1_AB_3072x384_20fps_h264_crf18.mp4` | 上半 A 下半 B；看**静止场景下有没有闪烁**（理论上逐位稳定，实际编码压缩会有一点） |
| 逐帧耗时 CSV | `avm/output/20261204-1530_video_v1/20261204-1530_video_v1_timing_frames.csv` | A p50 109.99 ms → B p50 72.28 ms（1.52×）；dev p95 14.90 → 0.00 |
| 逐帧双影 p95 CSV | `avm/output/20261204-1530_video_v1/20261204-1530_video_v1_ghosting_p95_frames.csv` | 121 帧的 p95"双影残差"时序，B 恒低于 A |

---

## 6. 实拍运动 A/B（交付版最终证据，497 帧）

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| **A/B 全图视频**（最推荐，497 帧 10 fps，48 MB） | `avm/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_AB_3072x1536_10fps.mp4` | 上半 A 下半 B，每帧同源；看 ①天花板灯管 ②左侧门框/配电箱 ③中部棋盘格与线缆 ④人从缝前走过（这条**不会**消失，见报告 §6.3） |
| 半高版视频（带宽小，13 MB） | `avm/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_AB_3072x384_10fps_halfheight.mp4` | 只保留 x 1400..2991 的带，适合快速扫 |
| 静帧 0077（起身/入画瞬间） | `avm/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_f0077_AB_3072x1536.png` | 本报告图 2 就是它的左半 1:1；A 的椅子靠背/桌沿有 3–5 px 软双线，B 单线 |
| 静帧 0117 / 0177 / 0237 / 0297 / 0357 | `avm/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_f0{117,177,237,297,357}_AB_3072x1536.png` | 逐帧看运动模糊（A/B 都有 20 ms 曝光的物理模糊，不是错位）与双影的差别 |
| 静帧 0417 + 3 处 2× 裁剪 | `avm/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_f0417_AB_3072x1536.png`、`..._f0417_crops_2x.png` | crops 是 3 行×2 列（左 A 右 B）：door+wall（门框/配电箱）、checker panel（棋盘格/线缆）、right desk+whiteboard（右侧工位） |
| 本报告图 2（自制拼图） | `avm/output/20261204-1800_report_v2/20261204-1800_report_v2_fig2_motion_ab_f0077.png`（1536×1604） | f0077 左半 1:1，A 上 B 下，直接对比椅子/桌沿/门框 |
| 采集原始四路视频 | `avm/data/20261204-1730_motion_v1/cam{0..3}.mp4`（900 帧/10 fps/20 ms/18 dB） | 想自己重渲任意版本时用这四路 |

---

## 7. 合成运动专项（敏感度与物体穿缝）

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| 敏感度曲线（4 条：σ35 / ramp8 / N16 / N32） | `avm/output/20261204-1640_motion_v1/figures/fig1_sensitivity.png` | x = yaw 位移 δ(px) 0→32，y = M1\*；σ35 最高且几乎平（9.1→10.2），N16/N32 最低但随 δ 上升 |
| 物体穿缝示意 | `avm/output/20261204-1640_motion_v1/figures/fig2_object_crossing.png` | 三条曲线 = 三种策略的 gap_frac；52.46 px 的 split 是三者共同的下限 |
| 合成 A/B 对比图 | `avm/output/20261204-1640_motion_v1/figures/fig3_motion_ab.png` | 旧 σ35 vs 硬缝 N16 的 M1/M1\*/M2 柱状对比 |
| 合成 A/B 视频 | `avm/output/20261204-1640_motion_v1/motion_ab_synthetic.mp4` | 40 帧合成场景（yaw 20°/s + 0.3 m/s），上下叠 |
| 物体穿缝视频（3 版） | `avm/output/20261204-1640_motion_v1/_object_crossing_{ramp8,hard_N16_gain,hard_N32_gain}.mp4` | 同一物体从缝前横穿；看 ramp8 的"断开"vs 硬缝的"错开 52 px" |
| 敏感度原始表 | `avm/output/20261204-1640_motion_v1/sensitivity_table.{md,csv,json}` | 报告 §6.4 的表 |
| 穿缝原始数据 | `avm/output/20261204-1640_motion_v1/object_crossing.{json,csv}` | split_px / gap_frac / cover_frac 逐组 |
| 合成 A/B 指标 | `avm/output/20261204-1640_motion_v1/motion_ab_metrics.{json,csv}`、`metrics_crosscheck.json` | 40 帧的 M1/M1\*/M2/M7 逐帧 |

---

## 8. 未采纳方案的 A/B

| 看什么 | 文件 | 怎么比 |
|---|---|---|
| 分块中位数场：seam21 4× | `avm/output/20261204-1650_photometric_v3/ab_seam21_4x.png`（2572×996） | 左 = baseline（仅标量增益），右 = v3 分块场；右的场不稳定，亮度出现块状起伏 |
| 分块中位数场：seam10 4× | `avm/output/20261204-1650_photometric_v3/ab_seam10_4x.png` | 同上；两路都被"拉"向同一个场，反而丢了各自的真实亮度 |
| 分块场诊断散点 | `avm/output/20261204-1650_photometric_v3/diagnose_scatter.png`、`diagnose_pixels.csv` | log(Y1/Y0) 的分布与径向趋势（没有干净单调的暗角曲线） |
| 径向暗角 PVIG 的产物 | `avm/20261204-1545_gain_v2/camera_{0..3}/vignette.bin`（256×256×3，196,648 B 含 40 B 头） | 没有 A/B 图；结论是"只在 A/B 里留档、不推荐"，量化见报告 §7.1（audit M1\* 4.14→5.78 变差） |
| 4×4 增益场 PFLD 的产物 | `avm/20261204-1615_field_v1/camera_{0..3}/*`（另加 `photometric.json`） | 同样没有 A/B 图；残差 0.684→0.668（几乎没降），audit M1\* 6.496 vs 6.074 |

---

## 9. 自己重放（只读，不改任何 run）

```bash
cd /home/a1/hik-4
# ① 交付版渲一帧（只给 --calib，run 目录自包含 yml/lut/weight/gain.json；实测 47.8 ms/帧）
hik-quad_gpu/build-09-a/hik_quad_stitch \
    --calib avm_pipeline/20261204-1755_final_v1 \
    --input hik-quad_gpu/data/audit-1840 --out /tmp/final_audit1840.png
# ② 旧版同帧（只改 --calib 一个参数，这就是"换版只改一个字段"的实证）
hik-quad_gpu/build-09-a/hik_quad_stitch \
    --calib Calibration/2027-12-4_1_1840 \
    --input hik-quad_gpu/data/audit-1840 --out /tmp/base_audit1840.png
# ③ 从 A/B 视频抽任意一帧
ffmpeg -i avm_pipeline/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_AB_3072x1536_10fps.mp4 \
    -vf "select=eq(n\,77)" -vframes 1 /tmp/f0077_AB.png
# ④ 重建一版完整 run（参数骨架；精确 argv 未落盘，见报告 §8.5 说明）
python3 avm_pipeline/tools/avm_build.py geom --calib Calibration/2027-12-4_1_1840 --out avm_pipeline/<run_id>
```

> 说明 1：`hik_quad_stitch --help` 写着会加载 `gain.json`，但 `hik-quad_gpu/apps/hik_quad_stitch.cpp` 实际只读 `lut.bin`/`weight.bin`，**不施加增益**（增益代码全在 `src/live/gain.cpp`，只服务 live 路径）。要得到与 A/B 视频里 B 完全一致的画面，需先把增益预乘到输入帧 —— `avm/output/20261204-1530_video_v1/20261204-1530_video_v1_tools_gain_apply.cpp` 就是干这个的。
> 说明 2：想只换 LUT/权重、继续用旧 yml 时用 `--lut-dir <dir>`，但**必须同时给 `--calib`**（否则它会去默认的 `data/calib` 找 `intrinsics.yml` 并报 `cannot read intrinsics`）；`--lut-dir` 只覆盖 `lut.bin`/`weight.bin`。

## 10. 一句话挑图指南

- **只想看"改好了没有"** → §6 的 `AB_3072x1536_10fps.mp4`（实拍 497 帧）。
- **只想看"双影消没消"** → §3 的 `seam_zoom_audit1840_geom_vs_seamgain.png`（一张图两条线 vs 一条线）。
- **只想看"几何修没修"** → §1 的 `ab_bottom.png` + §2 的 `geom_v1_density.png`。
- **想质疑"是不是只是指标游戏"** → §6 视频里"人从缝前走过"那几秒（§6.3：52 px 错开依然存在，羽化只软化台阶）。
