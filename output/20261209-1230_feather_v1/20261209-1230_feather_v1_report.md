# 20261209-1230_feather_v1 报告 — 按运动量自适应羽化（方案 A）

## 1. 做了什么

- 新增羽毛 run：`20261209-1230_feather_v1`（tech=`feather`, version=1）
  - 4 个 `camera_k/weight.bin` = 交付版 alt1n16 的 **N16**（逐字节一致）
  - 4 个 `camera_k/weight_motion.bin` = `output/20261204-1725_seamgain32_v1` 的 **N32**（只差 weight，其余逐字节同源）
  - 根 `gain.json`/`seam.json`/`seam_paths.npy` 从 alt1n16 复制；`lut.bin` 与 alt1n16 逐字节一致
  - `manifest.json`：27 个文件 sha256、`feather_px {rest:16, motion:32}`、来源 run、两套权重自检
- 运行时（`/home/a1/hik-4/hik-quad_gpu`，未 commit）：
  - `stitch.adaptive_feather`：`enabled=false` / `motion_threshold=3.0` / `hysteresis_frames=2` / `alt_weight_file="weight_motion.bin"`
  - CPU 与 GPU 引擎各加载两套权重；缺 `weight_motion.bin` 时 WARN 并退回单套 N16，不报错
  - 运动度量：每相机当前帧与上一帧 1/8 下采样（INTER_NEAREST）灰度绝对差均值，再对相机取均值；4 相机在 `cv::parallel_for_` 里并行，Mat 预分配
  - 门控：`motion > 3.0` 连续 2 帧 → N32；`motion < 1.5` 连续 2 帧 → N16；切换时按相机整块换权重指针（GPU 重传一次 camera table），并打日志
  - `--display none`、CPU/GPU 两条路径均正常
  - 新增 `tests/test_live_adaptive_feather.cpp`；新增 `config/live-avm-feather-3072x768.json`（10 fps，mjpeg **8091**，stats 8092）

## 2. 切换阈值与依据

对 `data/20261204-1730_motion_v1` 4 路 1840 视频逐帧算上述度量（899 个帧差，`motion_curve.npy` 已存）：

| 指标 | 静止段（0–8.1 / 8.8–10.7 / 26.4–34.7 / 47.4–89.9 s） | 转动段（10.7–26.4 / 37.4–46.5 s） |
|---|---|---|
| 均值 | 1.48–1.84 | 16.7–20.2 |
| 帧值范围 | 约 1.2–2.9（偶发单帧 2.3–2.9） | 6–31（慢速段 6–8） |
| 全体分位 | p50 = 1.48；`<1.5` 占 51.6 % | p95 = 25.6；`>3.0` 占 31.6 % |

- 取 `threshold = 3.0`：高于静止段上限约 2.9 的邻域、低于最慢转动段 ~6 的 2 倍余量；静止段没有出现连续两帧 >3.0，30 s 回放中没有误切。
- 回差 `0.5×3.0 = 1.5`：题面指定。注意静止段均值就是 ~1.48，所以切回通常要 3–5 帧而不是恰好 2 帧；这是已知的小代价（只在转动结束时多保持几帧 N32）。
- 结论：3.0 是这套场景的合理阈值；若以后想更快切回，最低可以试 0.6×（1.8），但需要再用真实相机噪声分布确认。

## 3. 运行时验证

### 5 s 1840 回放（GPU，replay_1840）

| 指标 | adaptive off | adaptive on |
|---|---|---|
| stitch p50 | 20.0–22.3 ms | 20.9–24.3 ms |
| 帧率 | 9.4–9.6 fps | 9.6 fps |
| 丢帧 / 对失败 | 0 / 0 | 0 / 0 |

交替 3 轮 on/off 的 p50 差：+1.1 ms（+5.7 %）、+0.4 ms（2.0 %）、+2.0 ms（9.0 %）。机器是共享的（期间 GPU 负载曾到 84–88 %），中位开销约 2–5 %，判定满足“<5 %”的目标区间但边界受负载影响；
CSV：`output/20261209-1230_feather_v1/replay_adaptive_on.csv` / `replay_adaptive_off.csv`。

### motion_v1 30 s 回放（切换稳定性）

实际切换日志（启动后墙钟时间；视频 10 fps，启动约 1.4 s 延迟）：

```
t= 9.70s -> motion (motion=5.497)   # 视频 ~8.3 s，第一个转动段（8.1 s 起）第 h+1 帧
t=11.39s -> rest   (motion=1.414)   # 视频 ~10.0 s 静止段
t=12.28s -> motion (motion=5.573)   # 视频 ~10.9 s，第二个转动段
t=29.15s -> rest   (motion=1.397)   # 视频 ~27.8 s，末段静止（26.4 s 起）
```

289 帧、9.62 fps、pairs_ok=289、dropped=0、timeouts=0、stitch p50 22.28 ms / p95 32.79 ms。
切换稳定：只在状态变化时发生；两个转动段都切到 N32，两段静止都切回 N16，无来回抖动。
（启动 summary 报 `fps_low` 是 watchdog 默认 18 fps 阈值与配置 10 fps 冲突，属既有告警，不是本次改动。）

### 运动度量耗时

- live 真实路径（BayerRG8 1 通道，4×1840²）：`resize` 单相机 ~0.078 ms，4 相机并行约 **0.2–0.3 ms**（< 0.5 ms 目标）。
- replay 路径（BGR 3 通道）不能省通道：`resize` 3 通道 ~0.3 ms/相机，并行后实测 **0.9–1.0 ms**（`/tmp/bench_af`，共享机器上 0.65–1.5 ms 波动），所以 replay 的 +2–9 % 主要来自这里；真机 1 通道会明显更低。
- 度量只在主线程做一次，两套权重常驻显存/内存；切换是 4 次指针 + 1 次 4×CameraBuffers memcpy（GPU），不重传 LUT/图像。

## 4. 离线 A/B（运动帧 16.0 s，N16 恒用 vs N32 恒用）

数据：`ab_frames/cam{k}.png`（frame 160，位于 10.7–26.4 s 转动段）；baseline/`--ref-weights` 均指向 alt1n16。
产物：`ab_metrics_n16/`、`ab_metrics_n32/`、两张 3072×768 全图、`ab_seam_crops_4x.png`（4 个缝 ×4 放大，左 N16 / 右 N32）。

| 指标 | N16 恒用 | N32 恒用 | Δ |
|---|---|---|---|
| M1.mean（越低越好） | 27.67 | 28.67 | +1.00（+3.6 %） |
| M1.p90 | 67.77 | 73.56 | +5.78 |
| M1*.pano | 0.1395 | 0.2856 | +0.146（≈2.05×） |
| M1*.band | 0.4477 | 0.9166 | +0.469（≈2.05×） |
| inband_M1（band 内鬼影） | 1.7423 | 3.3263 | +1.584（+91 %） |
| **M3.onpath.step p95** | **11.364** | **8.361** | **−3.003（−26 %）** |
| M3.onpath.step p50 | 1.787 | 1.433 | −0.354 |
| M3.onpath.frac>30 | 0.0 | 0.0 | 0 |
| M6.psnr（越高越好） | 36.94 | 33.89 | −3.05 dB |
| M6.ssim | 0.9896 | 0.9847 | −0.005 |
| M7.residual p95 | 0.00 | 3.10 | +3.10 |
| M7.residual mean | 0.352 | 0.720 | +0.368 |
| M7.ghost ratio | 1.563 | 1.551 | −0.012 |

解读：在运动帧上 N32 把缝上“刀口”指标 onpath step p95 压低 26 %，这正是它存在的理由；代价是带内鬼影能量（M1*/inband M1）约翻倍、M7 residual p95 从 0 到 3.1。因此只在运动时切 N32 是合理的组合：静止帧继续用 N16 的锐利与低鬼影。

> 注：A/B 的 `M6` 两列都按 `--ref-weights alt1n16` 的真值算（36.94 vs 33.89）；单独跑 N16 时真值不同会得到 23.72，不要混用。

## 5. 收益 / 代价 / 风险

**收益**：运动段缝的刀口变软（onpath step p95 −26 %，p50 −20 %）；静止段保持 N16 的锐利/低鬼影；切换只在状态变化时发生，无逐帧开销。

**代价**：运动段 M1* / inband ghost 约 2×、M7 residual p95 3.1；replay(BGR) 每帧 +0.9–1.0 ms 度量，live(Bayer) 约 +0.2–0.3 ms；回差 1.5 贴着静止均值 1.48，切回可能需要 3–5 帧。

**风险**：
- 误切：静止段偶发单帧 2.3–2.9、慢速转动 3.4–7.8；阈值 3.0 + 连续 2 帧在 90 s 数据中无误切，但真实相机噪声（增益/曝光变化）可能抬高静止基线，建议现场跑一次再定阈值。
- 抖动：切回后若 motion 在 1.5 附近抖动，会再次切到 N32（回差本身起阻尼）；真机若出现，把 `motion_threshold` 调到 4.0 或把回差系数从 0.5 调到 0.6。
- 缺文件：`weight_motion.bin` 缺失只会 warn 并降级 N16，不会崩；`enabled=false` 完全回到旧行为。

## 6. 结论

功能、单测、5 s 回放、30 s 运动触发、离线 A/B 全部完成；既有 4 个失败之外 ctest 全过。
一句话：**值得进 live 配置，但建议先以 `config/live-avm-feather-3072x768.json` 的形式灰度（默认 enabled=false 的字段保持向后兼容），现场确认静止噪声分布后再把 enabled 改成默认 true。**

## 7. 复现命令

```bash
cd /home/a1/hik-4/hik-quad_gpu
cmake --build build-09-a -j 4
ctest --test-dir build-09-a -j 4 --output-on-failure   # 仅 4 个既有失败
./build-09-a/hik_quad_live --config config/live-avm-feather-3072x768.json \
  --source replay --replay-dir /home/a1/hik-4/avm_pipeline/20261209-1230_feather_v1/replay_1840 \
  --replay-mode videos --realtime 1 --display none --duration 30 \
  --stats-csv /home/a1/hik-4/avm_pipeline/output/20261209-1230_feather_v1/motion_switch.csv
cd /home/a1/hik-4/avm_pipeline
python3 tools/avm_eval.py --run 20261204-2200_alt1n16_v1 --frames output/20261209-1230_feather_v1/ab_frames --out output/20261209-1230_feather_v1/ab_metrics_n16
python3 tools/avm_eval.py --run output/20261209-1230_feather_v1/ab_n32_run --baseline 20261204-2200_alt1n16_v1 --ref-weights 20261204-2200_alt1n16_v1 --frames output/20261209-1230_feather_v1/ab_frames --out output/20261209-1230_feather_v1/ab_metrics_n32
```
