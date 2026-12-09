# 20261209-1230_feather_v1 — 按运动量自适应羽化（N16 ↔ N32）

同一个缝/同一套几何，带两套羽化权重：

| 文件 | 羽化 | 用途 |
|---|---|---|
| `camera_k/weight.bin` | N=16 | 静止档（默认，最锐利硬缝） |
| `camera_k/weight_motion.bin` | N=32 | 运动档（机架转动/画面快速变化时吸收 16–19 px 错位） |

其余文件（`intrinsics.yml`、`extrinsics.yml`、`lut.bin`、`gain.json`、根 `gain.json`/`seam.json`/`seam_paths.npy`）与
`20261204-2200_alt1n16_v1` 完全一致；`lut.bin` 逐字节相同（manifest 内有 sha256 与自检）。
两套权重自检：`max|Σw−1| = 0`、holes = 0、`w>1e-6 且 map<0` = 0、覆盖 100 %、`max|w16−w32| = 0.25 ≤ 0.26`。

## 怎么用（hik-quad_gpu）

```jsonc
"stitch": {
  "calibration_dir": "/home/a1/hik-4/avm_pipeline/20261209-1230_feather_v1",
  "adaptive_feather": {
    "enabled": true,
    "motion_threshold": 3.0,     // 1/8 灰度平均绝对帧差
    "hysteresis_frames": 2,
    "alt_weight_file": "weight_motion.bin"
  }
}
```

```bash
cd /home/a1/hik-4/hik-quad_gpu
./build-09-a/hik_quad_live --config config/live-avm-feather-3072x768.json \
  --source replay --replay-dir /home/a1/hik-4/avm_pipeline/20261209-1230_feather_v1/replay_1840 \
  --replay-mode videos --realtime 1 --display none --duration 5
```

- 静止档 = `weight.bin`（N16）；运动超过阈值连续 h 帧后整块指到 `weight_motion.bin`（N32）。
- 回到静止需要 motion < threshold×0.5 连续 h 帧。切换只在状态变化时做一次指针替换，不逐帧重传。
- CPU/GPU 两条 stitch 路径都支持；`--display none` 正常。
- `replay_1840/` 是 `data/20261204-1730_motion_v1` 的软链接（1840×1840@10 fps，含 20°/s 转动段），仅用于测试，可选。

## 回滚

- 关掉自适应：`adaptive_feather.enabled = false` → 只加载 `weight.bin`（N16），行为与 alt1n16 完全一致。
- 或把 `calibration_dir` 指回 `20261204-2200_alt1n16_v1`。
- 删除 `weight_motion.bin` 不会报错：启动时打 warning 并退回单套 N16。

## 验证摘要

- `ctest --test-dir build-09-a`：仅既有 4 个失败（test_capture_sync / test_replay_source / test_sync_selector / test_upstream_compat），新增 `test_live_adaptive_feather` 通过（CPU+GPU）。
- 5 s 1840 回放：0 丢帧、0 对失败；stitch_ms p50 相对关闭自适应 +2～5 %（共享机器上波动 2–9 %）。
- motion_v1 30 s 回放：按预期在转动段切 motion、回静止段切回 rest（日志见报告）。
- 离线 A/B（运动帧）：onpath step p95 11.36 → 8.36 px；代价 M1.mean +3.6 %、inband ghost +91 %、M7 residual p95 0 → 3.1。

详见 `../output/20261209-1230_feather_v1/20261209-1230_feather_v1_report.md`。
