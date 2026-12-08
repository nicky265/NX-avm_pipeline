# 20261208-2215_delta_v1 — 920 域接缝错位 Δ / 时间偏移估计

## 复跑

```bash
# 0) 920 域标定（2x 下采样，写 /tmp/calib920；不触碰原始 Calibration/）
python3 make_calib920.py /tmp/calib920

# 1) LUT + 权重
cd /home/a1/hik-4/avm_pipeline
python3 tools/avm_build.py geom --calib /tmp/calib920/2027-12-4_1_1840 --width 3072 --height 768 --out /tmp/calib920/run --sigma 35 --chunk-rows 128
python3 tools/avm_build.py weights --calib /tmp/calib920/2027-12-4_1_1840 --out /tmp/calib920/run --ramp 8 --width 3072 --height 768

# 2) 逐帧 Δ（约 4 分钟，流式读 4 路 503 帧）
cd /home/a1/hik-4/avm_pipeline/output/20261208-2215_delta_v1
python3 measure_delta.py          # -> ..._delta_per_frame.csv, _patches.npy
python3 omega_probe.py            # -> /tmp/probe/omega_raw.npy
python3 make_deliverables.py      # -> ..._omega.csv, ..._delta_summary.csv, ..._dt_estimate.csv, ..._delta_vs_omega.png
python3 make_figures.py           # -> ..._worst_frames_1to1.png, ..._cut_before_after_1to1.png
```

## 结论

- Δ（接缝错位）p50 ≈ **28 px @3072×768 = 3.3°**，p95 ≈ 40 px，max 56 px。
- 四路相对时间偏移 **不可辨识**：Δx 对 ω 回归 R² ≈ 0，标准误 14–25 ms。
- 归因：**近场视差 ≈ 100%**（0.27 m 基线 × 2.4–6.5 m 深度），skew 在本 clip 里 ≤ 2–4 px。
- 不值得做重锚/硬触发；需要深度感知接缝或缩小基线。

细节见 `20261208-2215_delta_v1_report.md`。
