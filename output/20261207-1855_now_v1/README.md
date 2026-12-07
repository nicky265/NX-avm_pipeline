# 20261207-1855_now_v1 — 现拍单帧

2026-12-07 18:55 现场抓 2 组 1840×1840@10fps（offset 616/104，15 ms / 18 dB，BayerRG8，自由运行，skew 1.08 ms），
取 frame_001，用 `camera_k/gain.json` 手工预乘后分别用两个候选渲染：

| 文件 | 内容 |
|---|---|
| `20261207-1855_now_v1_pano_3072x768_alt1n16.png` | 备选1（geom v1 + gain + DP seam N16），CPU 35.8 ms |
| `20261207-1855_now_v1_pano_3072x1166_alt2.png` | 备选2（3072×1166，vFOV 100.03°），CPU 80.8 ms |
| `20261207-1855_now_v1_as_captured_vs_lift_x4.jpg` | 上=实拍原样、下=数字提亮 ×4（仅用于看几何） |
| `20261207-1855_now_v1_raw_cam0..3.png` | 原始 Bayer 帧留档 |

**为什么暗**：房间主照明当时没开（只有少量顶灯），原始帧均值 8.4–9.2、全景 16.1。不是拼接或增益问题：
12-04 那批好看的全景是同一个 20 ms / 18 dB 配置、在开灯状态下拍的（均值 52）。
几何与接缝在这帧上仍然干净：门框/柜角/棋盘格/椅背都是单层边缘，四条缝无重影。

复跑：`hik_quad_capture --config /tmp/cap_now.json --out /tmp/now1840 --frames 2` → 预乘 gain →
`hik_quad_stitch --calib avm_pipeline/20261204-2200_alt1n16_v1 --input <dir> --out x.png`
