# 20261204-1527_ramp4gain_v1

- tech: `ramp4gain` / version 1 / `2026-12-04T15:27:13+08:00` / Asia/Shanghai
- 内容: 几何 geom_v1 + 4° ramp 软权重 + 增益(gain_v1)，无接缝
- 几何源: `20261204-1405_geom_v1`（几何未改，仅复用其 lut.bin/yml）
- 增益源: `20261204-1512_gain_v1/gain.json`（值未改）
- 输出: 3072x768，ramp=4.0，feather_N=16，seam_mode=`soft`，gain_mode=`per_camera`

## 权重硬校验（打包前断言）

| 项 | 结果 |
|---|---|
| Σw 最小 | 0.9999999701976776 |
| Σw 最大 | 1.0000000298023224 |
| max |Σw-1| | 2.9802322387695312e-08 |
| hole 像素 | 0 |
| w>0 但 map 无效 | 0 |
| 零覆盖像素 | 0 |

## lut.bin 与 geom_v1 逐字节一致性（sha256）

| camera | sha256 | 与 geom_v1 |
|---|---|---|
| camera_0 | `5417e04b3f7d10ebd62e2fd6dd56268cac2f692ebbfee04872d5254b2d65713b` | 一致 |
| camera_1 | `b211adc8d55e78c868e202cf42547eba46573b21b3cd85bba5c6a9c3c5898f2e` | 一致 |
| camera_2 | `12ff168b7fe65ae6cb32fb7ddbf0bac33b6cb2b4b955e605039d796a54f458fd` | 一致 |
| camera_3 | `50ec8a8389ebb98ac0df80ea22646449e4e4529aac04e6cca0a5cf3a240c12ed` | 一致 |

## 评测对比（同一批帧 audit-1840，n=1，帧 sha256 `589145b3aaaccfc6…`）

评测器: `python3 avm_pipeline/tools/avm_eval.py --run <dir> --frames hik-quad_gpu/data/audit-1840`（指标的 M4/M6 口径正由其他 agent 修，此处只报当前输出，不改评测器）。

| 指标 | geom_v1 | ramp6gain | ramp4gain | seamgain |
|---|---|---|---|---|
| M1.mean ↓ | 25.48 | 30.00 | 32.50 | 14.52 |
| M1.p90 ↓ | 62.43 | 94.93 | 114.87 | 43.66 |
| M1*.band ↓ | 4.1403 | 4.9377 | 3.5412 | 0.1773 |
| M2.frac ↓ | 0.0782 | 0.0623 | 0.0432 | 0.0027 |
| M2*.frac (weight-invariant) ↓ | 0.3111 | 0.3127 | 0.3127 | 0.3127 |
| M3.onpath.step p50 (灰阶) ↓ | 1.10 | 1.13 | 1.23 | 1.08 |
| M3.onpath.step p95 (灰阶) ↓ | 6.39 | 6.25 | 6.39 | 4.60 |
| M3.onpath.rows>30 | 2 | 2 | 1 | 1 |
| M3a.step p50 (%) | 7.97 | 8.17 | 9.11 | 14.79 |
| M5.holes | 0 | 0 | 0 | 0 |
| M6.psnr (dB) | 24.44 | 25.34 | 26.82 | 24.27 |
| M6.ssim | 0.9474 | 0.9577 | 0.9691 | 0.9471 |

说明：

- `M1 / M1* / M2` 的“活跃像素”由该变体权重决定；seamgain 是硬缝（羽化 N=16），重叠区大部分像素只有一路权重>0.05，因此其 M1 只在缝带内取样（M1.frac≈0.015），**与 soft ramp 变体不可直接横比**，仅作记录。
- `M3.onpath` 是评测器按“变体自报的缝路径/等权线”在*拼接后全景*上取的相邻列差；硬缝的过渡被羽化摊到 16 px，所以该值偏小，不能单独当“刀口”用。
- 真正的刀口量在下面“缝两侧相机差”：逐行取缝两侧最近列 |ΔI|（增益后 per-camera 图）。

## 缝两侧相机差（刀口代理，逐行最近列 |ΔI|，全部 4 缝 × 768 行）

| 线 | p50 | p95 | max | >30 行数 |
|---|---|---|---|---|
| geom_v1 等权线（无增益） | 18.0 | 182.0 | 250 | 1181 |
| 增益后等权线 | 10.0 | 165.0 | 248 | 1048 |
| 旧 seam_v1 缝线（增益后） | 8.0 | 46.4 | 141 | 270 |
| 新 seamgain 缝线（增益后） | 6.0 | 49.0 | 121 | 298 |

`cut` 统计（羽化带外侧 ±N/2 处的两路差）在宽羽化时会取到不同场景列，数值（seam.json 里的 `knife_stats.cut`）只作诊断，选版与上表都用 `near`。

## 复现

```bash
python3 avm_pipeline/tools/avm_eval.py --run avm_pipeline/output/20261204-1527_ramp4gain_v1 \
    --frames hik-quad_gpu/data/audit-1840
```

构建脚本与中间缓存：`avm_pipeline/output/_seamgain_work/`（`run_build.py`, `visuals.py`, `finalize_runs.py`, `solve_report.json`）。
