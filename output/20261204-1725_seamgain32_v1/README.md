# 20261204-1725_seamgain32_v1

面向**运动平台**的正式交付版：在 `20261204-1527_seamgain_v1` 的基础上**只把羽化宽度 N 从 16 改成 32**，
几何（lut.bin / intrinsics / extrinsics）、增益值（gain.json）、接缝路径（seam_paths.npy / seam.json）
全部原样复用，没有重新解缝、没有改任何一个标定值。

- tech: `seamgain32` / version 1 / 本地时间 2026-12-04 17:25（Asia/Shanghai）
- 几何来源: `avm_pipeline/20261204-1405_geom_v1`（lut.bin 与 geom_v1 逐字节一致，sha256 见下）
- 增益来源: `20261204-1512_gain_v1/gain.json`（原样复制，值未改）
- 缝来源: `20261204-1527_seamgain_v1`（`seam_paths.npy` / `seam.json` 原样复制；羽化只体现在 `weight.bin`）
- 输出: 3072×768，ramp=8.0，feather_N=32，seam_mode=`dp`，gain_mode=`per_camera`
- 采用 N=32 的依据：`output/20261204-1640_motion_v1/sensitivity_table.md`（20 fps、yaw 20°/s、skew≈38 ms 下
  N ≥ 2–3×每帧位移 8.5 px + skew 6.5 px ≈ 20–40 px，且 N ≤ 0.5×近距视差分裂 52 px）

## 与原版的关系

| 项 | N=16 原版 | 本 run |
|---|---|---|
| `camera_k/lut.bin` | geom_v1 | **逐字节相同**（未重算几何） |
| `camera_k/intrinsics.yml`/`extrinsics.yml` | geom_v1 | 原样复制 |
| `camera_k/gain.json`、根 `gain.json` | gain_v1 | 原样复制（sha256 相同） |
| `seam_paths.npy` | 重解结果 | **原样复制**（sha256 相同，未重解） |
| `seam.json` | 重解结果 | 原样复制（其中 `feather_px=16` 是历史元数据；实际羽化由 `weight.bin` 决定，N=32） |
| `camera_k/weight.bin` | N=16 羽化 | **唯一改动**：同一 base（ramp8 softmax）+ 同一缝路径，羽化宽度 32 |

## 权重硬校验（打包前 + 从磁盘回读各一次）

| 项 | 结果 |
|---|---|
| Σw 最小 / 最大 | 1.0 / 1.0（float64 下 max\|Σw−1\|=0.000e+00，要求 ≤1e−6） |
| hole 像素（Σw<1−1e−9） | 0 |
| `weight>1e−6` 但 map 无效（mapx<0 或 mapy<0） | 0 |
| 负权重 / >1 像素 | 0 / 0 |
| 缝路径严格有效期检查 | 4×768 行全部有效（invalid_rows=0） |
| 与 N=16 的权重差异 | 全部落在缝路径 ±16 px 的加宽裙边内（越界 0 像素） |
| 符号链接 | 0（逐文件 `os.path.islink` 断言，已把 pack 的硬链接解成独立副本） |

## sha256

| 文件 | sha256 |
|---|---|
| `camera_0/lut.bin` | `5417e04b3f7d10ebd62e2fd6dd56268cac2f692ebbfee04872d5254b2d65713b` |
| `camera_1/lut.bin` | `b211adc8d55e78c868e202cf42547eba46573b21b3cd85bba5c6a9c3c5898f2e` |
| `camera_2/lut.bin` | `12ff168b7fe65ae6cb32fb7ddbf0bac33b6cb2b4b955e605039d796a54f458fd` |
| `camera_3/lut.bin` | `50ec8a8389ebb98ac0df80ea22646449e4e4529aac04e6cca0a5cf3a240c12ed` |
| `gain.json`（根与每相机同名同内容） | `4732f0ef0f83daf3f1f97481b2fcf1aea10e64c7e0681ecf77a589415d4b934b` |
| `seam_paths.npy` | `1ca644139e002ee46b9bff2f9f47a99772ecf267f82ed7879ebc8257b56cecc0` |
| `seam.json` | `cf86b7e8a91f4f07a402fd4b9c4a43309a0779d401bacba7ec581127593f5252` |
| `camera_0/weight.bin` | `9d625c1d0809610fda7aa1aa59328e0b804d346e5d4da02adfd0c1f66c792c45` |
| `camera_1/weight.bin` | `50bf5d8ad8fc7a77399d236d58054dbc82dbb7a02f1e0276c4b04e18b0a0d985` |
| `camera_2/weight.bin` | `a30bed92375ebbb425dcd1b248471cf80b00a791cab581b6c6c952903b4064a2` |
| `camera_3/weight.bin` | `eef1cb3b8a54a240c82c9edf93e293f131e3eb252ef63698e3212028deeba612` |

（gain.json 与 gain_v1 的 sha256 相同：`4732f0ef…934b`；`pack.verify_manifest` 返回空。）

## 指标对比：N=16 vs N=32

评测：`avm_pipeline/tools/avm_eval.py --run <run> --ref-weights avm_pipeline/20261204-1405_geom_v1`
（M6 真值固定为 geom_v1 权重选出的单相机合成；未改评测器。注意：`--baseline` 与 `--ref-weights` 同用时评测器会让同 LUT 的 baseline 抢占真值并改写 baseline 的 metrics.json，因此这里只传 `--ref-weights`）。N=16 的数字来自
`20261204-1527_seamgain_v1/metrics.json`；N=32 为本次新评测。两套帧集的 N=16 / N=32 均在**同一帧集**上测量。

### 帧集 `hik-quad_gpu/data/audit-1840`（n=1，帧 sha256 `589145b3…`）

| 指标 | N=16 (`20261204-1527_seamgain_v1`) | N=32 (本 run) | Δ (N32−N16) |
|---|---|---|---|
| M1.mean | 14.5196 | 17.6993 | +3.1797 |
| M1.p90 | 43.6593 | 53.1268 | +9.4675 |
| M1_star.pano | 0.0553 | 0.1343 | +0.0790 |
| M1_star.band | 0.1773 | 0.4309 | +0.2536 |
| M2.frac | 0.0027 | 0.0067 | +0.0040 |
| M2_star.frac | 0.3127 | 0.3127 | +0.0000 |
| M3.onpath.step p50 | 1.0850 | 0.7855 | -0.2994 |
| M3.onpath.step p95 | 4.5997 | 3.6989 | -0.9008 |
| M3.onpath.grad_ratio p50 | 0.5217 | 0.4902 | -0.0315 |
| M3.onpath.grad_ratio p95 | 2.0000 | 2.0288 | +0.0289 |
| M7.residual p95 | 0.0000 | 1.1024 | +1.1024 |
| M7.ghost_ratio | 1.6312 | 1.6188 | -0.0124 |
| M6.psnr | 24.2731 | 24.1249 | -0.1482 |
| M6.ssim | 0.9471 | 0.9479 | +0.0008 |

### 帧集 `hik-quad_gpu/data/replay/fullres_frames`（3072×2048 → 裁 ROI 616,104）

| 指标 | N=16 (`20261204-1527_seamgain_v1`) | N=32 (本 run) | Δ (N32−N16) |
|---|---|---|---|
| M1.mean | 7.8475 | 8.0324 | +0.1849 |
| M1.p90 | 21.0867 | 21.5678 | +0.4811 |
| M1_star.pano | 0.0318 | 0.0637 | +0.0320 |
| M1_star.band | 0.1020 | 0.2045 | +0.1026 |
| M2.frac | 0.0010 | 0.0021 | +0.0011 |
| M2_star.frac | 0.1159 | 0.1159 | +0.0000 |
| M3.onpath.step p50 | 0.3516 | 0.2178 | -0.1338 |
| M3.onpath.step p95 | 2.8136 | 2.0312 | -0.7824 |
| M3.onpath.grad_ratio p50 | 1.4646 | 0.8528 | -0.6119 |
| M3.onpath.grad_ratio p95 | 3.3616 | 2.9402 | -0.4214 |
| M7.residual p95 | 0.0000 | 0.8121 | +0.8121 |
| M7.ghost_ratio | 0.8560 | 0.8479 | -0.0081 |
| M6.psnr | 32.3519 | 32.4174 | +0.0656 |
| M6.ssim | 0.9757 | 0.9762 | +0.0005 |

口径提醒：
- `M1` / `M1*` / `M2` 的活跃像素由权重决定：硬缝下重叠带大部分像素只有一路权重 >0.05，N=32 把羽化带加宽后
  “参与比较”的像素更多，因此这三个指标天然比 N=16 差，不能与 soft ramp 变体横比；`M2*.frac` 是权重无关口径。
- `M7` 对硬缝恒接近 0（每像素选最高权重相机），只有 N=32 的加宽羽化会引入少量双相机混合，故 M7.residual 从 0 变为少量非零，属预期。
- `M3.onpath` 沿缝路径量拼接全景上的相邻列台阶：N=32 更宽羽化把台阶摊得更平，p95 反而**变好**。

## 可视化（本目录）

- `20261204-1725_seamgain32_v1_seam21_N16_vs_N32_2x.png`：门缝 (2,1) x≈461、y≈384 的 500×500 区域 2× 双三次，上 N=16 下 N=32。
- `20261204-1725_seamgain32_v1_seam10_N16_vs_N32_2x.png`：桌面缝 (1,0) x≈1160、y≈384 的 500×500 区域 2× 双三次，上 N=16 下 N=32。

## 结论

**静态指标上 N=32 比 N=16 略差，幅度不大**：audit-1840 上 M1.mean 14.52→17.70（+3.18 灰阶）、
M1*.band 0.177→0.431、M2.frac 0.0027→0.0067、M6.psnr 24.27→24.12 dB（−0.15）；
fullres 上差距更小：M1.mean 7.85→8.03（+0.18）、M1*.band 0.102→0.205、M2.frac 0.0010→0.0021、M6.psnr 32.35→32.42 dB（+0.07）。
换来的是沿缝台阶更平（M3.onpath p95 4.60→3.70 audit、2.81→2.03 fullres）以及运动下的容差（见 motion_v1 敏感度表）。
