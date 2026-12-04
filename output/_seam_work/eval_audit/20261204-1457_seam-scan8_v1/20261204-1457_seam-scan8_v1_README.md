# 20261204-1457_seam-scan8_v1 — 四路环视离线评测报告
## 1. 配置
| 项 | 值 |
|---|---|
| run_id | `20261204-1457_seam-scan8_v1` |
| baseline | `20261204-1405_geom_v1` |
| 帧目录 | `/home/a1/hik-4/hik-quad_gpu/data/audit-1840` |
| 帧数 / 模式 | 1 / image |
| 输出尺寸 | 3072 × 768，focal=488.923985 px |
| ROI 来源 | yml_centered |
| 参考带 | 31.15% (735035 px), ramp=8.0°, w_min=0.05 |

## 2. 指标

| 指标 | run | baseline | delta |
|---|---|---|---|
| M1.mean  (gray, lower=better) | 11.7310 | 10.1199 | 1.6112 |
| M1.p90 | 33.4460 | 27.4537 | 5.9923 |
| M1*.pano | 0.0226 | 0.5642 | -0.5416 |
| M1*.band (fixed ref band) | 0.0724 | 1.6265 | -1.5541 |
| M2.frac  (frac of panorama) | 0.0009 | 0.0284 | -0.0274 |
| M2*.frac (weight-invariant) | 0.5213 | 0.1121 | 0.4092 |
| M3a.step p50 (%) | 13.1329 | 7.7636 | 5.3693 |
| M3a.dE2000 p50 | 3.9904 | 0.9819 | 3.0086 |
| M3b.step p50 (%) | 32.0798 | 20.8150 | 11.2648 |
| M3b.dE2000 p50 | 7.9589 | 2.7406 | 5.2183 |
| M4.med (px) | nan | 6.9408 | - |
| M4.med_far (px) | nan | 0.6480 | - |
| M4.p90_far (px) | nan | 0.8756 | - |
| M4.n_blocks | 0.0000 | 108.0000 | -108.0000 |
| M5.holes | 0.0000 | 0.0000 | 0.0000 |
| M5.band25 | 0.0060 | 0.1153 | -0.1093 |
| M5.band05 | 0.0092 | 0.3116 | -0.3023 |
| M5.support (overlap) | 0.0096 | 0.7773 | -0.7677 |
| M6.psnr (dB, higher=better) | 46.7713 | 35.8907 | 10.8806 |
| M6.ssim | 0.9971 | 0.9837 | 0.0134 |
| M6.psnr_far (dB) | nan | 34.5193 | - |

flags: `M4_low_texture`

## 3. 结论 / 验收

验收级别：**L2**；L1 pass=**False**，L2 pass=**False**，overall=**False**。

### 必须改善

| 指标 | 值 | 基线 | 阈值 | 判定 | 理由 |
|---|---|---|---|---|---|
| `M3b.step(L1)` | 32.0798 | 20.8150 | <=3.0% and improvement>=70.0% | FAIL | step=32.080%, improvement=-54.1% |
| `M3.dE(L1)` | 3.9904 | 0.9819 | <=3.0 | FAIL | Lab dE2000 at k=16 |
| `M2(L1)` | 0.0009 | 0.0284 | <=0.45x base and <=0.12% | PASS | weighted active bad pixels |
| `M1*band(L1)` | 0.0724 | 1.6265 | <=0.50x base | PASS | ghost energy in reference band |
| `M6.psnr(L1)` | 46.7713 | 35.8907 | >=base+3.0 dB | PASS | fidelity vs single-camera seam composite |
| `M5.band25(L1)` | 0.0060 | 0.1153 | <=0.12% | PASS | reference band25 coverage |
| `M1.mean(L1)` | 11.7310 | 10.1199 | <=1.6x base (allowed rise) | PASS | narrow band raises M1 honestly |
| `M1.p90(L1)` | 33.4460 | 27.4537 | <=1.5x base (allowed rise) | PASS | narrow band raises M1 honestly |

### 不得回退

| 指标 | 值 | 基线 | 阈值 | 判定 | 理由 |
|---|---|---|---|---|---|
| `M3a.step` | 13.1329 | 7.7636 | <=3% and <=base+1pp | FAIL | seam local step |
| `M4.med_far` | - | 0.6480 | <=0.7 px and <=base+0.1 px | FAIL | far-field alignment |
| `M4.p90_far` | - | 0.8756 | <=1.1x base | FAIL | far-field alignment p90 |
| `M2*` | 0.5213 | 0.1121 | |delta|<=1pp | FAIL | geometry-only cyan fraction must stay invariant |
| `M5.holes` | 0.0000 | 0.0000 | ==0 | PASS | no uncovered pixels |
| `M5.max_sumdev` | 0.0000 | 0.0000 | <=1e-6 | PASS | weight closure |
| `geom.width` | 3072.0 | 3072.0 | identical | PASS | FOV/size must match |
| `geom.height` | 768.0000 | 768.0000 | identical | PASS | FOV/size must match |

**失败项（L1）**：`M3b.step(L1)`=32.0798（基线 20.8150，要求 <=3.0% and improvement>=70.0%）；`M3.dE(L1)`=3.9904（基线 0.9819，要求 <=3.0）；`M3a.step`=13.1329（基线 7.7636，要求 <=3% and <=base+1pp）；`M4.med_far`=-（基线 0.6480，要求 <=0.7 px and <=base+0.1 px）；`M4.p90_far`=-（基线 0.8756，要求 <=1.1x base）；`M2*`=0.5213（基线 0.1121，要求 |delta|<=1pp）

## 4. 口径说明 / 已知歧义

- **M3 的 P**：真实 run 使用融合图 P=ΣwR；M0 用例 #2 为复现文档 22.2 采用硬接缝 composite（详见 metrics.py 自检）。
- **参考带**：用标定解析几何 θ 场 + 8° softmax 得到 31.15%（3072×768）；文档 29.9% 来自旧畸变 LUT 反解，见 `band.note`。
- **M4**：med 为全块中位，med_far 为 |d|≤1 px 的远场块中位；本场景近距物体视差大，med 会显著大于 report 的远场数值。
- **M5.support**：采用“第二权重 >1e-3”的重叠支撑率（ramp8 期望 71.9%），而非“任一权重”恒为 100% 的平凡口径。

指标 JSON：`20261204-1457_seam-scan8_v1/20261204-1457_seam-scan8_v1_metrics.json`
