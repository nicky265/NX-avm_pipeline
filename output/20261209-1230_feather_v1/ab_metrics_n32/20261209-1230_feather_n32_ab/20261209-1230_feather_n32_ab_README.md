# 20261209-1230_feather_n32_ab — 四路环视离线评测报告
## 1. 配置
| 项 | 值 |
|---|---|
| run_id | `20261209-1230_feather_n32_ab` |
| baseline | `20261204-2200_alt1n16_v1` |
| 帧目录 | `/home/a1/hik-4/avm_pipeline/output/20261209-1230_feather_v1/ab_frames` |
| 帧数 / 模式 | 1 / image |
| 输出尺寸 | 3072 × 768，focal=488.923985 px |
| ROI 来源 | yml_centered |
| M6 真值基准 | `ref: 20261204-2200_alt1n16_v1` (fixed=True) |
| 参考带 | 31.15% (735035 px), ramp=8.0°, w_min=0.05 |

## 2. 指标

| 指标 | run | baseline | delta |
|---|---|---|---|
| M1.mean  (gray, lower=better) | 28.6735 | 27.6704 | 1.0031 |
| M1.p90 | 73.5552 | 67.7709 | 5.7843 |
| M1*.pano | 0.2856 | 0.1395 | 0.1461 |
| M1*.band (fixed ref band) | 0.9166 | 0.4477 | 0.4688 |
| M2.frac  (frac of panorama) | 0.0119 | 0.0058 | 0.0060 |
| M2*.frac (weight-invariant) | 0.3776 | 0.3776 | 0.0000 |
| M3a.step p50 (%) | 22.1762 | 23.4826 | -1.3063 |
| M3a.dE2000 p50 | 6.9035 | 7.3922 | -0.4887 |
| M3b.step p50 (%) [gate REMOVED] | 40.9369 | 40.9369 | 0.0000 |
| M3b.dE2000 p50 [gate REMOVED] | 12.2426 | 12.2426 | 0.0000 |
| M3c.shift p50 (px, geom) | 67.0463 | 67.0463 | 0.0000 |
| M3c.shift p90 (px) | 153.0172 | 153.0172 | 0.0000 |
| M3c.dx p50 (px, signed) | -30.0000 | -30.0000 | 0.0000 |
| M3c.dy p50 (px, signed) | -0.8470 | -0.8470 | 0.0000 |
| M3c.resid zero p50 (gray) | 21.2967 | 21.2967 | 0.0000 |
| M3c.resid best p50 (gray) | 8.7225 | 8.7225 | 0.0000 |
| M3c.explained frac (geom share) | 0.4753 | 0.4753 | 0.0000 |
| M3c.near shift p50 | 71.1062 | 71.1062 | 0.0000 |
| M3c.near dy p50 | -2.7592 | -2.7592 | 0.0000 |
| M3c.near explained frac | 0.2563 | 0.2563 | 0.0000 |
| M3c.far shift p50 | 65.2993 | 65.2993 | 0.0000 |
| M3c.far dy p50 | -0.4762 | -0.4762 | 0.0000 |
| M3c.far explained frac | 0.6080 | 0.6080 | 0.0000 |
| M3c.low_resp / flat rows | 0.0000 | 0.0000 | 0.0000 |
| B.gap_frac (missing, lower=best) | 0.4321 | 0.4321 | 0.0000 |
| B.inband_M1 (ghost, lower=best) | 3.3263 | 1.7423 | 1.5841 |
| B.split_px (geometry, lower=best) | 52.4588 | 52.4588 | 0.0000 |
| M3.onpath.step p50 | 1.4327 | 1.7868 | -0.3541 |
| M3.onpath.step p95 | 8.3610 | 11.3642 | -3.0032 |
| M3.onpath.frac>30 | 0.0000 | 0.0000 | 0.0000 |
| M3.onpath.grad_ratio p95 | 2.2192 | 2.2420 | -0.0229 |
| M3.onpath.abrupt frac | 0.0085 | 0.0072 | 0.0013 |
| M4.med (px) | 6.6741 | 6.6741 | 0.0000 |
| M4.med_far (px) | 0.6264 | 0.6264 | 0.0000 |
| M4.p90_far (px) | 0.9290 | 0.9290 | 0.0000 |
| M4.n_blocks | 479.0000 | 479.0000 | 0.0000 |
| M5.holes | 0.0000 | 0.0000 | 0.0000 |
| M5.band25 | 0.0216 | 0.0111 | 0.0104 |
| M5.band05 | 0.0376 | 0.0191 | 0.0185 |
| M5.support (overlap) | 0.0409 | 0.0201 | 0.0208 |
| M6.psnr (dB, higher=better) | 33.8938 | 36.9403 | -3.0466 |
| M6.ssim | 0.9847 | 0.9896 | -0.0050 |
| M6.psnr_far (dB) | 38.8321 | 42.4222 | -3.5901 |
| M7.residual p95 | 3.1007 | 0.0000 | 3.1007 |
| M7.residual mean | 0.7197 | 0.3515 | 0.3681 |
| M7.ghost ratio (x) | 1.5513 | 1.5629 | -0.0116 |

flags: `M7_double_edge_hint`

## 3. 结论 / 验收

验收级别：**L2**；L1 pass=**False**，L2 pass=**False**，overall=**False**。

### 必须改善

| 指标 | 值 | 基线 | 阈值 | 判定 | 理由 |
|---|---|---|---|---|---|
| `M3.onpath.step_p95(L1)` | 8.3610 | 11.3642 | <=30% and <=base+1.5pp | PASS | knife-edge step along seam_paths |
| `M2(L1)` | 0.0119 | 0.0058 | <=0.45x base and <=0.12% | FAIL | weighted active bad pixels |
| `M1*band(L1)` | 0.9166 | 0.4477 | <=0.50x base | FAIL | ghost energy in reference band |
| `M6.psnr(L1)` | 33.8938 | 36.9403 | >=base+3.0 dB | FAIL | fidelity vs single-camera seam composite |
| `M5.band25(L1)` | 0.0216 | 0.0111 | <=0.12% | PASS | reference band25 coverage |
| `M1.mean(L1)` | 28.6735 | 27.6704 | <=1.6x base (allowed rise) | PASS | narrow band raises M1 honestly |
| `M1.p90(L1)` | 73.5552 | 67.7709 | <=1.5x base (allowed rise) | PASS | narrow band raises M1 honestly |

### 不得回退

| 指标 | 值 | 基线 | 阈值 | 判定 | 理由 |
|---|---|---|---|---|---|
| `M3a.step` | 22.1762 | 23.4826 | <=3% and <=base+1pp | FAIL | seam local step |
| `M3c.dy_p50` | -0.8470 | -0.8470 | |dy|<=1.5px and <=base+0.5px | PASS | systematic vertical miscorrespondence (unmodelled pitch) at the seam |
| `M3c.shift_p50` | 67.0463 | 67.0463 | <=base+1.0px | PASS | seam geometric correspondence (parallax/misalignment) |
| `M3c.resid_best_p50` | 8.7225 | 8.7225 | <=1.15xbase+0.5 | PASS | photometric residual AFTER local geometric alignment |
| `M3c.explained_frac` | 0.4753 | 0.4753 | >=base-0.05 | PASS | share of the seam difference explained by the local shift |
| `M4.med_far` | 0.6264 | 0.6264 | <=0.7 px and <=base+0.1 px | PASS | far-field alignment |
| `M4.p90_far` | 0.9290 | 0.9290 | <=1.1x base | PASS | far-field alignment p90 |
| `M2*` | 0.3776 | 0.3776 | |delta|<=1pp | PASS | geometry-only cyan fraction must stay invariant |
| `M5.holes` | 0.0000 | 0.0000 | ==0 | PASS | no uncovered pixels |
| `M5.max_sumdev` | 0.0000 | 0.0000 | <=1e-6 | PASS | weight closure |
| `geom.width` | 3072.0 | 3072.0 | identical | PASS | FOV/size must match |
| `geom.height` | 768.0000 | 768.0000 | identical | PASS | FOV/size must match |


### 已弃用为门槛的诊断项

`M3b.step`、`M3.dE` 仍会输出数值，但**不再参与验收**：±16 px 窗口在两台相机上对应不同的物理点，量的是视差+光度混合，无法区分“缝做坏了”与“两台相机本来就看不同位置”。

| 诊断项 | 值 | 基线 |
|---|---|---|
| `M3b.step(L1)` | 40.9369 | 40.9369 |
| `M3.dE(L1)` | 6.9035 | 7.3922 |
| `M3b.step(L2)` | 40.9369 | 40.9369 |
| `M3.dE(L2)` | 6.9035 | 7.3922 |

### B 类（动目标穿缝）成对判定

`joint=mixed`；`gap_frac` {'new': 0.4321, 'base': 0.4321, 'delta': 0.0, 'verdict': 'same'}，`inband_M1` {'new': 3.3263, 'base': 1.7423, 'delta': 1.5841, 'rel': 0.9092, 'verdict': 'worse'}，`split_px` None。任一单项变好不算改善。
**失败项（L1）**：`M2(L1)`=0.0119（基线 0.0058，要求 <=0.45x base and <=0.12%）；`M1*band(L1)`=0.9166（基线 0.4477，要求 <=0.50x base）；`M6.psnr(L1)`=33.8938（基线 36.9403，要求 >=base+3.0 dB）；`M3a.step`=22.1762（基线 23.4826，要求 <=3% and <=base+1pp）

## 4. 口径说明 / 已知歧义

- **M3 的 P**：真实 run 使用融合图 P=ΣwR；M0 用例 #2 为复现文档 22.2 采用硬接缝 composite（详见 metrics.py 自检）。
- **参考带**：用标定解析几何 θ 场 + 8° softmax 得到 31.15%（3072×768）；文档 29.9% 来自旧畸变 LUT 反解，见 `band.note`。
- **M6 真值**：固定为参考权重（`--ref-weights`，缺省 baseline/geom_v1）选出的 max-weight 相机全景；候选与基线共用，硬缝版不再“自己等于真值”。
- **M4 / M2* / M6.psnr_far 支撑**：用两相机严格 map valid 判定（拒绝 fold-back），不要求第二权重 >0；硬缝下仍有效。
- **M3.onpath / M7**：沿 `seam_paths.npy`（缺省闭式 x_eq）量刀口台阶与局部梯度对比；M7 在 w_min=0.02 参考带内做启发式双影残留，非精确鬼影检测。
- **M3c（缝上几何对应点残差）**：沿每条缝逐行取 ±24 px 核心窗，用 SSD 搜索（±96 px）找到使 a/b 两层**同一物理面片**最相似的位移 s*，再报零位移残差与 s* 残差。`explained_frac=1-resid_best/resid_zero` 高=主因是几何错位，低=主因是光度。**M3a/M3b 的 ±16 px 同 x 窗口看的是两个不同物理点（本场景门/墙处两路相距 ~70 px），故 M3b 已退出验收门槛，只作诊断。**
- **B 类**：`B.gap_frac` 是名义足迹的**缺失率**（=1-覆盖率，越低越好，与历史 `object_crossing.csv` 的 `gap_frac_at_nominal` 同义），`B.inband_M1` 是缝带内双影能量；两者必须同向变好才算改善，`B.split_px` 由 3 m 视差模型给出、与融合策略无关。
- **M4**：med 为全块中位，med_far 为 |d|≤1 px 的远场块中位；本场景近距物体视差大，med 会显著大于 report 的远场数值。
- **M5.support**：采用“第二权重 >1e-3”的重叠支撑率（ramp8 期望 71.9%），而非“任一权重”恒为 100% 的平凡口径。

指标 JSON：`20261209-1230_feather_n32_ab/20261209-1230_feather_n32_ab_metrics.json`
