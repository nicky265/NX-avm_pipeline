# 20261204-1527_ramp4gain_v1 — 四路环视离线评测报告
## 1. 配置
| 项 | 值 |
|---|---|
| run_id | `20261204-1527_ramp4gain_v1` |
| 帧目录 | `/home/a1/hik-4/hik-quad_gpu/data/audit-1840` |
| 帧数 / 模式 | 1 / image |
| 输出尺寸 | 3072 × 768，focal=488.923985 px |
| ROI 来源 | yml_centered |
| M6 真值基准 | `ref: 20261204-1405_geom_v1` (fixed=True) |
| 参考带 | 31.15% (735035 px), ramp=8.0°, w_min=0.05 |

## 2. 指标

| 指标 | run | baseline | delta |
|---|---|---|---|
| M1.mean  (gray, lower=better) | 32.4972 | - | - |
| M1.p90 | 114.8687 | - | - |
| M1*.pano | 1.1056 | - | - |
| M1*.band (fixed ref band) | 3.5412 | - | - |
| M2.frac  (frac of panorama) | 0.0432 | - | - |
| M2*.frac (weight-invariant) | 0.3127 | - | - |
| M3a.step p50 (%) | 9.1070 | - | - |
| M3a.dE2000 p50 | 3.7393 | - | - |
| M3b.step p50 (%) | 27.0578 | - | - |
| M3b.dE2000 p50 | 8.0381 | - | - |
| M3.onpath.step p50 | 1.2280 | - | - |
| M3.onpath.step p95 | 6.3910 | - | - |
| M3.onpath.frac>30 | 0.0003 | - | - |
| M3.onpath.grad_ratio p95 | 2.6029 | - | - |
| M3.onpath.abrupt frac | 0.0299 | - | - |
| M4.med (px) | 6.0361 | - | - |
| M4.med_far (px) | 0.6074 | - | - |
| M4.p90_far (px) | 0.9706 | - | - |
| M4.n_blocks | 297.0000 | - | - |
| M5.holes | 0.0000 | - | - |
| M5.band25 | 0.0576 | - | - |
| M5.band05 | 0.1546 | - | - |
| M5.support (overlap) | 0.3669 | - | - |
| M6.psnr (dB, higher=better) | 26.8232 | - | - |
| M6.ssim | 0.9691 | - | - |
| M6.psnr_far (dB) | 36.2548 | - | - |
| M7.residual p95 | 16.5165 | - | - |
| M7.residual mean | 3.0375 | - | - |
| M7.ghost ratio (x) | 1.5811 | - | - |

flags: `M7_double_edge_hint`

## 3. 结论 / 验收

未提供 baseline，仅做结构性自检：pass=**True**，failed=[]。

## 4. 口径说明 / 已知歧义

- **M3 的 P**：真实 run 使用融合图 P=ΣwR；M0 用例 #2 为复现文档 22.2 采用硬接缝 composite（详见 metrics.py 自检）。
- **参考带**：用标定解析几何 θ 场 + 8° softmax 得到 31.15%（3072×768）；文档 29.9% 来自旧畸变 LUT 反解，见 `band.note`。
- **M6 真值**：固定为参考权重（`--ref-weights`，缺省 baseline/geom_v1）选出的 max-weight 相机全景；候选与基线共用，硬缝版不再“自己等于真值”。
- **M4 / M2* / M6.psnr_far 支撑**：用两相机严格 map valid 判定（拒绝 fold-back），不要求第二权重 >0；硬缝下仍有效。
- **M3.onpath / M7**：沿 `seam_paths.npy`（缺省闭式 x_eq）量刀口台阶与局部梯度对比；M7 在 w_min=0.02 参考带内做启发式双影残留，非精确鬼影检测。
- **M4**：med 为全块中位，med_far 为 |d|≤1 px 的远场块中位；本场景近距物体视差大，med 会显著大于 report 的远场数值。
- **M5.support**：采用“第二权重 >1e-3”的重叠支撑率（ramp8 期望 71.9%），而非“任一权重”恒为 100% 的平凡口径。

指标 JSON：`20261204-1527_ramp4gain_v1/20261204-1527_ramp4gain_v1_metrics.json`
