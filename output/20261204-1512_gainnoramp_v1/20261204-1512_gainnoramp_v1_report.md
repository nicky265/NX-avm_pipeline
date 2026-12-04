# 光度增益 + 融合带宽 run 报告

run: `20261204-1512_gain_v1`（几何=geom_v1，ramp=8°，+gain.json）
对照: `20261204-1512_gainnoramp_v1`（几何=geom_v1，ramp=8°，+gain.json；推荐 ramp 回落 8° 时与 gain_v1 同配置，manifest 已注明）

## 1. 增益估计（§2.b）

- 估计器：`src/gain.estimate_gain`，ramp8 权重带、`w_min=0.02`，只用远场 32px 块（|d_block|≤1 px，块视差由本目录 `gain_est.py` 的 32/16 相位相关场给出）
- 输入：`hik-quad_gpu/data/audit-1840/cam{0..3}.png`（1840×1840 BGR，静态，exposure 15000 us，gain_db 10.016，skew 37.655 ms）
- 输入哈希（sha256，逐文件）:
  - cam0 `97388e1aefe1372185e91afa1391b8894735cbf24af6a1f43752da0841820a03`
  - cam1 `e2a569da1320ace550908469c271fed347ec0b271cd0a4fe86e0cafd0c8eefcd`
  - cam2 `e8bf1e082823a31da17ef89b53ea7d3a28cecc46ba5935fd6d655d59bcdef827`
  - cam3 `6336268cb90ad862e615463b79d36434eb6d0cfe680e67ae1d34c52195db120d`
  - 栈哈希 `589145b3aaaccfc6c610b428623fce9477aacc27efb2c93ff5596b1168883b85`
  - 全幅回放集 `replay/fullres_frames`（仅评测用，shas 见 manifest `inputs`）栈哈希 `f6c675ab21720affdffdd8285943e730271bca62325013d6e49ce1288b02dbc9`
- 四对 log 比（luma，参考 cam0，: i 是左相机）：
  - (0,1) +0.12219, MAD 0.3066, n=188124
  - (1,2) −0.22357, MAD 0.2011, n= 76935
  - (2,3)  0.00000, MAD 0.2181, n=187784（10.7% 像素 8bit 完全相等 → 中位数恰 0）
  - (3,0) +0.03758, MAD 0.3682, n=108717
- 环闭合：luma 0.06380；BGR 0.05569 / 0.05073 / 0.07048 → **ε = 0.07048** → status **degraded**（0.05<ε≤0.12），按 gate 允许写盘（ε>0.12 才拒绝）。四对 MAD 均 ≫0.06：带内 log 比并非常数（暗角/近场），LS 只得到折中值，这是本轮最关键的估计质量限制。
- 逐相机 response（luma）：1.02979 / 1.17517 / 0.96282 / 0.97107；cond 7.95
- 逐通道：raw chroma 仅 cam1 超 0.02 门（B 1.04462、R 0.977996 → 保留），其余 |c−1|<0.02 取 1；色度夹 [0.9,1.1] 生效
- **实际写入/施加的 gain（BGR，linear sRGB，median=1）**：
  - camera_0 [0.970649, 0.970649, 0.970649]
  - camera_1 [0.814242, 0.850574, 0.869711]
  - camera_2 [1.038172, 1.038172, 1.038172]
  - camera_3 [1.029351, 1.029351, 1.029351]
  - g_max=1.0382 < 1.10，未触发过曝整体除 g_max
- 约定说明（重要）：`src/gain.py` 返回的是 **response** `g`（相机 c 相对 cam0 的亮度响应，合成实验已验证：把 cam1 调亮 1.2× 返回 1.2），而 `src/render.py` 的 LUT 是**乘性**施加。所以物理上有效的校正值是 `1/g`。本 run 的 `gain.json` 存的是 `1/g`（逐通道校正 + 中位归一），raw response 保留在 `gain.json.diagnostics` 与 manifest.gain 中。公共库/规范此处不一致，按约束未改 `src/`。
- 本 run 同时放 `gain.json`（根，`src/metrics.py` 读这个）与 `camera_k/gain.json`（同值，runtime 用）。

## 2. ramp 扫描（gain 已施加）

fullres 回放（§4 主评测集，baseline = σ35 `Calibration/2027-12-4_1_1840`）：

| ramp | M1.mean | M1.p90 | M1*.band | M2.frac | M3a | M3b | M5.band25 | M5.support | M6.psnr |
|---|---|---|---|---|---|---|---|---|---|
| 基线 σ35 | 14.137 | 32.103 | 3.790 | 0.11030 | 5.41 | 15.93 | 0.5000 | 0.901 | 30.48 |
| no gain (ramp8) | 10.120 | 27.454 | 1.626 | 0.02836 | 7.76 | 20.81 | 0.1153 | 0.777 | 35.89 |
| 4 | 10.029 | 30.442 | 0.877 | 0.01472 | 11.24 | 26.03 | 0.0576 | 0.367 | 39.04 |
| 6 | 10.477 | 30.483 | 1.335 | 0.02330 | 10.40 | 25.71 | 0.0864 | 0.562 | 36.95 |
| **8** | 10.639 | 28.000 | 1.737 | 0.02890 | 9.28 | 24.44 | 0.1153 | 0.777 | 35.50 |
| 12 | 11.055 | 25.989 | 2.337 | 0.04080 | 8.06 | 21.83 | 0.1732 | 0.986 | 33.64 |
| 16 | 12.380 | 29.021 | 2.732 | 0.06770 | 7.43 | 21.54 | 0.2315 | 0.991 | 32.55 |

audit-1840 亮场集（同一 run，σ35 在同集的参考值也列出）：

| ramp | M1.mean | M1.p90 | M1*.band | M2.frac | M3a | M3b | M5.band25 | M5.support | M6.psnr |
|---|---|---|---|---|---|---|---|---|---|
| σ35 | 35.436 | 80.94 | 9.114 | 0.3820 | 3.62 | 22.83 | 0.5000 | 0.901 | 23.30 |
| no gain (ramp8) | 25.477 | 62.43 | 4.140 | 0.07817 | 7.97 | 27.44 | 0.1153 | 0.777 | 27.86 |
| 4 | 32.497 | 114.87 | 3.541 | 0.04324 | 9.11 | 27.06 | 0.0576 | 0.367 | 27.01 |
| 6 | 30.005 | 94.93 | 4.938 | 0.06230 | 8.17 | 28.17 | 0.0864 | 0.562 | 25.56 |
| **8** | 28.908 | 85.19 | 6.074 | 0.08529 | 7.44 | 28.08 | 0.1153 | 0.777 | 24.62 |
| 12 | 29.451 | 75.43 | 7.696 | 0.15180 | 7.11 | 28.53 | 0.1732 | 0.986 | 23.46 |
| 16 | 31.509 | 74.89 | 8.734 | 0.24730 | 7.00 | 29.83 | 0.2315 | 0.991 | 22.77 |

**推荐 ramp = 8°**（§2.a 回落）。理由：4/6/8 三个候选全部不满足 `M3a≤3% ∧ M3b≤3%`（最好也只有 9.3%/24.4%），规则要求此时回到 8°；且 8° 在三个候选中 M3b 最低、M1*.band(1.737) 仍 ≤50%×基线(1.895)、M1.p90(28.0) ≤1.5×基线(48.2)。4° 的 M1*/M2/band25 更小但会牺牲 support（0.367）且 M3a 最差。

## 3. 产物

- run 目录：`/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1/`（camera_k/{intrinsics,extrinsics,lut.bin,weight.bin,gain.json} + gain.json + manifest.json + README.md + metrics.json + `20261204-1512_gain_v1_audit1840.json` + gain_final*.json + sweep_results.json），`pack.verify_manifest` 通过
- 对照：`/home/a1/hik-4/avm_pipeline/20261204-1512_gainnoramp_v1/`
- manifest 关键字段：`gain.status=degraded`、`gain.closure_residual=0.07048`、`gain.applied_gain_bgr_linear`、`gain.response_*`、`gain.convention_note`、`inputs.frames_sha256`、`inputs.fullres_frames_sha256`、`ramp_selection`（含整套扫描表）
- 可视化：`avm_pipeline/output/20261204-1512_gain_v1/`
  - 4 条接缝：`*_seam{0..3}_{03,32,21,10}_ABC_{audit1840,fullres}.png`（1440×768，A|B|C，列标尺 + 接缝折线 + 列范围）
  - 全图：`*_pano_{A,B,C}_{audit1840,fullres}.png` 与三行对比 `*_pano_ABC_*.png`
  - A=geom_v1 ramp8 无增益；B=+gain（ramp8）；C=+gain+推荐 ramp（=8°，因此 C≡B）

## 4. §4 门槛（run `20261204-1512_gain_v1`，metrics.json 的 verdicts，fullres 集 vs σ35 基线）

通过：
- M3.dE 0.989 ≤3.0
- M2 0.0289 ≤0.45×0.1103=0.0496 且 ≤0.12
- M1*.band 1.737 ≤0.50×3.790=1.895
- M6.psnr 35.50 ≥30.48+3=33.48
- M5.band25 0.1153 ≤0.12
- M1.mean 10.639 ≤1.6×14.137=22.62
- M1.p90 28.00 ≤1.5×32.103=48.15
- M5.holes 0、max_sumdev 2.98e-8 ≤1e-6、几何 3072×768 与基线一致、权重和误差 ~3e-8

未通过：
- **M3b 24.44%**（基线 15.93%，improvement = −53.4%）
- **M3a 9.28%**（基线 5.41%，且比基线差 >1pp）
- M4.med_far 0.853（>0.7 且 >基线+0.1）、M4.p90_far 0.953（>1.1×0.786=0.864）
- L2：M6.psnr/L2、M2/L2、M1*band/L2、M5.band25/L2

## 5. 为什么 M3b 仍 >3%（实测归因）

M3b 在 seam 两侧 ±k（k=103–111 px）各取 16px 窗，实际比较的是两台相机看到的**不同场景位置**。逐 seam 实测（fullres，gain 施加后）：
- seam (0,3)：+8.15%（|14.36|），k=111；cam a 窗内场景自身台阶 −17.8%，cam b +30.7%
- seam (3,2)：+13.41%（|33.84|），k=106；cam a −30.2%，cam b +31.1%
- seam (2,1)：−43.52%（|43.52|），k=103；cam a −40.3%，cam b −18.3%
- seam (1,0)：+8.79%（|9.23|），k=108；cam a −22.4%，cam b +20.4%

即窗口内的**场景内容梯度 18–41%** 远大于光度台阶；同时边带内 log 比 MAD 0.20–0.37，单一 per-camera 标量无法拟合（暗角），施加后：(2,1) 从 −32.5%→−43.5%、(1,0) 从 +2.4%→+8.8%，整体 M3b 从 20.81% 恶化到 24.44%（audit 集 27.44%→28.08%）。近缝 ±2..14px 台阶本来就接近 0（仅 seam (2,1) 有 −14.9%，是已知 cam2/cam1 双曝光/鬼影），说明融合本身是平滑的，M3b 的大值主要来自窗口位置与场景，而不是未补偿的曝光。
另：gain 让 audit 集部分饱和像素脱离 ≥250，进入 M1 统计（n 592,841→643,360），M1.mean 25.5→28.9 有一部分是指标口径变化。

**结论：M3b 改善幅度为负**（fullres 20.815→24.444，+17.4% 恶化；audit 27.443→28.084，+2.3% 恶化）。全局 per-camera 增益不是压 M3b 的有效手段。要真正降 M3b 需要：① 逐像素/分带 shading（暗角）校正，② 按 seam 分段的 gain，③ 先修 cam2/cam1 双曝光；或者把 M3b 的窗口从 ±100px 改到近缝（±14px）并做场景梯度归一。

## 6. 复现

```
cd /home/a1/hik-4/avm_pipeline
python3 output/gain-builder/finalize_gain.py      # 估增益 -> gain_final.json
python3 output/gain-builder/sweep.py              # ramp 扫描 -> sweep_results.json
python3 output/gain-builder/publish2.py           # 打包两个 run + 评测
python3 output/gain-builder/figs.py --run-id 20261204-1512_gain_v1 --ramp 8 \
  --gain output/gain-builder/gain_final.json --outdir output/20261204-1512_gain_v1 --tag 'gain v1'
python3 tools/avm_eval.py --run 20261204-1512_gain_v1 --baseline Calibration/2027-12-4_1_1840 \
  --frames ../hik-quad_gpu/data/replay/fullres_frames --out output
```
