# 20261208-2240_deltactl_v1 —— 缝处 Δ 的判别性对照实验

回答一个问题：C（`/home/a1/hik-4/output/20261208-221146`，920×920、≈5 fps、暗）上
Δx p50≈28 px 的缝处错位，是①近场视差、②920 域标定假设错误、还是③运动 skew。

**结论见 `20261208-2240_deltactl_v1_report.md` 第 5 行：28 px 是静态近场视差。**

## 文件

| 文件 | 内容 |
|---|---|
| `20261208-2240_deltactl_v1_report.md` | 一句话结论 + E1/E2/E3 三张表 + 对上一轮 delta_v1 的裁决 |
| `20261208-2240_deltactl_v1_delta_table.csv` | 全部逐对数值（experiment,dataset,pair,dx_p50,dx_p95,dy_p50,dy_p95,n_valid） |
| `20261208-2240_deltactl_v1_offset_sweep.png` | 双面板：C 的 offset 扫描 vs A（真值 0）的同一扫描 |
| `20261208-2240_deltactl_v1_static_seam_ghost.png` | 出厂几何的 A 静态全景 x=384 缝，双层鬼影（视差的直接图像证据） |
| `20261208-2240_deltactl_v1_manifest.json` | 参数、数据集、结果、环境 |
| `dlib.py` | 缝条带渲染 + 块匹配 + 聚合（核心） |
| `run_all.py` | `e1` / `e3` 子命令 |
| `e2_stream.py` | E2 流式版（逐帧解码即测，内存 O(1 帧)） |
| `offcross_A.py` | 在 A（真 offset=0）上做同样的 offset 扫描，作为 E3 的对照 |
| `run_row_test.py` | 缝内 |Δ| 随图像行号的趋势（视差按深度分层的辅助检验） |
| `make_deliverables.py` | 由 `/tmp/dc920/out/*.json` 生成 report/csv/png/manifest |

## 复跑

```bash
mkdir -p /tmp/dc920/out
cd /home/a1/hik-4/avm_pipeline/output/20261208-2240_deltactl_v1

# E1：A 静止（1 帧 × 4 对，秒级）
python3 run_all.py e1

# E2：B 真实运动（流式，约 65 s）
python3 e2_stream.py

# E3：C 的 ROI 假设扫描（约 130 s）
python3 run_all.py e3

# E3 对照：在真值 offset=0 的 A 上做同一扫描（约 20 s）
python3 offcross_A.py

# 重新生成交付物
python3 make_deliverables.py
```

脚本默认从 `/tmp/dc920/out/` 读写中间 JSON；`make_deliverables.py` 里的 `RUN` 指向本目录。
若把脚本放到别处，改 `dlib.py` 顶部常量与各脚本的 `sys.path.insert` 即可。

## 方法与参数

- 几何：出厂 1840 域 LUT `avm_pipeline/20261204-2200_alt1n16_v1/camera_{k}/lut.bin`（3072×768 全景，8.5333 px/deg）。
- 条带：4 条缝中心 `x = [384(2|1), 1153(1|0), 1922(0|3), 2689(3|2)]`，各 ±170 px。
- 匹配：56×56 块、步长 76、`TM_CCOEFF_NORMED`、搜索 ±100 px（横）/±56 px（纵）、
  NCC≥0.45、块 std≥6、块与搜索窗有效性≥95%。
- 聚合：每块位取时间中位数 → 跨块位 p50/p95；有效块位 <3 的对记 NaN。
- 视差反演：`Δθ = |Δx|/8.5333`，`d ≈ R·sin45°/tan(Δθ)`，R=0.22568 m（外参 |T|）。

## 三个关键数字

- E1（A，静止、已知正确）：median **|Δx p50| = 28 px**，逐对 11 / 28 / 28 / 68 px。
- E2（B，运动）：静止帧 19.5 px vs 快转帧 21.2 px（n=6），逐帧 |Δ| 与 ω 的 Spearman ρ∈[−0.14, 0.12]。
- E3（C，假设 (b) = 上一轮实际用的域）：22.8 px；offset 扫描的"最小值"在 A（真值 0）上同样出现（9.5 px），故不指示真 ROI。

## 注意事项

- E2 的快转帧只有 6 帧（ω 分布 p90=11.5°/s，10 fps + 6 帧步长），所以 skew 的排除靠"无差别 + 无相关"两点，不靠样本量。
- 数据集 C 的帧均值 7.8–11.4，条带里有效块偏少；`delta_table.csv` 的 `n_valid` 对 E1/E3 是"块位数 × 帧数"，对 E2 是"帧数"（每帧 40 个块位、实际块级样本 3034–3823，见 `/tmp/dc920/out/e2.json` 的 `stats.patch_n`）。
- 不要用出厂 `weight.bin`（>1e-3）当条带掩膜：cam0 的支持域只有全景 x≈1097–2031，cam2 却覆盖 0–3071；本项目一律用 LUT 坐标有效性 `(mx>=0)&(my>=0)`。
