# 05 · 运行时逐相机平滑增益场（PFLD）规格

背景：径向暗角模型（`04-runtime-vignette-spec.md` 的 PVIG）在 audit-1840 上
只把 M1\* 从 4.14 压到 5.78（**变差**），fullres 上更差 —— 说明"径向"
这个先验太窄，压不掉接缝两侧的缓变光度差。本规格把它换成**一般的平滑
二维增益场**：每相机每通道一张 64×64 的低频场，直接以"让重叠带两路
亮度一致"为目标拟合（Brown–Lowe 增益补偿的空间推广）。

## 1. 数学形式（离线）

工作域：线性化后的对数域。对相机 k、通道 c、源像素 (u,v)：

```
un = (u + 0.5) / W_img ,  vn = (v + 0.5) / H_img     # [0,1]
s_k^c(un,vn) = Σ_{p=0..3} Σ_{q=0..3} a_kcpq · Bp(un) · Bq(vn)   # 4×4 双三次基
G_k^c(un,vn) = exp(s_k^c)                          # 线性域乘性增益
I'_k = I_k^linear · G_k^c
```

目标函数（只在**远场 + 两路都严格 valid + 16 px 块视差 ≤1 px**的重叠像素上）：

```
min Σ_{pairs (a,b)} Σ_{pixels} Huber_δ( log I_a^c(p) − log I_b^c(p) − (s_a^c − s_b^c) )²
    + λ_smooth · Σ ‖二阶差分(a_kc·)‖²          # 曲率正则，λ≈1e-3
    + λ_gauge  · (Σ_k a_kc[0,0])²               # 每通道全局电平 gauge
约束：|s_k^c| ≤ 0.25（|G−1| ≤ 28%）、G 在 [0.5, 2.0] 内。
```

- **必须包含全局增益项**（即 4×4 基的常数项），不允许"先定标量增益再
  拟合场"；标量 `gain.json` 只是本模型的 0 阶特例。
- 用 `scipy.sparse.linalg.lsqr`（或 `scipy.optimize.least_squares` +
  Jacobian 稀疏）解；每通道独立、四相机联合（相机对共享 s）。
- 多帧：audit-1840 全部帧 + fullres ROI 抽 20 帧，**分别拟合两套系数**
  并交叉验证（两套都要落盘，`photometric.json` 里注明适用数据集）。

## 2. 文件格式

路径：`<run>/camera_<k>/field.bin`

```
offset  size  field
0       4     magic   "PFLD"
4       4     version u32 = 1
8       2     n_u     u16 = 64
10      2     n_v     u16 = 64
12      2     channels u16 = 3          # B,G,R
14      2     flags   u16               # bit0 = includes_gain（=1：场里已含标量增益）
16      4     src_w   f32               # 拟合时使用的源图宽（索引归一化用）
20      4     src_h   f32
24      4     crc32   u32               # 覆盖 payload + 除 crc 外全部头字段
28      ...   payload float32[3][n_u][n_v]   # 线性域**乘性增益** G（>1 提亮）
```

- payload 索引 `c*(64*64) + iu*64 + iv`，通道顺序 B,G,R；总大小 28 + 49,152 B。
- 采样：连续坐标 `fu = u/src_w*64 − 0.5`、`fv = v/src_h*64 − 0.5`，双线性，
  边界 clamp。
- `flags & 1` 时运行时**不得**再叠加 `gain.json`。

## 3. 运行时要求（`hik-quad_gpu`）

1. `loadFieldTables(lut_root, camera_count)`：读 `camera_k/field.bin`，
   校验 magic/version/维度/crc32/src_w/src_h 与当前相机 ROI 一致
   （不一致报错并拒绝启动，不要静默缩放）。
2. **configure 期**：把每个相机每通道的连续增益场预编译成一张
   `uint8[3][256][256]` 的 `T[c][iv][im]`：`iv` 为 8 位像素值、`im` 为
   **线性增益的 256 级量化**（`m ∈ [0.5, 2.0]` 均分，步长 0.0059），
   `T = srgb_round(clamp(lin_srgb(iv/255) · m, 0, 1))`。
   这样热路径只剩：双线性取 G（fp32，4 次 `__ldg`）→ 量化到 im → 表查
   （im 上下两档 + 插值）。**不要**在热路径做 `pow()`。
3. 应用位置：与现有 gain 表相同的 epilogue（demosaic / bgrToBgrx 之后）。
4. 优先级：`field.bin` 存在 → 用 PFLD（且忽略 `vignette.bin`/`gain.json`
   的叠加）；否则 `vignette.bin` 存在 → PVIG；否则 `gain.json`。
   启动打印实际生效的那一个。
5. 数值：CPU vs GPU `max|Δ| ≤ 1 LSB`；GPU vs 离线 float `render` `≤ 2 LSB`。
6. 性能：3072×768 GPU `stitch_ms` p50 增加 **≤1.5 ms**；`bench_stitch` 输出
   `photometric="field"|"vignette"|"gain"|"none"`。
7. 单测 `tests/test_live_field.cpp`：缺失→回退；crc/尺寸/`src_w` 不符→拒绝；
   合成已知场（`G=1+0.1·un`）在若干采样点与解析值 ≤1 LSB；`includes_gain`
   时只生效一次；恒等场输出与无表逐字节一致。

## 4. 离线渲染同源

`src/render.py` 必须支持 `fields=`，在**线性域**乘 G 再回 sRGB，且
`render(..., fields=)` 与"先把同一张场应用到源帧再 render"结果一致
（max diff 0）。`metrics.py` 不需要改。

## 5. 验收门槛（硬）

- audit-1840：`M1*.band` 与 `M3.b_step_p50` 相对"仅 `gain.json`"改善 ≥20%
  **且** M6 不低于 "仅 gain" 版本。
- fullres ROI：同上 ≥10%（两数据集曝光不同，允许放宽），且不得变差。
- 不达标 → 不推荐默认启用，保留文件供 A/B（与 PVIG 一样如实报告）。
