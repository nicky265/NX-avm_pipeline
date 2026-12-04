# 04 · 运行时逐像素光度表（PVIG）规格

目的：把离线拟合的**逐相机全局增益 + 径向暗角（vignette）**合并成一张
「源像素值 × 归一化半径²」的查表，让 `hik-quad_gpu` 在拼接热路径里以
每像素 4 次查表 + 双线性插值完成校正，不改几何、不改权重、不改渲染路径。

## 1. 为什么是这张表

- 现在的 `gain.json` 只能表达「每相机每通道一个标量」，实测无法压掉
  接缝两侧 16 px 带内的渐晕坡度（M3b 20% → 24%），必须逐像素。
- 暗角模型是**相机像素域**的径向函数 `V_k^c(r) = 1 + a2 r² + a4 r⁴ + a6 r⁶`，
  `r = hypot(u-cx, v-cy) / circle_radius`，与 `mapx/mapy` 同域，
  因此热路径只需要 `(u,v)` 两个整数就能定位，不增加额外缓冲。
- 8 位表 + 双线性插值误差 ≤0.4 LSB，与现有 uint8 `gain.json` 表同量级。

## 2. 文件格式（每相机一个）

路径：`<lut_root>/camera_<k>/vignette.bin`

```
offset  size  field
0       4     magic       "PVIG"
4       4     version     u32 = 1
8       2     n_q         u16 = 256      # 归一化 r^2 的量化级数
10      2     n_v         u16 = 256      # 像素值量化级数
12      2     channels    u16 = 3        # B, G, R
14      2     flags       u16            # bit0 = includes_gain
16      4     cx          f32          # 相机主点（ROI 像素坐标）
20      4     cy          f32
24      4     circle_radius f32
28      4     q_max       f32          # 表覆盖的 q 上限，= 1.0
32      4     reserved    u32 = 0
36      4     crc32       u32          # 覆盖 payload 与除 crc 外全部头字段
40      ...   payload     uint8[3][n_q][n_v]
```

- 全部小端；payload 行主序 `index = c*(n_q*n_v) + iq*n_v + iv`，
  `c = 0/1/2` 对应 **B/G/R**（与 `cv::Mat` BGR 顺序一致）。
- `flags & 1`（includes_gain）= 1 表示表里**已经乘过**该相机的全局增益；
  运行时此时**只查这张表，不再叠加 gain.json**，避免二次校正。
- 文件总大小：40 + 3×256×256 = 196,648 B。

## 3. 表的构造（离线，`avm_build.py photometric`）

对相机 k、通道 c、量化级 `iq ∈ [0, n_q)`、`iv ∈ [0, n_v)`：

```
q   = iq / (n_q - 1) * q_max            # q = r^2
r   = sqrt(q)
V   = clamp(1 + a2 r^2 + a4 r^4 + a6 r^6, 0.35, 3.0)   # 逐通道系数
lin = srgb_to_linear(iv / (n_v - 1))
out = linear_to_srgb(clamp(lin * g_k[c] * V, 0, 1))
T[c][iq][iv] = round(out * 255)
```

`sRGB` 与运行时一致（γ≈2.2 的分段函数或简单幂函数均可，但**必须与
`gain.json` 现在用的那套一致**，即 `srgb_round(linear(v/255))`）。

## 4. 运行时实现要求（`hik-quad_gpu`）

1. **加载期**：`loadVignetteTables(lut_root, camera_count)` 读 8 个文件
   （每相机一个），校验 magic/version/维度/crc32；尺寸不对或 crc 失败 →
   报错并拒绝启动（与 `stitch_validate` 同级严格）。
2. **热路径**：在 demosaic / bgrToBgrx 的 epilogue（与现有 gain 表同一个位置）：

   ```
   dx = u - vg.cx;  dy = v - vg.cy;
   q  = (dx*dx + dy*dy) * vg.inv_circle_radius2;   // clamp 到 [0, q_max]
   fq = q * (n_q - 1);  iq = min(int(fq), n_q - 2); tq = fq - iq;
   fv = v * (n_v - 1) / 255;  ...                 // 双线性：(iq, iv) 四邻域
   out = lerp(lerp(T[c][iq][iv], T[c][iq][iv+1], tv),
              lerp(T[c][iq+1][iv], T[c][iq+1][iv+1], tv), tq);
   ```

   表 196 KB/相机，用 `__ldg` 常驻 L2/L1；**不得**放进 `__constant__`
   （索引发散会串行化）。每相机一次 `cudaMalloc`（configure 期）。
3. **兼容**：`vignette.bin` 不存在 → 退回现在的 3×256 `gain.json` 行为，
   输出与改动前逐字节一致（单测断言 `maxAbsDiff == 0`）。
4. **数值一致性**：CPU 与 GPU 的 `max|Δ| ≤ 1 LSB`；GPU 与离线
   `render` 的 `max|Δ| ≤ 2 LSB`（离线是 float 域）。
5. **性能预算**：3072×768 GPU `stitch_ms` p50 增加 **≤1.5 ms**
   （当前 11.85 ms 基线）。CPU 侧允许更慢，但要在 bench 里报出来。
6. **新增单测** `tests/test_live_vignette.cpp`：
   - 缺失文件 → 恒等路径，与旧输出逐字节一致；
   - 构造一张已知表（例如 `V=1-0.5q`）→ 抽稀采样点与解析值相符；
   - crc/尺寸/magic 损坏 → configure 失败且文案含文件名；
   - `includes_gain=1` 时**不**再叠加 `gain.json`（构造两者都非恒等，
     断言只生效一次）。
7. **bench**：`tools/bench_stitch --lut-root <final run> --backend gpu`
   必须输出 `vignette_active=true/false` 与新增耗时，并落盘 PNG。

## 5. 与接缝/评分的关系

- 离线拼接（`src/render.py` + `metrics.py`）必须使用**同一张表**，
  否则"离线评测好、运行时差"。
- 表只在帧上做光度校正，不改 `mapx/mapy/weight`，所以：
  LUT 哈希不变 → `M2*` 跨版本可比；缝路径可以按需在**校正后的图**上重解。
- 验收：`vignette_active` 版本必须在 M1*/M3band/M6 三个指标上不差于
  `gain-only` 版本，且 M1* 相对 `no-photometric` 改善 ≥30%。
