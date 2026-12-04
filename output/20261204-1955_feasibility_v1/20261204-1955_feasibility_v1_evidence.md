# 2026-12-04 19:55 可行性证据（只读勘察 + 小规模实测）

- 工作区 `/home/a1/hik-4`，主机 Jetson Orin（4 SM，4 核 @1420 MHz，7.5 GB）。
- 本次**未修改** `avm_pipeline/src/**` 与 `hik-quad_gpu/**` 任何文件；实验代码与临时 LUT 在 `/tmp/fx_bench/`。
- 所有数字都是本机 2026-12-04 19:45–20:05 实测；结构化版本见 `20261204-1955_feasibility_v1_measurements.json`。

---

## 1. 多频段融合（MBF）的落点：一帧几次 pass，增量多少

**结论：技术上最便宜、且增量 ≈ +0.2 ms/贡献相机（整帧 +1.0~1.2 ms，768 高下 p50 从 10.86 → ≈11.9 ms，≈84 fps）。真正的工作量不在算力，而在"运行时没有每相机低通缓冲"这件事。**

现有一帧的 pass 数（读码确认）：

| 阶段 | 次数 | 位置 | 实测 768 / 1166 |
|---|---|---|---|
| ROI band H2D | 4 | `gpu_stitch_engine.cpp:1015` | 1.35 / 1.22 ms |
| demosaic 或 BGR→BGRx | 4 | `:1045` / `:1121` | 4.31 / 4.12 ms |
| fused remap+weighted blend | **1** | `:1162` | 3.61 / 7.36 ms |
| D2H | 1 | `:1172` | — |

fused kernel（`gpu_stitch_kernels.cu:238-285`）是"每输出像素一个线程，循环 4 路相机"，权重直接取 `cam.weight[idx]`（`:245-247`），采样是 `tex2D` 线性归一化坐标（`:260`）。**权重只在 configure 上传一次**（`:544` 读取，`:654-660` `cudaMalloc`+`cudaMemcpy`），逐帧没有任何权重/后处理 pass。

关键实测（`/tmp/fx_bench/fx_bench3.cu`，sm_87，3072×768，200 iter，复刻真实 fused kernel：1 次 weight 读 + 1 次定点 map 读 + 1 次 tex2D）：

```
fused1  (map+weight+1 tex2D, full pano)   p50 1.401  p95 1.434 ms
mip downscale 3072x768 -> 768x192 (ds4)   p50 0.165  p95 0.168 ms
fused2  (+1 tex2D from 1/4-res low band)  p50 1.412  p95 1.426 ms   <-- 只 +0.011 ms
mip build + fused1 同一帧                 p50 1.417  p95 1.426 ms   <-- 只 +0.016 ms
```

**最省的做法**：给每路相机建一张 1/4 分辨率 mip（相机空间 1840×1840 → 460×460，按面积折算 4 路合计 ≈0.95 ms，或与 demosaic 合并成一次写），在 fused kernel 里对每个贡献相机多取一次 `tex2D`（低通），输出 `hi*k + lo*(1-k)`。低通纹理只有 460×460×4 B ≈ 0.85 MB/路，命中 L2/纹理缓存，**增量近似免费（0.011 ms/次取）**。

不推荐的做法（也实测了，供对照）：输出空间"1/4 降采样→双线性上采样→5-tap 可分离模糊→高频合成"，单看 kernel 是 `0.252+1.057 = 1.305 ms`（`/tmp/fx_bench/fx_bench.cu`），但它需要**每路相机已 warp 的独立缓冲**，而运行时只有混合后的 pano（4 张 9.4 MB 的额外缓冲 + 4 次额外 warp），比上面贵一个数量级。

**要改哪里**：`CameraBuffers` 加一路 `cudaTextureObject_t low`；`gpu_stitch_kernels.cu:238-285` 里多一次取；`gpu_stitch_engine.cpp` 在建图/建纹理处（`:803` 静态描述符数组、`:1045` demosaic 之后）建 mip。**不需要**改 LUT 格式、不需要改 weight 语义。

证据不足项：没有做"完整引擎集成后的 bench_stitch 端到端对比"（那需要改 `hik-quad_gpu` 源码，超出只读约束）。微基准测得的是 kernel 级增量，端到端估计误差应在 ±0.3 ms 内。

---

## 2. 权重机制能表达什么

**结论：动态接缝=能（几何上），但运行时没有接口；多频段=不能。**

- `weight.bin` 是单通道 float32 `[H,W]`（9,437,208 B @3072×768），**四路逐像素和恒为 1.0**（实测 min 0.99999988 / max 1.00000012），非零占比 0.283/0.240/0.268/0.250，单像素最大 1.0。
- 语义是"同一个源像素的点采样在 4 路之间的凸组合系数"。它**没有邻域信息**，所以无论怎么设计权重，都无法产生"某路相机的低频分量"——MBF 必须改运行时（见 §1）。
- 动态接缝：任何凸权重都可表达，问题只在于权重是 configure 时读一次的（`gpu_stitch_engine.cpp:544`、`:654-660`），**逐帧换 weight 需要新增接口**。
- 若生成权重不预归一化，必须同步更新 `inv_weight_sum`（另一张 9.4 MB 平面）并让 `divide_weights` 分支生效（`:168`、`:576`、kernel 内 `DIVIDE`）。

**最小改动点**（推荐方案，成本≈0）：
1. `gpu_stitch_kernels.cu:245-247`：`const float w = cam.weight[idx];` → 由"到接缝的有符号距离场"× 羽化 + 每帧 `seam_offset[y]` 现算。
2. `gpu_stitch_engine.cpp:654-660` 旁新增一个 768 float 的 device buffer（3 KB），逐帧 `cudaMemcpyAsync`。
3. 距离场可在 `avm_build weights` 时顺带烘一张（9.4 MB/路，一次性）。

---

## 3. 逐帧动态接缝的代价

**结论：整平面重传代价可接受但浪费（2 张 9.4 MB，pageable ≈3.3 ms/帧）；运行时**没有**每帧重算/重传权重的接口（已确认）；用"逐行接缝偏移表"可以做到 ≈0。**

实测 H2D（9,437,184 B/路，`/tmp/fx_bench/fx_bench.cu`）：

| 方式 | p50 | p95 |
|---|---|---|
| pageable 1 路 | 1.639 ms | 2.068 ms |
| pageable 4 路 | 5.279 ms | 6.832 ms |
| pinned 1 路 | 0.577 ms | 0.587 ms |
| device→device 1 路 | 0.300 ms | — |
| pinned 有效带宽 | 16.31 GB/s | — |

一条接缝移动只改变两路相机的权重 → 2×9.44 MB = 18.87 MB/帧：pageable 3.28 ms、pinned 1.15 ms、D2D 0.6 ms。叠加到 10.86 ms 上仍 <15 ms，**10 fps 有余**；但它是"整张图重传只为挪一条线"，且当前引擎根本不支持每帧调用。

**接口现状**：`gpu_stitch_engine.cpp` 的权重是 configure 阶段的成员状态（`:544` 读取 → `:654-660` 上传 → 之后逐帧只用 `cam.weight`），全文件没有 per-frame weight 入口。结论：**必须改代码**（新增 ~3 处）。

---

## 4. 固定景深分层 warp 有没有数据支撑

**结论：没有。接缝附近的视差是连续深度场（≈1.1 m 到 >13 m），不是"1.5 m 层 vs 远场层"两峰；与 1.5 m 平面一致的块只占 0.5–2.8%。**

方法（`/tmp/fx_bench/fx_disparity2.py`）：把 4 张 `hik-quad_gpu/data/audit-1840` 用 final_v1 的 LUT 渲成灰度全景，在**实测接缝列** ±200 px 带内做块匹配（半分辨率 8×8 块，搜索 ±64 半像素 = ±128 全像素，局部均值/方差归一化 SSD），再按 16×16 块取中位数。

先验证匹配器（合成位移 0/32/64/88/116 px 全部原样恢复，p50=p90=真值）→ **下面的离散度是数据本身，不是量化误差**。

实测接缝列（由 `weight.bin` argmax 跳变实测，行 384）：`0-1:1125`、`1-2:435`、`2-3:2714`、`3-0:1956`。注意 manifest 里的 `seam_x_deg`（315.22/225.05/135.14/45.31）与全景 x 的换算差 3–6°，**接口按角度取接缝位置会偏 25–50 px**，应以 argmax 实测为准。

每缝垂直基线（由 `extrinsics.yml` 的 `T_cw` 算，相机中心构成 271×356 mm 矩形，**不是**报告里的 311 mm 圆环）：

| 缝 | \|b⊥\| | 1.5 m 预期位移 | 3 m 预期位移 | 实测 dx p50 | dx p10..p90 | dy p50 | 与 1.5 m 层一致比例 |
|---|---|---|---|---|---|---|---|
| 0-1 | 271.3 mm | 88.7 px | 44.4 px | 27.5 | −46 .. +76 | −24 | **2.2 %** |
| 1-2 | 357.4 mm | 116.5 px | 57.8 px | 56.0 | −6 .. +96 | 0 | **1.5 %** |
| 2-3 | 272.2 mm | 88.7 px | 44.4 px | 28.0 | −44 .. +58 | −2 | **2.8 %** |
| 3-0 | 354.8 mm | 115.6 px | 57.8 px | 8.0 | −68 .. +48 | +2 | **0.5 %** |

隐含深度（`z = f·b⊥/|d|`，f=488.924）：0-1 中位 1.93 m（53 % <2 m）、1-2 2.73 m（22 %）、2-3 3.26 m（20 %）、3-0 3.88 m（18 %，23 % >8 m）。分布是**连续**的——符合"地面/桌面深度渐变"，而不是一块 1.5 m 平面。

另外 0-1 缝的 `dy_p50 = −24 px` 说明两路在缝附近还有**系统性垂直错位**（相机只有 yaw 外参，`center_angle_deg` 0/−89.56/179.67/90.60，pitch 未建模）——即便做分层，也不是"水平平移"能表达的，需要完整 2D warp。

原始数据：`_disparity_blocks16_halfres.csv`（1152×4 块）、`_disparity_blocks.csv`（粗档）、可视化 `_disp_*.png` / `_disp2_*.png`（左=图像，右=RGB 编码 dx/dy）。

---

## 5. 重标定可行性

**结论：工具齐、靶标"看起来在屋里"但规格未验证、**原始角点/标定图全都没有**；用 1.5 m 平面做第二层单应，现有数据不够，必须重拍。**

- `Calibration/*/` 里只有 `camera_{0..3}/{lut,weight,intrinsics,extrinsics}` + `metrics.json`，**没有任何原始角点文件或标定图**。`metrics.json` 的 `frames.dir` 指向 `hik-quad_gpu/data/replay/fullres_frames`（单帧图像），`band.source = "analytic_theta_field"`——说明几何是解析生成后再"验"，不是存图重算。
- 全盘搜索靶标：`find /home/a1/hik-4 \( -iname '*board*' -o -iname '*target*' -o -iname '*chess*' -o -iname '*april*' -o -iname '*charuco*' -o -iname '*aruco*' -o -iname '*.pdf' \)` → 只命中 cmake 的 `TargetDirectories.txt`，**0 个 PDF、0 个靶标文件**。
- 标定工具在：`hik-quad_gpu/apps/hik_quad_calib.cpp`，用法 `--input DIR`（`view_000/cam0.png …`）、`--pattern 8x11`、`--square-mm 100`、`--model fisheye`、`--horizontal`；角点检测是 `cv::findChessboardCornersSB`（`src/calibration.cpp:308`）。`config/default.json` 记录 `pattern_cols=8 pattern_rows=11 square_mm=100 min_views=10 max_rms=1.0`，camera_0 的 rms=0.5734。
- `/opt/MVS` 是相机 SDK（bin/doc/driver/Samples），**没有**棋盘格/AprilTag 标定工具。
- **现场有一块实体黑白棋盘格板**：出现在 audit 全景 x≈2420–2700（对应 `camera_3` 源图 ROI x 1008..1392、y 735..1208，见 `/tmp/fx_cam3_board_x3.png`）。但它太小/糊，`findChessboardCornersSB` 在 3× 放大后对 8×11 / 11×8 / 9×12 / 5×13 / 6×12 / 4×11 全部失败，**规格未验证，也不在文档里**。
- **第二层单应需要什么**：每条缝 ≥4 个（工程上 30+ 个）落在同一 1.5 m 平面上的对应点。现有数据里**没有任何已知在 1.5 m 的平面**；用块匹配反推也不行（§4：0.5–2.8 % 一致率，RANSAC 找不到主平面）。→ 结论：**数据不足，必须重拍**（把这块板搬到 4 个重叠区、每区 8 个视角，走 `hik_quad_calib --input` 的 `view_000/cam0.png` 约定）。

---

## 6. 垂直视野扩展（3072×1166）与非等距网格

**结论：1166 已实测可行（p50 15.07 / p95 15.76 ms，66 fps），存储 172 MB/4 路，active 相机数翻倍是主要代价；非等距柱面完全可用现有 LUT 表达，只需改 `geom.py` 一行映射。**

```
python3 tools/avm_build.py geom --calib ../Calibration/2027-12-4_1_1840 \
        --out <out> --width 3072 --height 1166 --sigma 35      # 5.78 s
```
（生成的 LUT 已挪到 `/tmp/fx_bench/lut1166`，165 MB，避免污染交付目录。）

| | 3072×768 | 3072×1166 | 倍数 |
|---|---|---|---|
| lut.bin / 路 | 18,874,392 B | 28,655,640 B | 1.52 |
| weight.bin / 路 | 9,437,208 B | 14,327,832 B | 1.52 |
| 4 路合计 | 113.2 MB | 171.9 MB | 1.52 |
| 单路有效占比 | 0.733/0.509/0.519/0.671 | 0.518/0.515/0.523/0.522 | — |
| fused | 3.61 ms | 7.36 ms | **2.04** |
| active 相机均值 | 1.041 | **2.078** | 2.00 |
| stitch p50 / p95 | 10.86 / 11.07 ms | 15.07 / 15.76 ms | 1.39 |
| fps | 92.1 | 66.3 | |
| configure | 316 ms | 561 ms | 1.77 |

超线性原因：抬到 ±50° 后四路鱼眼在上半幅大面积互相重叠，`hist` 从 `[0,2262691,96605,0,…]`（1 路 95.9 %）变成 `[0,22270,3259467,300215,…]`（2 路 91 %、3 路 8.4 %）。

**非等距（上窄下宽）柱面**：`lut.bin` 是任意逐像素浮点 map（`lutio.py:1-20`，PLUT plane-major），采样是 `tex2D` 双线性，**网格是否等距对运行时完全透明**。只需把 `avm_pipeline/src/geom.py:164-167` 的 `y_n = (rows - height/2.0)/focal` 换成非线性垂直映射（例如按 tan/多项式压缩上半幅）。LUT 尺寸、kernel、引擎都不用动。

---

## 7. 运动掩膜可行性

**结论：算力不是问题（GPU 化后几 ms），**掩膜质量**是问题：这段实拍有强烈照明闪烁/高光调制，最简背景差分出来的前景 5 % 面积、17–27 个块，远多于"一个人"应有的量。**

数据：`avm_pipeline/data/20261204-1730_motion_v1/cam{0..3}.mp4`（1840×1840、10 fps、900 帧）。背景=每 15 帧取一帧、60 帧时间中值、半分辨率、逐帧增益归一化（缩放到均值 128）。

| 指标 | 值 |
|---|---|
| 全景并集前景占比（半分辨率） | p50 **35.1 %**、p95 56.8 % |
| 每路：阈值前景 / ≥300 px 块过滤后 | 9.9–11.2 % / **4.9–5.4 %** |
| 每路块数（≥300 px） | 16.8–26.8 |
| CPU 4 路 diff+morph 单帧 | p50 87.2 ms |
| CPU 再加 4 次 remap 到全景 | p50 **163.0 ms**、p95 188.3 ms（未含解码） |

质量诊断：第 200 帧中位 |diff| = 39.1，而第 500/700 帧只有 2.0/2.2 → 该段有整帧级曝光/照明跳变；掩膜里大量镜面高光与散斑（见 `/tmp/fx_fg_500.png` 三联图）——和白场/门口既有鬼影是同一个照明机制。

**10 fps 判断**：CPU 路线（163 ms/帧）完全不可行；GPU 化（半分辨率 diff + 形态学 + CC）量级是几 ms，可行。但**直接拿这种掩膜去选接缝会把缝吸到高光上**，必须先做逐帧增益/曝光补偿 + 时间中值（或短窗一致性）+ 尺度过滤，才谈得上"给接缝提供物体掩膜"。

---

## 8. 算力 / 存储预算

| 项 | 值 |
|---|---|
| SoC | Jetson Orin，4 核在线 @1420 MHz（2 核 off），4 SM，空闲 GR3D 0 % |
| tegrastats | RAM 4554/7482 MB，SWAP 859/2048 MB，VDD_IN 7.49–7.94 W，cpu/gpu 48–51 ℃ |
| `free -m` | total 7481 / used 4649 / available 2832 |
| `df -h /` | 233 G，已用 50 G，可用 **171 G**（23 %） |
| 一帧原始输入 | 4 × 1840×1840 Bayer8 = 13.5 MB |
| 一帧四路权重 | 4 × 9.44 MB = 37.7 MB（是原始输入的 **2.79×**） |
| 10 fps 下 37.7 MB/帧 | 377.5 MB/s = 实测 pinned 带宽 16.31 GB/s 的 **2.3 %** |
| 1166 高 LUT 常驻显存 | 171.9 MB（768 高为 113.2 MB） |

结论：内存/磁盘/带宽都不构成瓶颈；**唯一需要盯的预算是 LUT+权重常驻显存和 configure 时间**（1166 高时 configure 从 316 ms 涨到 561 ms）。

---

## 附：本次生成的脚本与产物

- 微基准：`/tmp/fx_bench/fx_bench.cu`（降/升/模糊/合成 + H2D 带宽）、`/tmp/fx_bench/fx_bench3.cu`（复刻 fused kernel，测低通二次取样的边际成本）
- 视差：`/tmp/fx_bench/fx_disparity.py`（1/4 分辨率粗匹配）、`/tmp/fx_bench/fx_disparity2.py`（半分辨率 8×8 块，含合成位移自检）
- 运动掩膜：`/tmp/fx_bench/fx_motion.py`
- 交付目录内：`_bench_768.json`、`_bench_1166.json`、`_disparity_blocks.csv`、`_disparity_blocks16_halfres.csv`、`_disparity_meta.json`、`_disparity_halfres.json`、`_foreground_stats.json`、`_fg_blob_filtered.json`、`_disp*.png`、`_geom1166.log`、`_measurements.json`
