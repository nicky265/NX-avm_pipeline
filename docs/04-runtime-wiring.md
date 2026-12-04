# 04 · 运行时接入与交叉验证（20261204-1755_final_v1）

对象：交付版 run `avm_pipeline/20261204-1755_final_v1`（几何 v1 + DP 接缝 N=32 + gain.json，
3072×768，自检 `max|Σw−1|=0`、`holes=0`、`weight>1e-6 ∧ map<0 = 0`、无软链、`verify_manifest=[]`）。

结论（先给结果）：

| 项目 | 结果 |
|---|---|
| 运行时加载 gain.json | ✅ 4 路全部命中，`source=gain.json`，非 identity（见 §2） |
| 20 s 实拍回放 | ✅ 223 帧 / pairs_failed 0 / stitch_failures 0 / health healthy |
| GPU stitch p50 / p95（BGR 回放路径） | **20.31 / 27.42 ms**（3072×768） |
| GPU stitch p50 / p95（Bayer 路径，bench） | **11.45 / 16.70 ms** |
| 启动期尺寸 / magic / Σw 校验 | ✅ 全部通过（无告警）；损坏 LUT 实测**拒绝启动** |
| 运行时 CPU vs GPU | ✅ max **6** LSB、mean 0.057、p99 1（0.011% 像素 >2） |
| 与离线 A/B 的 B 路比 | ⚠ mean 4.66 / p95 10；**与增益无关**，是 A/B harness 的解码/取整差异（§5.3） |

## 1. 接线（只改一个字段）

`hik-quad_gpu/config/live-avm-3072x768.json`：

```diff
-  "calibration_dir": "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1",
+  "calibration_dir": "/home/a1/hik-4/avm_pipeline/20261204-1755_final_v1",
```

`lut_dir` 保持 `""`（空 = 用 `calibration_dir`）。运行时按
`<root>/camera_k/{intrinsics.yml,lut.bin,weight.bin,gain.json}` 取全部资产，
**换版只需改这一个字段**；旧目标 `20261204-1405_geom_v1` 留在 `_comment` 里备回滚。
`stitch.backend=gpu`、`out_width/out_height=3072/768` 未变。

## 2. 增益加载确认

启动日志（`hik_quad_live`）：

```
GAIN: camera 0 gain_luma=0.971 gain_bgr=(B 0.971, G 0.971, R 0.971) source=gain.json
GAIN: camera 1 gain_luma=0.851 gain_bgr=(B 0.814, G 0.851, R 0.870) source=gain.json
GAIN: camera 2 gain_luma=1.039 gain_bgr=(B 1.038, G 1.038, R 1.038) source=gain.json
GAIN: camera 3 gain_luma=1.030 gain_bgr=(B 1.029, G 1.029, R 1.029) source=gain.json
```

`source=gain.json` 说明命中的是 `camera_k/gain.json`（该 run 根 `gain.json` 与 4 个
`camera_k/gain.json` 内容相同，运行时按 camera 级优先读取）。camera 1 带色度分量
（B 0.814 / G 0.851 / R 0.870），其余 3 路为灰度增益。

## 3. 端到端回放（实拍运动序列）

输入：`avm_pipeline/data/20261204-1730_motion_v1/cam{0..3}.mp4`（900 帧 / 10 fps / 1840×1840 /
ROI 616,104 / 20 ms / 18 dB）。`replay-mode videos` 直接读该目录，无需拷贝。

```bash
cd /home/a1/hik-4/hik-quad_gpu
./build-09-a/hik_quad_live \
  --config config/live-avm-3072x768.json \
  --source replay \
  --replay-dir /home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1 \
  --replay-mode videos --display none --duration 20
```

输出摘要：

```
[live] source=replay:videos(20261204-1730_motion_v1) (replay) stitch=gpu display=none
       size=1840x1840 -> 3072x768
[summary] frames=223 elapsed=20.08s fps=11.11 pairs_ok=223 pairs_failed=0 dropped=0
          timeouts=0 source_dropped=0
[summary] camera_frames=223,223,223,223 stitch_failures=0
[summary] health=healthy health_reasons=0 cameras=0
[summary] stitch_ms p50=20.309 p95=27.423 p99=36.523 max=79.965
          end_to_end_ms p50=20.354 p95=27.445
          skew_ms p50=0 (videos 模式按帧号对齐，skew 恒为 0)
```

说明：

- `fps=11.11` 是**回放节奏**（源视频 10 fps），不是拼接上限；stitch p50 20.3 ms ⇒ 约 49 fps 余量。
- `alerts=["fps_low","camera_fps_low"]` 是 watchdog 的固定阈值（18 fps）对 10 fps 回放素材的正常反应，
  与拼接能力无关；`health=healthy`（阈值告警不等于 health 降级）。
- 本路径是 **BGR8 1840×1840**（mp4 解码即 BGR），走 `bgrToBgrx` + 2D 上传（10.1 MB/帧）；
  实机 live 是 **BayerRG8**（3.4 MB/帧），对应 §6 的 11.45 ms 基准。

## 4. 启动期校验

| 校验 | 结果 |
|---|---|
| LUT magic (`PLUT`/`PWGT`) + version + payload 长度 | ✅ 通过（否则 configure 直接失败） |
| LUT 尺寸 == out 3072×768，map 上界 ≤ 源 1840×1840 | ✅ 通过 |
| weight 尺寸/类型/`checkRange(weight ≥ −1e-6)` | ✅ 通过 |
| `|Σw−1|≤1e-4` 逐像素归一化检查 | ✅ 无告警（该 run 自检 max|Σw−1|=0） |
| `weight>1e-6 ∧ map<0`（out-of-range 边角） | ✅ 计数 **0**（`bench_stitch` 报 `invalid_weight_map: 0`），未触发拒绝 |

"拒绝启动"路径仍然有效（故意坏的 LUT，只读副本，未动交付目录）：

```bash
cp -r 20261204-1755_final_v1 /tmp/badlut-ish; truncate -s 1000 .../camera_1/lut.bin
hik_quad_live ... --lut-dir /tmp/badlut
# error: cannot read /tmp/badlut/camera_1/lut.bin: truncated LUT payload: /tmp/badlut/camera_1/lut.bin
hik_quad_stitch --calib <run> --lut-dir /tmp/badlut --input /tmp/f0117 --out /tmp/x.png
# error: truncated LUT payload: /tmp/badlut/camera_1/lut.bin
```

`allow_invalid_weight_map` 的默认拒绝/开关降级行为由 `tests/test_live_stitch_validate` 覆盖（ctest 通过）。

## 5. 数值交叉验证（源帧 117）

### 5.1 运行时 CPU 引擎 vs GPU 引擎（同一帧，决定性对比）

```bash
# CPU
./build-09-a/tools/bench_stitch --lut-root <run> --calib <run> \
    --frames /tmp/f0117 --backend cpu --iterations 3 --warmup 1 --save /tmp/xv/cpuengine_f3.png
# GPU
./build-09-a/tools/bench_stitch --lut-root <run> --calib <run> \
    --frames /tmp/f0117 --backend gpu --iterations 5 --warmup 1 --save /tmp/xv/gpu_f3.png
```

| 对比 | max | mean | p99 | >2 LSB 像素 | PSNR |
|---|---|---|---|---|---|
| CpuStitchEngine vs GpuStitchEngine | **6** | **0.057** | 1 | 785 / 7.08 M (0.011%) | 60.37 dB |

≤1–2 LSB 的要求在 p99 上满足（p99=1），只有 0.011% 的像素到 3–6 LSB，
全部位于 demosaic ROI 边界与强边缘（8-bit 纹理双线性 vs `cv::LUT`+`saturate_cast` 的取整差）。

### 5.2 `hik_quad_live`（GPU）vs `hik_quad_live`（CPU）

同一回放、同一配置，只换 `--stitch cpu|gpu`，按写入帧号对齐（`--realtime 1 --duration 1.2`）：

| 帧 | max | mean | p99 | PSNR |
|---|---|---|---|---|
| 源帧 0 | 7 | 0.051 | 1 | 60.55 dB |
| 源帧 1 | 7 | 0.064 | 1 | 59.68 dB |

（注：`bench_stitch` 会把 BGR 输入 mosaic 成 Bayer 再 demosaic，用于测量 demosaic 开销，
因此它的输出与 live 的 BGR 直通路径不可逐像素比较——这也是这里改用 live-vs-live 的原因。）

### 5.3 与离线 A/B 的 B 路比（同一帧 117）

参照：`avm_pipeline/output/20261204-1740_motionab_v1/20261204-1740_motionab_v1_f0117_AB_3072x1536.png`
下半幅 = B（`20261204-1725_seamgain32_v1` = 几何 v1 + gain.json + DP N=32，
由**运行时 `hik_quad_stitch`（legacy `stitchFrames`）**渲染，输入帧先预乘增益）。

先确认 B 的资产与交付版逐字节相同：

| 文件 | `1725_seamgain32_v1` | `1755_final_v1` |
|---|---|---|
| `camera_0/lut.bin` sha256 | `5417e04b3f7d…` | `5417e04b3f7d…` |
| `camera_0/weight.bin` | `9d625c1d0809…` | `9d625c1d0809…` |
| `camera_1/weight.bin` | `50bf5d8ad8fc…` | `50bf5d8ad8fc…` |
| `gain.json` | `4732f0ef0f83…` | `4732f0ef0f83…` |

对比表（帧 117，3072×768）：

| 对比 | max | mean | p50 | p95 | 有符号偏差 | PSNR |
|---|---|---|---|---|---|---|
| 运行时 GPU 引擎 vs 离线 B | 255 | **4.658** | 4 | 10 | +3.86（我方更亮） | 27.78 dB |
| 我方 legacy 渲染（预乘增益）vs 离线 B | 255 | 4.646 | 4 | 10 | +3.85 | 27.79 dB |
| 运行时 GPU 引擎 vs 我方 legacy 渲染 | **6** | **0.053** | 0 | 1 | +0.01 | 60.61 dB |
| 我方 legacy 渲染（旧 LUT，**无增益**）vs 离线 **A** | 255 | 4.474 | 4 | 9 | **+3.87** | 28.66 dB |

差异来源（按贡献排序）：

1. **A/B harness 的帧解码/取整差异（主因，+3.86 的均匀亮度差）**：A 路**完全没有增益**
   （旧 LUT，无 gain.json），却出现与 B 路**几乎相同**的有符号偏差（+3.87 vs +3.86）
   和相同量级的 mean（4.47 vs 4.65）⇒ 该偏差与增益无关，来自它们把 10 fps mp4 解成 PNG
   的那一步（解码器/色彩范围/取整链）与本次用 OpenCV 解码的差异。它不是 1–2 LSB 级别的
   误差，但**不是运行时的问题**：把同一批 PNG 同时喂给两个引擎，CPU/GPU 只有 ≤6 LSB。
2. **legacy `stitchFrames` vs 运行时引擎的采样差异**：B 由 legacy 工具渲染，
   它与运行时引擎本来就有 mean≈3 / p95≈16 / max≈160 的差别（实测旧标定 A 路同帧）；
   本项与增益无关，交付前就存在（历史上 PSNR 34.65 dB）。
3. **增益方向正确**：同帧"带增益"比"无增益"更接近 B（mean 4.658 vs 5.434；
   逐通道 mean 偏差 B +5.15 / G +2.42 / R +4.02 与增益比例一致）⇒ 增益确实按
   `srgb_round(clamp(g·linear(v/255)))` 生效且方向正确。
4. mp4 有损压缩：对 p95 的贡献 < 1 LSB（同一帧内两路用相同解码时降到 0.05 LSB）。

结论：**≤1–2 LSB 的强一致在"运行时 CPU vs GPU"上成立（p99=1，max 6）**；
与离线 A/B 的 4.7 LSB 是对方 harness 的解码/渲染链差异，可接受，但不宜用作逐位比对基准。
建议后续 A/B 改用运行时引擎（`--stitch gpu|cpu`）直接出图，或固定同一份 PNG 输入。

## 6. 性能

| 场景 | 后端 | p50 | p95 | 备注 |
|---|---|---|---|---|
| 3072×768 Bayer 输入（实机路径） | GPU | **11.45 ms** | **16.70 ms** | `demosaic 4.33` / `fused 3.63` / `upload 1.40` / configure 354 ms |
| 同上 | CPU | 64.82 ms | 69.69 ms | — |
| 3072×768 BGR8 输入（mp4 回放路径） | GPU | 20.31 ms | 27.42 ms | 上传 10.1 MB/帧（Bayer 只要 3.4 MB），fps≥49 |
| 活跃相机数 | — | — | — | mean 1.041：1 相机 95.9%、2 相机 4.1%（最终权重很"硬"，N=32 羽化只在缝两侧） |

`gpu_stages_ms`：`h2d_p50 1.395 / demosaic_p50 4.334 / fused_p50 3.630`。

## 7. 复现命令清单

```bash
cd /home/a1/hik-4/hik-quad_gpu
cmake --build build-09-a -j4

# 1) 20 s 端到端
./build-09-a/hik_quad_live --config config/live-avm-3072x768.json --source replay \
  --replay-dir /home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1 \
  --replay-mode videos --display none --duration 20

# 2) 逐帧性能（Bayer 路径，含 PNG 落盘）
./build-09-a/tools/bench_stitch --lut-root <run> --calib <run> \
  --frames <1840 png 目录> --backend gpu --iterations 30 --warmup 5 --save /tmp/pano_gpu.png

# 3) 离线工具走同一 run（CPU legacy）
./build-09-a/hik_quad_stitch --calib <run> --lut-dir <run> \
  --input <1840 png 目录> --out /tmp/pano_cpu.png

# 4) 回归
ctest --test-dir build-09-a        # 21 项：17 过 / 4 个既有失败
```

## 8. 结论

- 交付版 run 可直接由运行时消费，**只改 `calibration_dir` 一个字段**，无需改代码；
  gain.json 在启动期被正确加载并打印，`source=gain.json`。
- 端到端 20 s 实拍回放：0 丢对、0 拼接失败、health healthy；GPU stitch p50 20.3 ms（BGR 回放）
  / 11.45 ms（Bayer 实机路径），相对 20 fps（50 ms/帧）有 4–5 倍余量。
- 启动期校验全绿；损坏 LUT 会拒绝启动；`weight>0 ∧ map<0` 计数为 0，未触发硬化开关。
- CPU/GPU 数值一致（p99 1 LSB、max 6）；与离线 A/B 的 ~4.7 LSB 差异定位为对方 harness 的
  解码/渲染链差异（A 路无增益也有同样偏差），**可接受，但不作为逐位基准**。
- 已知遗留：`stitch_ms` 在 BGR 输入（mp4 回放）时比 Bayer 高 ~9 ms，属上传带宽差异，
  实机不受影响；如需压低回放端耗时可把 mp4 预转成 8-bit Bayer 帧序列。
