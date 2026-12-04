# 02 · hik-quad_gpu 运行时全景图（侦察报告）

- 侦察时间：2026-12-04 13:59–14:10（Asia/Shanghai）
- 侦察对象：`/home/a1/hik-4/hik-quad_gpu`（只读，未改动任何源码/配置/标定）
- 侦察人：runtime-scout（技术标签 `base`）
- 本机：Jetson Orin NX，CUDA 13.2（`/usr/local/cuda/bin/nvcc` 不在 PATH），MVS SDK `/opt/MVS/lib/aarch64`，4× MV-CB060-10UC-S
- 结论速览：
  1. LUT 是 `PLUT/PWGT v1` 自描述二进制，float32、3072×768、**ROI 内像素中心坐标**；权重已是 partition of unity（四路和恒为 1.000000），引擎**不再除权重和**（`divide=false` 分支），除非Σw 偏离 1。
  2. 离线拼图只有一条路：`hik_quad_stitch --calib <LUT 目录> --input <4 张/4 段> --out <图片|视频>`，CPU 实现，3072×768 四路热态 ≈ 72 ms/帧（受并发负载影响 51–171 ms）。
  3. 四路 1840×1840@20fps 的 live **当前不可用**（USB 链路截断 + 配对失败）；**2/3 路 20fps 正常**，静帧 4 路 1840 采集正常。详见 §10.1。
  4. 每相机增益 / 接缝掩膜都**不需要改 C++ 就能先做**（重生成 weight.bin ≥ 三种方案，§8/§9），改 C++ 的方案也给了精确插入点。

---

## 1. 资产快照（实测校验过）

| 项 | 路径 | 关键值 |
|---|---|---|
| 运行时代码 | `/home/a1/hik-4/hik-quad_gpu` | 已有构建 `build-09-a/`（`hik_quad_live` `hik_quad_stitch` `hik_quad_calib` `hik_quad_capture` `tools/lut_gen`） |
| 当前 live 标定 | `/home/a1/hik-4/Calibration/2027-12-4_1_1840` | LUT **3072×768**，σ=35°；`lut.bin` 18,874,392 B，`weight.bin` 9,437,208 B |
| 窄权重变体 | `.../Calibration/2027-12-4_1_1840_ramp8` | 同一份 `lut.bin`（软链/同 sha256），只换 `weight.bin`＝softmax(−θ/8°) |
| 旧标定 | `.../Calibration/2026-12-4_2_1840` | LUT **2048×512**，ROI offset **(540,104)**，与 616 帧不可混用（见 `研究/LUT验证报告_2026-12-4_2_1840.md`） |
| 冻结静帧（全幅） | `hik-quad_gpu/data/replay/fullres_frames/cam0..3.png` | 3072×2048 8-bit RGB（= 整幅传感器），**需裁 616 ROI 才能喂 2027 标定** |
| 冻结静帧（1840 原生） | `hik-quad_gpu/data/audit-1840/cam0..3.png`、`data/lutcheck-1840/cam0..3.png` | 1840×1840，meta.json 记 `exposure_us=15000 gain_db=10 fps=20 skew_ms≈37.7` |
| 回放视频 | `data/replay/live1440/cam*.mp4` | 1440×1080 / 200 帧 / 20 fps —— **与 1840 标定不匹配，不可用** |
| 回放视频（全幅） | `data/replay/fullres/cam{i}/cam0.mp4`（注意四个目录里的文件名都叫 `cam0.mp4`） | 4 路都可读：3072×2048 / 120 帧 / 20 fps；但 live replay 要求帧尺寸 == 内参，**必须先裁出 616 ROI**（见 §6.3） |
| 同步帧序列 | `data/replay/sync1440/frame_000..039/cam*.png` | 1440×1080，同样不匹配 |
| 相机锁 | `/tmp/hikq-cam.lock` | 全项目约定用 `flock -w 300 /tmp/hikq-cam.lock <cmd>` 串行化相机访问 |

`2027-12-4_1_1840` 的 sha256（复现用）：

```
camera_0..3/lut.bin   6b78c353…, 9b7ddae0…, c64101c8…, 1898a8c8…
camera_0..3/weight.bin b3b21d2e…, 3b3a10ba…, 31af8093…, 8c538daa…   (-σ35)
ramp8 版本 weight.bin eea46644…, b167f2c8…, 248c9b6e…, 4e4e1fa3…
```

---

## 2. LUT / weight 二进制格式（可直接照此重写）

### 2.1 头（24 B，little-endian，`#pragma pack(1)`，`static_assert(sizeof==24)`，`src/lut.cpp:20-32`）

| 偏移 | 类型 | 字段 | 实测值（3072×768） |
|---|---|---|---|
| 0 | char[4] | magic | `'P','L','U','T'`（LUT）/ `'P','W','G','T'`（weight） |
| 4 | uint16 | version | 1 |
| 6 | uint16 | dtype | 0（0 = float32） |
| 8 | int32 | width | 3072 |
| 12 | int32 | height | 768 |
| 16 | int32 | camera | 0..3 |
| 20 | int32 | reserved | 0 |
| 24 | float32[W*H] | **mapx**（仅 PLUT） | 行主序，`idx = y*W + x` |
| 24+4WH | float32[W*H] | **mapy**（仅 PLUT） | 同上 |
| 24 | float32[W*H] | **weight**（仅 PWGT，单平面） | 同上 |

- 文件大小必须精确等于 `24 + 4*W*H`（PWGT）或 `24 + 8*W*H`（PLUT）。读入时按头里的 W/H 校验文件长度，不要用固定值。
- 写端：`writeLutBin` / `writeWeightBin`（`src/lut.cpp:185-238`），读端 `readLutBin` / `readWeightBin`（`src/lut.cpp:240-309`）。
- `readWeightBin` 会把 max>1 的权重按 max 归一并发 WARN；`readLutBin` 只检查尺寸/有限值。

### 2.2 坐标语义（最容易踩的一条）

- `mapx/mapy` 是 **相机 ROI 帧内的像素中心坐标**，不是全幅传感器坐标。ROI 由 live 配置 `camera.offset_x/offset_y/width/height` 决定（当前 616/104/1840/1840）。
  - 证据：`2027-12-4_1_1840` 四路 `mapx` 最大 1815.97 / 1840.00 / 1840.00 / 1840.00，`mapy` 最大 1493.5–1552.6，全部落在 [0,1840) 内；旧 `2026-12-4_2_1840` 同几何、整体平移了 (540,104)（该报告 §3 的裁剪恒等式 max 误差 0.0000）。
- 像素中心约定与 OpenCV `remap` 一致：`mapx = u` 表示取源图第 u 列的**中心**，`cv2.remap(src, mapx, mapy, INTER_LINEAR)` 与引擎逐像素等价。
- 越界标记：`mapx < 0`（写端写 −1）表示该全景像素在此外部；**权重此时恒为 0**（实测「weight>0 但 map<0」= 0 像素），所以任何实现里 weight=0 的像素直接跳过即可。
  - 已知 off-by-one（旧报告 P5）：少量样本 `mapx == 1840.0`（ROI 宽 1840，合法列 0…1839）。引擎会 `clamp` 到 `W-1-1e-3`（`src/stitcher.cpp:79-83`、`src/live/stitch_cpu.cpp:489`），不崩、不越界，只是最右列 1 px 拉伸。
- 生成公式（`src/lut.cpp:143-170`）：`focal = out_width / fov`，`θ=(col+0.5-0.5*W)/focal`、`y=(row+0.5-0.5*H)/focal`，方向 `(sinθ, y, cosθ)` 归一化，经 `R_cw` 进入相机系后投影 → `(mapx,mapy)`；权重 `exp(-0.5*(angle/σ)²)`，`<1e-6` 丢弃，最后每相机除以自身 max 归一（`src/lut.cpp:177-181`）。

### 2.3 权重的归一化状态（3072×768 实测，两套权重都验过）

| 指标 | σ=35° | ramp8 |
|---|---|---|
| 四路 Σw（min / max） | 1.000000 / 1.000000 | 1.000000 / 1.000000 |
| `|Σw−1| > 1e-4` 像素数 | **0** | **0** |
| 每像素有贡献相机数（均值） | 1.90 | 1.72 |
| ≥2 路覆盖 | 90.13% | 71.92% |
| 双影带（≥2 路且都 w>0.25） | **50.00%** | **11.08%** |
| 单相机覆盖 | 47.3/47.1/47.9/47.8 % | 43.1/43.0/43.1/43.1 % |
| 全景空洞 | 0 / 2,359,296 px | 0 |

→ 因此 GPU 走 `DIVIDE=false`（`src/live/gpu/gpu_stitch_engine.cpp:677-705` 只在 `|Σw−1|>1e-4` 时才建 `inv_weight_sum`），CPU live 引擎同理（`src/live/stitch_cpu.cpp:494-525`）。**只要有人把增益折进 weight，这个分支就会自动打开并逐像素归一**（见 §8 方案 A，这是白送的）。

### 2.4 Python 读法（3072×768 验证过）

```python
import numpy as np, cv2, json

def read_plut(path):                     # PLUT v1: mapx, mapy
    b = np.fromfile(path, dtype=np.uint8)
    magic = b[:4].tobytes()                                  # b'PLUT'
    ver, dtype = np.frombuffer(b, '<u2', 2, 4)
    w, h, cam, _ = np.frombuffer(b, '<i4', 4, 8)
    n = int(w) * int(h)
    assert magic == b'PLUT' and ver == 1 and dtype == 0
    assert b.size == 24 + 8 * n, (b.size, 24 + 8 * n)
    mx = np.frombuffer(b, '<f4', n, 24).reshape(h, w)
    my = np.frombuffer(b, '<f4', n, 24 + 4 * n).reshape(h, w)
    return dict(width=int(w), height=int(h), camera=int(cam), mapx=mx, mapy=my)

def read_pwgt(path):                     # PWGT v1: weight
    b = np.fromfile(path, dtype=np.uint8)
    magic = b[:4].tobytes()                                  # b'PWGT'
    ver, dtype = np.frombuffer(b, '<u2', 2, 4)
    w, h, cam, _ = np.frombuffer(b, '<i4', 4, 8)
    n = int(w) * int(h)
    assert magic == b'PWGT' and ver == 1 and b.size == 24 + 4 * n
    return dict(width=int(w), height=int(h), camera=int(cam),
                weight=np.frombuffer(b, '<f4', n, 24).reshape(h, w))
```

> 3072×768 上实测：`read_plut().mapx.shape == (768,3072)`、文件 18,874,392 B、`read_pwgt().weight.shape == (768,3072)`、文件 9,437,208 B、`weight.max()==1.0`、`Σ_c weight_c == 1.0`。

---

## 3. Python(numpy) 复刻拼接：需要哪些量

给评测器/离线实验用，逐条对齐引擎语义：

| 需要的量 | 取自 | 说明 |
|---|---|---|
| `mapx, mapy` per camera | `<calib>/camera_N/lut.bin` | **ROI 内坐标**（相对 1840×1840 ROI，即 offset (616,104) 之后），像素中心约定；float32 |
| `weight` per camera | `<calib>/camera_N/weight.bin` | 已归一（Σ=1），无需再除；负值/NaN 会被引擎拒绝加载 |
| 相机图像 | 离线：`cam0..3.png`（**已 demosaic 的 8-bit BGR**，OpenCV 顺序） | 引擎内部会先把 BayerRG8 demosaic 成 BGRx；用 PNG 时已是同一形态 |
| 图像尺寸 | 必须 == `camera.width/height`（1840×1840） | `apps/hik_quad_stitch.cpp` 会拿 `intrinsics.yml` 的 `image_width/image_height` 校验，不一致直接报错 |
| 通道顺序 | **BGR**（磁盘 PNG 是 RGB，`cv2.imread` 自动转 BGR） | 内核写 `uchar4(b,g,r,x)`，见 `gpu_stitch_kernels.cu:102` |
| 取整 | GPU：`__float2int_rn` + clamp 0..255（`gpu_stitch_kernels.cu:43`）；CPU：`cv::saturate_cast<uchar>`（`src/stitcher.cpp:95-97`） | 两者差 ≤1；Python 用 `np.rint(...).clip(0,255)` 与 GPU 一致 |
| 空洞 | 无相机覆盖 → 黑（0） | 当前 LUT 无空洞 |

最小复刻（与 `hik_quad_stitch` 输出差 ≤1 LSB）：

```python
H, W = 768, 3072
acc = np.zeros((H, W, 3), np.float32)
for c in range(4):
    lut = read_plut(f'{CALIB}/camera_{c}/lut.bin')
    wgt = read_pwgt(f'{CALIB}/camera_{c}/weight.bin')['weight']
    assert lut['mapx'].shape == (H, W) and wgt.shape == (H, W)
    img = cv2.imread(f'{FRAMES}/cam{c}.png', cv2.IMREAD_COLOR)   # BGR uint8, 1840x1840
    sample = cv2.remap(img, lut['mapx'], lut['mapy'], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    acc += sample * wgt[..., None]
pano = np.rint(acc).clip(0, 255).astype(np.uint8)
cv2.imwrite('pano_py.png', pano)
```

注意三点：① `mapx/mapy` 千万不要再加/减 offset（它们已经是 ROI 内坐标）；② 不要再用 `Σw` 除（会与 C++ 差出 ~0）；③ `uint8` 逐相机 remap 后**先转 float32 再乘权重**，否则 8-bit 饱和会丢接缝信息。
GPU 路径会把 map 量化到 1/16 px（`gpu_stitch_internal.hpp:37-41`），若要与 GPU 逐位一致，先 `mx = np.round(mx*16)/16`。

---

## 4. 数据流（文字版 + 关键行号）

### 4.1 live（相机 → 显示）

```
MVS SDK grabRaw(BayerRG8)            src/live/camera_source.cpp:601-640  每相机 8 槽环形缓冲
  → 每相机取"曝光中点"最接近中位数的帧   camera_source.cpp:576-640 (selectNearest)
  → 配对 + skew 判定                   src/live/sync_selector.cpp:60-120  max_skew_ms 默认 50 (sync.hpp:22)
  → GPU 引擎                           src/live/gpu/gpu_stitch_engine.cpp
      上传 ROI 行带 (pinned→cudaMemcpyAsync)   :901-1085
      demosaicKernel (2x2 位点双线性)         gpu_stitch_kernels.cu:105-160
      fusedRemapBlendKernel (remap+加权融合)  gpu_stitch_kernels.cu:226-264
      D2H → pinned → cv::Mat BGR8 3072×768    engine.cpp:1088-1123
  → DisplaySink: file/mjpeg/rtsp/webrtc   src/live/display.cpp:126-133(编号图), :95-160(队列深度1)
```

要点：

- 每相机只上传 **LUT bbox 的 ROI 行带**（`engine.cpp:601-628`，bbox 由 map 的 floor 得到，四周留 +3/−4 px，偶数对齐），不是整幅 1840²；demosiac 只在该行带内做（`gpu_stitch_kernels.cu` 的 `demosaicKernel`）。
- 采样有两条路径：默认 **texture**（normalized coords + linear filter，`HIKQUAD_GPU_SAMPLE_TEXTURE` 可关，`engine.cpp:426`），否则 `__ldg` 手写双线性。
- 融合是"一输出像素一线程，循环 4 相机"，`w<=0` 先跳过（连 map 都不读），`map.x==0xFFFF` 再跳过；**默认不做除法**。
- 输出是 3072×768 **BGR8**（无色彩空间/伽马转换）。
- 时间戳：`skew_ms` 用曝光中点；超 `max_skew_ms` 直接丢这一组并记 `drop_reason`（`sync_selector.cpp:111-116`）。
- 计时：`stitch_ms` = 上传+demosaic+融合+D2H 的端到端（`engine.cpp:1135-1156`），`stats.cpp` 做 p50/p95/p99。

### 4.2 离线（静帧 → PNG）

```
hik_quad_stitch --calib DIR --input DIR --out FILE
  apps/hik_quad_stitch.cpp
    → 每相机读 intrinsics.yml（尺寸校验）
    → readLutBin(lut.bin) + readWeightBin(weight.bin | 缺失则 mapx>=0→1.0)
    → stitchFrames()                 src/stitcher.cpp:40-100 (BlendBody, parallel_for 按行)
    → cv::imwrite                    输出 "stitched 4 cameras into 3072x768 in X ms"
```

- 离线入口是 **legacy 契约**：权重按文件原样使用，**不做逐像素归一**（`src/stitcher.cpp:1-16` 头注释），所以谁想改权重语义必须先保证 Σw=1。
- `--config` 只用来取 `camera_count`（可选）；`--calib` 默认 `data/calib`；`--input` 下必须同名 `cam0..3.*` 且四路同类型（全 png 或全 mp4）。
- 输出类型由 `--out` 扩展名决定：图片=拼一帧，视频=逐帧拼。

---

## 5. live 配置字段语义（`src/live/config.cpp:90-236`，校验 `:265-337`）

| 字段 | 语义 | 备注 |
|---|---|---|
| `source` | `camera` / `replay` | replay 不碰相机 |
| `camera_count` | 路数 1..8 | 缺省 4；小于 4 就只用前 N 个 serial（实测 2/3 路可跑） |
| `calibration_dir` | 标定根目录 | 目录内必须 `camera_N/{intrinsics.yml,lut.bin,weight.bin}` |
| `lut_dir` | LUT 根（可空） | **非空时 LUT/weight 从这里读、内参仍来自 calibration_dir**（`config.cpp:85`、`gpu_stitch_engine.cpp:68`）→ 换权重的零代码入口 |
| `camera.width/height` | **传感器 ROI 尺寸** | 必须等于 `intrinsics.yml` 的 `image_width/height`，否则 `validateLiveConfig` 直接抛错 |
| `camera.offset_x/offset_y` | ROI 在 3072×2048 上的左上角 | 必须与 LUT 生成时的 ROI 一致（2027 标定=616/104，2026-12-4_2=540/104） |
| `camera.fps` | 相机帧率 | 目标 20；实测降到 10 会让 skew 超过 50 ms 配对失败 |
| `camera.exposure_us` / `gain_db` | 曝光/增益 | 4 路共用一个标量（当前 15000 / 10.0），**没有 per-camera** → 见 §8 |
| `camera.usb_transfer_ways/size` | 8 路 ×1 MB | 带宽相关调参位 |
| `camera.device_order` | `usb_port` / `serial` | 决定 cam0..3 与物理相机映射：capture 按 usb_port 会自动重排（实测 cam0↔DB3391073），live 按 serials 列表顺序 |
| `stitch.backend` | `cpu` / `gpu` / `none` | live 默认 gpu |
| `stitch.out_width/out_height` | 全景尺寸 | 必须等于 LUT 的 W/H |
| `display.backend` | `none`/`file`/`mjpeg`/`rtsp`/`webrtc` | 只有 none/file 已实现（P1） |
| `display.out_path` | file 后端落盘 | **`.png/.jpg` → 每帧写 `<stem>_%06d.<ext>`；`.mp4` → VideoWriter**（`display.cpp:126-133`） |
| `replay.dir/mode/loop/realtime/fps` | 回放 | mode auto/synced/videos；realtime=1 按 20 fps 墙钟 |
| `stats.enabled/window/csv_path/status_port` | 统计 | csv 追加写；status_port 提供 `/status` JSON |
| `gpu{enabled,device_id,use_pinned_host,streams}` | GPU | `streams` 实际由 ROI 面积贪心分配到最多 2 条流（`engine.cpp:707-738`） |

诊断环境变量（`engine.cpp:426-428`、`camera_source.cpp:108`）：
`HIKQUAD_GPU_VERBOSE=1`（打印 `GPUSTITCH: device=... sample=... streams=... divide=...`）、`HIKQUAD_GPU_SAMPLE_TEXTURE=0`、`HIKQUAD_GPU_ROI=0`、`HIKQUAD_GPU_RING_SLOTS=1..3`、`HIKQUAD_GPU_DUMP_IMAGE=/path/x.png`（把 cam0 的 BGRx 落盘一次）、`HIKQ_LIVE_WATCHDOG=0`（关健康看门狗，只计数不重连）。

---

## 6. 可直接复制执行的命令

统一约定：**cwd = `/home/a1/hik-4/hik-quad_gpu`**；相机相关命令都套 `flock -w 300 /tmp/hikq-cam.lock`。

### 6.1 基线全景（本次交付的两张图，可复现）

```bash
cd /home/a1/hik-4/hik-quad_gpu

# 0) 把全幅静帧裁成 live 喂给拼接器的 1840×1840 ROI（offset 616,104）
python3 - <<'PY'
import cv2, os
os.makedirs('/tmp/base1840', exist_ok=True)
for i in range(4):
    im = cv2.imread(f'data/replay/fullres_frames/cam{i}.png')     # 3072x2048
    cv2.imwrite(f'/tmp/base1840/cam{i}.png', im[104:104+1840, 616:616+1840])
PY

# 1) σ=35° 基线
./build-09-a/hik_quad_stitch --config config/default.json \
  --calib /home/a1/hik-4/Calibration/2027-12-4_1_1840 \
  --input /tmp/base1840 \
  --out /home/a1/hik-4/avm_pipeline/output/20261204-1400_base_v1/20261204-1400_base_v1_pano_sigma35.png

# 2) ramp8（同一批帧，只换 weight.bin）
./build-09-a/hik_quad_stitch --config config/default.json \
  --calib /home/a1/hik-4/Calibration/2027-12-4_1_1840_ramp8 \
  --input /tmp/base1840 \
  --out /home/a1/hik-4/avm_pipeline/output/20261204-1400_base_v1/20261204-1400_base_v1_pano_ramp8.png
```

`/tmp/base1840/cam*.png` 的 md5：`73ef6b61… 3dccf666… 49c87166… d8cbbcea…`（同一输入、同一 LUT 就能逐字节复现输出）。

### 6.2 用「1840 原生」静帧（更亮、接缝更清楚，诊断用）

```bash
cd /home/a1/hik-4/hik-quad_gpu
./build-09-a/hik_quad_stitch --config config/default.json \
  --calib /home/a1/hik-4/Calibration/2027-12-4_1_1840 \
  --input data/audit-1840 --out /tmp/audit_sigma35.png
```

（本次已顺手把 `data/audit-1840` 的两张诊断图落到交付目录，见 §11。）

### 6.3 视频源离线拼接（如果以后有 1840 视频）

```bash
./build-09-a/hik_quad_stitch --calib <calib> --input <dir_with_cam0..3.mp4> \
  --out /tmp/pano.mp4 --fps 20
```
现有的 `data/replay/fullres/cam{i}/cam0.mp4` 是**全幅 3072×2048**，`hik_quad_stitch`/live 都按内参要求 1840×1840 而拒绝。两条实测可用的路线：

- **A. 先裁 ROI 再编码成 1840 视频**（本次实测：4 个 MJPG avi、每路 120 帧，耗时 1 min 16 s）：

  ```bash
  cd /home/a1/hik-4/hik-quad_gpu && mkdir -p /tmp/replay1840avi
  python3 - <<'PY'
  import cv2, numpy as np
  for i in range(4):
      cap = cv2.VideoCapture(f'data/replay/fullres/cam{i}/cam0.mp4')
      out = cv2.VideoWriter(f'/tmp/replay1840avi/cam{i}.avi',
                            cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (1840, 1840))
      while True:
          ok, f = cap.read()
          if not ok:
              break
          out.write(np.ascontiguousarray(f[104:104+1840, 616:616+1840]))
      out.release()
  PY
  ```

  之后就能离线拼视频，或给 live 当 replay 源：

  ```bash
  ./build-09-a/hik_quad_stitch --config config/default.json \
    --calib /home/a1/hik-4/Calibration/2027-12-4_1_1840 \
    --input /tmp/replay1840avi --out /tmp/pano_replay1840.mp4 --fps 20
  ```

- **B. 直接用 live 的 replay 帧源**（无相机、可无限重复的 GPU 计时/A/B 入口，见 §6.5b），入口在 `src/live/replay_source.cpp:61-69`（`dir/cam{i}.mp4|.avi|cam{i}/cam0.mp4 …`）。

> `data/replay/sync1440/`（1440×1080 图集）与 1840 标定不匹配，不可用；`data/replay/fullres_frames/` 是"全幅单帧"，要自己裁 616。

### 6.4 live：相机 4 路 1840×1840@20fps（配置文件放 /tmp，不改仓库）

```bash
cd /home/a1/hik-4/hik-quad_gpu
python3 - <<'PY'
import json
c = json.load(open('config/live-1840-stitch-3072x768.json'))
c['calibration_dir'] = '/home/a1/hik-4/Calibration/2027-12-4_1_1840'
c['display'] = {'backend': 'file', 'out_path': '/tmp/live_out/pano.png'}   # 每帧 pano_%06d.png
c['stats'] = {'enabled': True, 'window': 300, 'csv_path': '/tmp/live_out/stats.csv', 'status_port': 0}
json.dump(c, open('/tmp/live-616.json', 'w'), indent=2)
PY
mkdir -p /tmp/live_out
flock -w 300 /tmp/hikq-cam.lock \
  ./build-09-a/hik_quad_live --config /tmp/live-616.json \
  --source camera --stitch gpu --display file --duration 5 --stats-csv /tmp/live_out/stats.csv
```

`--display file` 的 sink 是**队列深度 1、latest-wins**，20 fps 下会丢帧（实测 3072×768 PNG 只落 1/3 左右），所以"帧数对不上相机帧数"是落盘节奏，不是拼接丢帧。

### 6.5 live：只看相机健康 / 只要 GPU 耗时（不落盘）

```bash
flock -w 300 /tmp/hikq-cam.lock ./build-09-a/hik_quad_live \
  --config /tmp/live-616.json --source camera --stitch gpu --display none --duration 5
```

### 6.5b live：replay 帧源（无相机、可无限重复的 GPU 基线 / A/B）

需要 §6.3-A 生成的 `/tmp/replay1840avi/cam{0..3}.avi`。

```bash
cd /home/a1/hik-4/hik-quad_gpu
python3 - <<'PY'
import json
c = json.load(open('config/live-1840-stitch-3072x768.json'))
c['source'] = 'replay'
c['calibration_dir'] = '/home/a1/hik-4/Calibration/2027-12-4_1_1840'
c['replay'] = {'dir': '/tmp/replay1840avi', 'mode': 'videos', 'loop': True,
               'realtime': True, 'fps': 20.0, 'device_tick_hz': 1e9}
c['display'] = {'backend': 'none', 'out_path': ''}
c['stats'] = {'enabled': True, 'window': 300, 'csv_path': '/tmp/replay_avi_stats.csv', 'status_port': 0}
json.dump(c, open('/tmp/live-replay1840avi.json', 'w'), indent=2)
PY
./build-09-a/hik_quad_live --config /tmp/live-replay1840avi.json \
  --source replay --stitch gpu --display none --duration 5
# 想落盘就把 display 换成 file：
#   --display file --out /tmp/replay_pano/pano.png   (每帧一张 pano_%06d.png)
```

实测要点：**replay 必须用 `mode=videos`**。用"单帧图集 + frame_000"的 image 模式会得到 `skew≈200 ms` → `[sync] dropped set: skew ... exceeds 50.000000 ms` 全部丢组（`max_skew_ms=50` 写死在 `include/hikquad/live/sync.hpp:22`，JSON 改不了）；video 模式实测 `skew_ms p50=0`、`pairs_ok=36/36`。

### 6.6 静帧采集（四路一次，写 meta.json）

```bash
cd /home/a1/hik-4/hik-quad_gpu
python3 - <<'PY'
import json
serials = ["DB3391027","DB3391030","DB3391045","DB3391073"]
c = {"camera_count":4, "device_order":"serial",
     "cameras":[{"index":i,"serial":s,"width":1840,"height":1840,"offset_x":616,"offset_y":104,
                 "pixel_format":"BayerRG8","exposure_us":15000.0,"gain_db":10.0,"frame_rate":20.0}
                for i,s in enumerate(serials)],
     "capture":{"frames":1,"output_dir":"/tmp/cap1840","image_format":"png"},
     "usb":{"image_node_num":8,"usb_transfer_ways":8,"usb_transfer_size":1048576,
            "grab_timeout_ms":3000,"incomplete_frame_retries":3,"grab_strategy":"OldestFirst"}}
json.dump(c, open('/tmp/cap-1840.json','w'), indent=2)
PY
flock -w 300 /tmp/hikq-cam.lock ./build-09-a/hik_quad_capture \
  --config /tmp/cap-1840.json --frames 1 --out /tmp/cap1840
```

注意：`hik_quad_capture` 吃的是**扁平** AppConfig（`camera_count`/`cameras[]`/`capture`/`usb` 在顶层），和 live 的嵌套结构**不是同一套 schema**；套错会静默用默认 1440×1080/5000us（本次踩过）。

### 6.7 审计工具

```bash
python3 tools/lut_audit.py --calib ../Calibration/2027-12-4_1_1840 --frames data/audit-1840
python3 tools/lut_weight_ramp.py --src ../Calibration/<src> --dst /tmp/<dst> --ramp 8   # 只重写 weight.bin
./build-09-a/tools/lut_gen --calib ../Calibration/<dir> --out /tmp/lut_regen --width 3072 --height 768
```

---

## 7. 性能基线（本次实测）

| 项 | 数值 | 条件 |
|---|---|---|
| 离线 CPU 拼 4 路→3072×768 | 安静时 5 次 **51.5–84.9 ms（中位 72.5）**；其它 agent 并发编译时 7 次 106.5–171.3 ms（中位 117.7） | `hik_quad_stitch`，`/tmp/base1840`，2.36 Mpx |
| 离线 ramp8 | 并发负载下 7 次 99.7–121.8 ms（中位 102.0） | 同上，只换权重（几何不变，耗时差在噪声内） |
| 离线冷启一次（含读 LUT+进程启动） | 0.90–0.93 s `real` | 4 个 18.9 MB LUT + 4 个 9.4 MB weight |
| GPU live `stitch_ms`（3072×768，2 路） | p50 **12.7** / p95 17.9 / max 21.9 ms | 2027 标定，`display file` |
| GPU live `stitch_ms`（3072×768，3 路） | p50 **14.0** / p95 16.5 / max 23.2 ms | 同上，3 路 20fps 健康 |
| **GPU replay `stitch_ms`（3072×768，4 路）** | p50 **19.2** / p95 38.5 / max 64.9 ms | `/tmp/replay1840avi` + `mode=videos`，`skew=0`、`pairs_ok=36/36`；`fps=7.18` 是 MJPG 解码瓶颈（GPU load 60.6%），不是 kernel |
| GPU live `display_ms` / `end_to_end_ms` | 1.2 ms / 22.2 ms p50 | 5 s 4 路失败的样本 |
| 4 路**相机** live 3072×768 GPU 时延 | **本次没测到有效值** | 4 路 20fps 采集一直配不出完整组（§10.1），不能拿失败帧当基线；用上面的 replay 数字代替 |

参考：`研究/LUT验证报告_2026-12-4_2_1840.md` 记 2048×512 GPU live stitch_ms p50 11.2 / p95 15.1、CPU 38.4 ms —— 3072×768 的 GPU 代价约为其 1.25×。

---

## 8. 每相机增益：现状与最小改动点

**现状**：live 配置只有**一个** `camera.gain_db`（4 路共用 10.0 dB，`camera_source.cpp:137`），引擎没有任何光度补偿；权重是纯几何的。实测相邻相机在重叠带的光度比（用 `data/audit-1840` + 各相机 map 在同一全景像素采样得到）：

| 全景相邻对 | 重叠像素 | B/A 均值比 | 折算 |
|---|---|---|---|
| cam2 / cam1（接缝 x≈383） | 234,240 | 0.962 | −0.34 dB |
| cam1 / cam0（x≈1153） | 236,544 | 0.834 | **−1.57 dB（cam0 比 cam1 暗 ~20%）** |
| cam0 / cam3（x≈1922） | 234,240 | 1.201 | **+1.59 dB（cam3 比 cam0 亮 ~20%）** |
| cam3 / cam2（x≈2688） | 238,080 | 1.026 | +0.23 dB |

（旧报告 P4 用相位相关测到 cam0→cam1 中位 1.240，与这里 1/0.834=1.199 一致，方向对得上。）
注意：**全景左右顺序是 cam2 → cam1 → cam0 → cam3**（不是 0,1,2,3），做逐相机补偿/接缝掩膜时按这个顺序思考。

### 方案 A（推荐先做，0 行 C++）：把增益折进 `weight.bin`
- 做法：`w'_c = w_c * g_c / ḡ`（ḡ 取四路几何平均），重写 4 个 `weight.bin`；引擎会检测到 `|Σw'−1|>1e-4` 自动走 `divide` 分支（GPU `inv_weight_sum`、CPU 逐像素归一），最终语义 = `Σ w_c g_c s_c / Σ w_c g_c`，这正是标准光度融合。
- 改动量：一个 ~40 行 Python 脚本（可放 `avm_pipeline/src/`），产出新的 `weight.bin`；用 `--calib` 指到新目录（或 `lut_dir` 指新目录、`calibration_dir` 保持原样）即可 A/B。
- 风险：`divide` 分支是"冷路径"，需实测验证（GPU 会多一次 `inv_weight_sum` 读/乘，帧耗时 +1–2%）；需要先有 `g_c`（用白板标定，或临时用上表的比例如 `g = [0.82, 0.674, 1.491, 1.6]` 按“强区均值对齐 92.6”的粗估）。
- 优点：完全不碰 C++，符合 avm_pipeline 的"生成什么给运行时用"分工。

### 方案 B（C++，一次性正规化）：引擎读 `camera_N/gain.json`
- 接口已由 `avm_pipeline/README.md:62` 定义（每相机标量 + 可选平场图，缺失按 1.0），运行时**尚未实现**。
- 需要新增/修改：
  - 结构：`src/live/gpu/gpu_stitch_internal.hpp:29-35` 的 `CameraBuffers` 加 `float gain`（或 `float3 gain`）字段；
  - kernel：`src/live/gpu/gpu_stitch_kernels.cu:250-264` 在 `s` 拿到后乘 `cam.gain`（3 行 + 模板参数可选）；
  - 引擎：`src/live/gpu/gpu_stitch_engine.cpp:487-675` 加载 `camera_N/gain.json`（缺省 1.0），在 `cudaMemcpy` 时填字段（~15 行）；
  - CPU live：`src/live/stitch_cpu.cpp:144-146 / :189-192` 循环处 `fb += w * gain * (...)`（~6 行）；
  - 离线：`src/stitcher.cpp:63-97` 同样一处（~6 行，可选，评测器自己乘就行）。
- 改动量：~40–60 行 + 一个小 JSON 读函数（可用 cv::FileStorage 与现有风格一致）。优点：语义清晰、可加平场图；缺点：要重新构建、要再跑 A/B（本任务约束不改代码，所以只给方案）。

### 方案 C（最省事但最粗）：相机端增益
- 在 `camera_source.cpp:137` 附近支持 per-camera `gain_db` 列表（`config.cpp` 增加解析，~20 行），直接让 MVS 设增益。
- 缺点：只有全局增益一档、无法补镜头渐晕/颜色、会改噪声特性；适合"只差一点点"的场景。

---

## 9. 接缝/掩膜：现状与最小改动点

**现状**：融合完全由 `weight.bin` 决定，几何由 `lut.bin` 决定；没有运行时可调接缝。σ=35° 时"双影带"占 50.00%，ramp8 降到 11.08%（实测 3072×768，与旧报告 2048 上的 50.00%/11.08% 完全一致）。

### 方案 A（0 行 C++）：只重写 weight → 窄带/硬接缝/自定义曲线
- 窄斜坡：`2027-12-4_1_1840_ramp8` 已经存在（softmax(−θ/8°)）。
- 真·硬接缝：把每个全景列分配给单相机（`argmax` 权重 →1），接缝处做 1–4 px 线性羽化即可；也是纯 `weight.bin` 重写。
- 反差更好：可用"每列按内容/深度选主相机 + 局部羽化"离线搜索（需要评测器在 loop 里跑 `stitch`，用 `avm_pipeline/src/` 的 Python 复刻更快）。
- 改动量：0 行 C++；一个脚本 + 一批 weight.bin。

### 方案 B（C++）：运行时可换权重（零构建成本地 A/B）
- 用现成的 `lut_dir`（`src/live/config.cpp:85`、`gpu_stitch_engine.cpp:68`、`stitch_cpu.cpp:91`）：把 4 份新 `weight.bin` 放到 `/tmp/w_xxx/camera_N/`，`--lut-dir /tmp/w_xxx` 即可，`calibration_dir` 不动（内参仍来自原目录）。
- 改动量：0 行 C++（只是用已有字段），是本任务之后做 A/B 最省事的一条。

### 方案 C（C++）：引擎支持"接缝掩膜"独立文件
- 若要走"固定硬掩膜 + 每列 owner"：在 `engine.cpp:487-675` 加载 `camera_N/seam_mask.bin`（同 PWGT 格式即可复用 `readWeightBin`），与 `weight` 逐像素相乘、再决定 `divide`；kernel 不用改（掩膜折进权重）。
- 改动量：~30 行（只加"读第二个 weight 并相乘"），可用同一 PWGT 格式避免新格式。
- 若要"按深度/内容动态选相机"：`fusedRemapBlendKernel` 需要每像素 owner 索引（新增一个 `uint8` 平面 + kernel 分支），改动 ~60–80 行且要新数据源，属于 v2 议题。

---

## 10. 相机 / 构建 / 权限的坑（实测）

1. **4 路 1840×1840@20fps 现在跑不稳（本次最硬的坑）**
   - `hik_quad_live` 4 路 20fps：相机侧出现 `incomplete frame ... transport=842516 / 875284 / 1006356 / 3234580 expected=3385600 lost_packets=0`，`cam* dropped an incomplete frame`，`[watchdog] health_storm`，随后 `soft reconnect`；`[summary] frames=2..3 pairs_failed=2 timeouts=4..6`，几乎配不出同步组。
   - 对照实验（同一构建、同一配置、只改路数/帧率）：
     | 配置 | 结果 |
     |---|---|
     | 4 路 20fps | 失败：截断 + 配对失败 |
     | **2 路 20fps** | 健康：82 帧、pairs_ok 81、stitch_ms p50 12.7 |
     | **3 路 20fps** | 健康：81 帧、19.87 fps、incomplete 1/81、pairs_ok 80 |
     | 4 路 10fps | 采集不截断（42/42/42/42 帧），但 `skew` > 50 ms → `pairs_failed=41` |
   - 判读：20fps 时 4 路需要 ~270 MB/s（4×3.386 MB×20），3 路 ~203 MB/s 刚过、4 路过不去；10fps 时带宽够了但主机侧串行化让 skew 超 `max_skew_ms=50`。属于**同一 hub 上 4 路 U3V 的带宽/调度临界**，不是相机坏。
   - 同日 13:52–13:58 旧报告在同样 4 路 1840 上拿到过 `incomplete=0`，说明链路状态会退化 → 建议**重新枚举 USB（拔插/相机断电）后复测**，再不行就降 fps / 调 `usb_transfer_ways`、`usb_transfer_size`，或把 4 路拆到两个控制器/有源 hub。
   - 另外本次有别的 agent 同时在跑编译+replay（`build-dir04/hik_quad_live` 占 159% CPU），会放大 skew/丢帧，复测要挑安静时段。
2. **静帧采集是好的**：`hik_quad_capture` 4 路 1840×1840 一次成功（`frameset 1 skew=38.2 ms`，四路 `mean` 43.4/55.0/41.6/35.8，与 `data/lutcheck-1840` 的 43.7/55.9/41.4/34.9 基本一致）。所以"相机可用性"和"4 路 20fps 流式"是两件事。
3. **`hik_quad_capture` 与 `hik_quad_live` 配置 schema 不同**：capture 用扁平 AppConfig（`camera_count`/`cameras[]`/`capture`/`usb` 顶层），live 用嵌套（`camera{...}`/`display{...}`）。把 live 配置喂 capture 会静默退化成 1440×1080/5000us/gain 0dB（本次实测），白跑一趟。
4. **`--display file` 会丢帧**：队列深度 1、latest-wins，3072×768 PNG 编码跟不上 20 fps，2 路时 82 帧只落 25 张。要"一帧落盘"就 `--duration` 短一点，别拿文件数当帧数。
5. **ROI 与 LUT 必须成对**：616/104 ↔ 2027 标定（3072×768），540/104 ↔ 2026-12-4_2（2048×512）。混用会整体错位 76 px（旧报告 §4 P7 有对照图）。
6. **`inv_weight_sum`/divide 是冷路径**：本机现有 4 份 `weight.bin` 都精确归一，所以 `divide=false`；任何"把增益折进权重/硬掩膜"的实验都会启用它，第一次跑要验证（GPU verbose 有 `divide=` 字段）。
7. **权限/USB**：4 台相机在同一个 5 Gbps hub（`Bus 002` 根 10 Gbps → hub → 4 口），节点 `crw-rw-rw-` + plugdev ACL，用户 `a1` 无需 sudo；`/tmp/hikq-cam.lock` 是全项目共享的相机互斥锁，跑相机前务必 `flock`。
8. **构建/工具**：`/usr/bin/time` 与 `ffprobe` 在本机不存在（用 shell `time` 和 cv2 代替）；CUDA 的 `nvcc` 不在 PATH，但 `build-09-a` 已构建好，直接跑二进制即可。

---

## 11. 本次产物与后续建议

产物（`/home/a1/hik-4/avm_pipeline/output/20261204-1400_base_v1/`）：

```
20261204-1400_base_v1_pano_sigma35.png        ← 交付：σ35 基线（fullres_frames 裁 616 ROI）
20261204-1400_base_v1_pano_ramp8.png          ← 交付：ramp8（同一批帧）
20261204-1400_base_v1_pano_sigma35_audit1840.png   ← 诊断：data/audit-1840 原生 1840 帧（更亮）
20261204-1400_base_v1_pano_ramp8_audit1840.png     ← 诊断：同批帧 + ramp8
20261204-1400_base_v1_seams_sigma35.png       ← 诊断：4 个接缝的 1:1 裁切（x=383/1153/1922/2688）
20261204-1400_base_v1_diff_sigma35_vs_ramp8.png ← 诊断：两版权重差异热图（×4 增强）
20261204-1400_base_v1_report.md
20261204-1400_base_v1_metrics.json
```

后续（建议优先级）：
1. 换 `lut_dir` 做 ramp8 / 硬接缝 A/B，用 Python 复刻（§3）批量出指标，不必等 C++ 改动。
2. 先做方案 A 的 gain（weight.bin 折增益），验证 `divide` 分支后再考虑 C++ 的 `gain.json`。
3. 4 路 20fps 复测前先重新枚举 USB，并在没有别的 agent 编译/回放的时段跑。
4. 若评测器要在 Python 里做"逐像素 owner/掩膜搜索"，优先复用 §3 的 numpy 复刻（2.36 Mpx × 4 路 ≈ 0.3 s/帧，比 C++ 慢但可批处理）。
