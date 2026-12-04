# 四路 MV-CB060-10UC-S 采集端时间同步：能力、现状与改动建议

日期：2026-12-04 16:18–16:28（Asia/Shanghai）
设备：4 × Hikrobot MV-CB060-10UC-S（USB3，lsusb `2bdf:0001`），同一 5 Gbps hub；序列号 DB3391027 / DB3391030 / DB3391045 / DB3391073。
软件：`/home/a1/hik-4/hik-quad_gpu`，`build-09-a`；MVS SDK `/opt/MVS`（aarch64 库 `/opt/MVS/lib/aarch64`）。
约束：未修改仓库源码，未 commit；探针在 `/tmp` 编译，产物只写本目录。

---

## 1. SDK / 相机能力（实测，4 台一致）

探针：`probe/sync_probe.cpp`，`--caps`；原始输出 `logs/probe_caps.txt`。查询使用 `MV_CC_GetEnumValue` + `MV_CC_GetEnumEntrySymbolic`，所以下面的名字是 SDK 返回的符号名，不是猜的。

| 节点 | 结果 |
|---|---|
| `TriggerMode` | 支持 `0:Off`, `1:On` |
| `TriggerSource` | 支持 `7:Software`, `2:Line2`, `14:Line5`, `4:Counter0`, `25:Anyway`；**没有 Line0/Line1** |
| `TriggerActivation` | 仅在 `TriggerMode=On` 且 `TriggerSource=Line2/Line5` 时出现；支持 `0:RisingEdge`, `1:FallingEdge`, `2:LevelHigh`, `3:LevelLow`, `4:AnyEdge` |
| `TriggerDelay` | 可写，`0 … 16 000 000 us`（16 s），步进未知 |
| `ExposureStartDelay` | 节点不存在（0x80000109 MV_E_NODE_NOT_FOUND 类） |
| `ExposureTime` | `8 … 999 954 us` |
| `AcquisitionFrameRate` | 可写，`1 … 100 000` |
| `AcquisitionFrameRateEnable` | 节点不存在（0x80000109）；仓库设置会打印 `ignored` |
| `ResultingFrameRate` | 可读，实测 1840 单相机 33.583 |
| `DeviceTimestampTickFrequency` | 节点不存在（0x80000109），tick 频率只能回归估计（仓库按 1e8 用） |
| `LineSelector` | 支持 `2:Line2`, `12:Line5`（注意 selector 值 12 对应符号 Line5） |
| `LineMode` | 每个 Line 支持 `0:Input`, `8:Strobe`；没有 Output/LineSource/LineInverter 节点 |
| Width/Height | 1840×1840 合法（Width max 2456 inc 4；Height max 1944 inc 2） |

对应的 MVS 传统枚举（`CameraParams.h:980`、`CameraParams.h:1005`）：`MV_TRIGGER_MODE_OFF=0`、`MV_TRIGGER_MODE_ON=1`；`MV_TRIGGER_SOURCE_LINE2=2`、`MV_TRIGGER_SOURCE_COUNTER0=4`、`MV_TRIGGER_SOURCE_SOFTWARE=7`、`MV_TRIGGER_SOURCE_LINE5=14`、`MV_TRIGGER_SOURCE_Anyway=25`。枚举里虽然定义了 `LINE0=0`/`LINE1=1`，但本机型的 `TriggerSource` 支持列表里没有它们，实际不可选。

**解读**

- 相机有两条可用的物理 I/O 线（Line2、Line5），既能当**硬触发输入**（Input），也能当 **Strobe 输出**（曝光有效脉冲）。这是做硬件同步的基础。
- `Counter0` 也可作为触发源，但没有证据表明四台相机的 Counter 共享时基，不能直接用来做跨相机同步。
- 没有 `ExposureStartDelay`，但有 `TriggerDelay`（0–16 s），可以做**每相机延迟补偿**（线缆/读出差异），精度未知。
- `LineInverter` 不存在，Strobe 极性不可在 SDK 内翻转；若用主相机 Strobe 触发从相机，需按 RisingEdge 接法验证。
- 每次打开会打印 `*******XOpenDisplay Fail *******`，SDK 尝试开 GUI 的无害提示。

---

## 2. 仓库现状（只读检查，未改）

### 2.1 已有能力

- **相机层已支持任意 trigger_source/activation**：`include/hikquad/camera.hpp:45-47` 已有 `trigger_mode / trigger_source / trigger_activation / trigger_delay_us` 字段；`src/camera.cpp:356-370` 在 `trigger_mode=="On"` 时设置 `TriggerSource`、`TriggerActivation`，并在 `trigger_delay_us>0` 时设置 `TriggerDelay`。
- **Live 层把源写死成 Software**：`src/live/camera_source.cpp:139-142`
  ```cpp
  config.trigger_mode = live.software_trigger ? "On" : "Off";
  config.trigger_source = "Software";
  config.trigger_activation = "RisingEdge";
  config.trigger_delay_us = live.software_trigger ? triggerDelayForCamera(index) : 0.0;
  ```
  所以**不改结构也能改硬件触发**，只需把第 140 行改为可配置的 `live.trigger_source`（并把 mode 的 On 条件加上硬件触发）。
- **软件触发节拍器**：`src/live/camera_source.cpp:219-283`，4 个采集线程在 `waitForTriggerRound()` 汇合，最后到达的线程按 `config.fps` 的节拍（`next_trigger_deadline`，1/fps）**串行**对每路调用 `MV_CC_SetCommandValue("TriggerSoftware")`（约 271-276）。串行命令本身有 0.4–6 ms/路的阻塞（见 §3.3），这是软触发 skew 的下限之一。
- **错峰延迟**：`src/live/camera_source.cpp:71-90` 读环境变量 `HIKQ_SOFT_TRIGGER_DELAY_US`（逗号分隔，按相机 index），映射到 `CameraConfig.trigger_delay_us`。
- **时间戳**：`src/camera.cpp:592` 附近把 `nDevTimeStampHigh<<32 | nDevTimeStampLow` 填进 `Frame.device_timestamp_ticks`；`TimestampMapper` 用 host_rx 回归映射到 `CLOCK_MONOTONIC_RAW`，tick 频率读不到时回退估计 1e8。
- **配对与拒绝**：`src/live/sync_selector.cpp:9` 构造，`:111-113` 当 `set.skew_ms > config_.max_skew_ms` 时整组拒绝（日志 `skew ... ms exceeds 50.000000 ms`，这正是本次大量 drop 的原因）。
- **max_skew_ms 写死**：`include/hikquad/live/sync.hpp:22` `double max_skew_ms = 50.0;`；`grep` 未发现从 JSON 读取的路径。`tools/capture_bench.cpp:284` 直接用默认 `SyncConfig`。
- **配置字段**：`src/live/config.cpp:120-140` 已解析 `software_trigger`、`image_node_num`、`usb_transfer_ways`、`usb_transfer_size`、`grab_strategy` 等；**没有** `trigger_source` / `trigger_activation` / `max_skew_ms`。
- **双相机/多相机分层**：`config/live-09-1840.json` 是 4 路 1840、20 fps、exposure 15000 us、`image_node_num=8`、`software_trigger=false`。

### 2.2 结论：能否“只改配置”切硬件触发？

**不能。** 相机层虽支持 Line2/Line5，但 Live 层把 `trigger_source` 写死为 `"Software"`，且 `CameraLiveConfig` 没有对应字段；更关键的是**四路 1840 同时触发会触发传输截断（§3.2）**，不是加个配置就能用。

### 2.3 最小改动点（若决定上硬件触发）

1. `include/hikquad/live/config.hpp`：`CameraLiveConfig` 增加 `std::string trigger_source = "Software"; std::string trigger_activation = "RisingEdge";`（或 `bool hardware_trigger`）。
2. `src/live/config.cpp`：解析 `camera.trigger_source` / `camera.trigger_activation`。
3. `src/live/camera_source.cpp:139-142`：`trigger_mode = (software_trigger || hardware_trigger) ? "On" : "Off"; trigger_source = live.trigger_source; trigger_activation = live.trigger_activation;`；错峰延迟仅在 software 模式生效。
4. 若用**主相机 Strobe 输出**当同步源：还需给 `CameraConfig` 增加 `line_selector/line_mode`（`include/hikquad/camera.hpp`），在 `src/camera.cpp` 设置 `LineSelector/LineMode=Strobe`，并在 `camera_source.cpp` 只对 master 应用；从相机设 `TriggerSource=Line2`。这是新增能力，改动量比 1–3 大。
5. `max_skew_ms` 可配置化：`include/hikquad/live/sync.hpp:22` 改字段 + `src/live/config.cpp` 解析 + 构造点（`tools/capture_bench.cpp:284`、`hik_quad_live` 的 SyncSelector 构造）传入。注意：**提高阈值只让 65 ms 的错位帧通过，不会减小 skew**，不建议作为“修复”。

---

## 3. 实测

所有 bench 均在 `flock -w 20 /tmp/hikq-cam.lock` 下运行。注意：`capture_bench` 退出时不会把 `TriggerMode` 复位，实测下一次打开读到 `cur=1`；本次结束时已用探针把四台恢复为 `TriggerMode=Off`（复核 cur=0）。运行中的 replay 进程不占相机。

### 3.1 4×1840@10 自由运行（基准，20 s）

配置 `configs/live-1840-f10-fr.json`；日志 `logs/bench_freerun_1840_10fps.txt`。

```
sets=201  pair_ok=1 (0.498%)  stale=0  timeouts=0  empty_sets=0
skew_ms: P50=64.638  P95=68.897  P99=75.087  max=78.013  n=201
每路: 10.0 fps, interval P50 99.99 ms, P99 100.2–106.3 ms
drop_reasons: 全部为 "skew ... exceeds 50.000000 ms"
```

结论：4×1840@10 自由运行能采（每路 201 帧、10 fps），但**相机间相位差约 65 ms**，超过写死的 50 ms，配对率 0.5%。用户此前“4 路 10 fps 能采但 skew >50 ms”得到量化：**P50 64.6 ms，P95 68.9 ms，max 78.0 ms**。这不是带宽问题（135 MB/s 在 5 Gbps hub 内），是自由运行相位不同步。

进一步从 CSV 的设备时间戳看，四路相位近似固定：cam0=0、cam1≈21–23、cam2≈40–44、cam3≈64–66 ms（20 s 内缓慢漂移约 2–4 ms；第 1 个 set 的 20.6 ms 是启动瞬态）。**关键推论：四路相位都落在同一个 100 ms 帧周期内，靠“选最近帧/固定相位补偿”无法把 max−min 降到 64 ms 以下**（把某一路换到下一帧只会把跨度拉大）。要真正减小 skew，只能改变曝光时刻（触发），不能靠后处理选帧。

### 3.2 1840 软触发：2 路以上传输截断（20 s / 10 s / 8 s）

| 场景 | 配置 | 结果 |
|---|---|---|
| 4 路，0 错峰 | `live-1840-f10-sw.json`，`HIKQ_SOFT_TRIGGER_DELAY_US=0,0,0,0` | `sets=0, timeouts=40`，每路 0 帧；不完整帧 `transport=121620–1268500 / expected=3385600`，`lost_packets=0` |
| 2 路，0 错峰 | 同上，`--count 2` | `sets=0, timeouts=16`，仍大量 incomplete |
| 2 路，0 错峰 + 大缓冲 | `image_node_num=16, usb_transfer_ways=16, usb_transfer_size=2 MB` | `sets=17`，`pair_ok=2 (11.8%)`，仅有的 2 组配对 skew **0.80 / 1.92 ms**；incomplete 仍 57 次 |
| 1 路，0 错峰 | `--count 1` | `sets=81, pair_ok=81 (100%)`，skew 0，无 incomplete |
| 4 路，0/5/10/15 ms 错峰 | `HIKQ_SOFT_TRIGGER_DELAY_US=0,5000,10000,15000` | `sets=0, timeouts=20`，仍 0 帧 |
| 2 路，0/5 ms 错峰 | `--count 2` | `sets=41` 但 `pair_ok=0`，skew 87.0–98.6 ms（跨轮配对伪值，不是真实触发 skew） |

日志：`logs/bench_softtrig_1840_10fps_{d0,c1,c2_bigbuf,c4_stagger}.txt`。

**证据链**

- 单相机软触发 1840 完全正常（81/81，0 incomplete），说明相机与单路 USB 通路没问题。
- 2 路同时触发即出现 `transport` 远小于 `expected` 的 incomplete，且 `lost_packets=0`；4 路更差。这是**同时曝光的多帧 3.39 MB 突发**在共享 hub/传输层被截断，而不是相机的触发功能坏了。
- 大缓冲把“偶发成功”从 0 提到 2 组，且这 2 组的 skew 只有 0.8/1.9 ms，说明**若传输不截断，零错峰软触发的对齐精度是毫秒级**。
- 4 路错峰 5/10/15 ms 仍 0 帧，说明仅靠错峰不能解决 1840 的突发截断（与 1440 的情况不同；1440 帧只有 1.55 MB，文档里可跑）。

> 未定根因（需要在有相机时继续）：候选 a) USB3 URB/transfer 在四路同时触发时耗尽；b) 相机在 `TriggerMode=On` 且 `AcquisitionFrameRate=10`（`AcquisitionFrameRateEnable` 节点不存在但帧率仍被写入）时对触发帧做了速率裁剪。本次未能分离这两个因素，未做进一步实验以遵守时间预算。**不要把“软触发 1840 失败”归因于触发机制**——0.8/1.9 ms 的两组配对说明机制本身可以对齐。

### 3.3 单帧曝光+读出时间（DB3391027，1840×1840，BayerRG8）

日志 `logs/readout_DB3391027.txt`，软触发、`AcquisitionFrameRate=100000`、`TriggerDelay=0`，各 12 次：

| exposure | trigger→帧到（min / 中位 / max） | `TriggerSoftware` 命令阻塞（中位 / max） |
|---|---|---|
| 15 000 us | 30.20 / **32.83** / 37.52 ms | 2.39 / 6.14 ms |
| 1 000 us | 16.30 / **17.40** / 23.95 ms | 0.69 / 4.27 ms |

- 两者差 ≈ 14 ms ≈ 曝光差，说明 **trigger→帧到 ≈ 曝光时间 + 约 15–16 ms 固定开销**（读出 + 3.3856 MB USB 传输）。
- 自由运行最大帧率（`logs/freerun_max_DB3391027.txt`）：4.03 s 136 帧 = **33.744 fps**，设备 tick 间隔恒为 **29.781 ms**（按 1e8 tick/s），与 15 ms 曝光 + ~15 ms 读出吻合。
- 对运动场景：曝光 15 ms 本身不是 skew 来源，但决定**单帧延迟 ~33 ms**和运动模糊；缩短曝光只降低这两项，不改变相机间 skew。

### 3.4 网络/端口

四台均由 MVS 枚举为 USB 2-1.x（5000 Mbps），与 `lsusb` 一致；本次未做拆 hub/换控制器的 A/B（时间预算内未做）。

---

## 4. 量化：skew → 全景水平错位 / 近景视差

假设：全景 **8.5333 px/°**（给定），针孔近似，焦距 `f_px = 8.5333 × 180/π = 488.9 px/rad`；基线 311 mm 已包含在静态标定中，下表是**时间 skew 额外引入的残差**：

- yaw 错位：`px = 8.5333 × ω[°/s] × S[s]`
- 平移视差：平台在 S 内位移 `v·S`，近景深度 d 处残差 `px = 488.9 × (v·S) / d`

### 4.1 yaw 错位（px）

| skew S (ms) | yaw 10°/s | yaw 20°/s | yaw 40°/s |
|---|---:|---:|---:|
| 1 | 0.09 | 0.17 | 0.34 |
| 5 | 0.43 | 0.85 | 1.71 |
| 16 | 1.37 | 2.73 | 5.46 |
| 19 | 1.62 | 3.24 | 6.49 |
| 37.9 | 3.23 | 6.47 | 12.94 |
| 64.6 | 5.51 | 11.03 | 22.05 |

### 4.2 平移视差（px）

| skew S (ms) | v=0.2, 1m | v=0.2, 2m | v=0.2, 4m | v=0.5, 1m | v=0.5, 2m | v=0.5, 4m | v=1.0, 1m | v=1.0, 2m | v=1.0, 4m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.10 | 0.05 | 0.02 | 0.24 | 0.12 | 0.06 | 0.49 | 0.24 | 0.12 |
| 5 | 0.49 | 0.24 | 0.12 | 1.22 | 0.61 | 0.31 | 2.44 | 1.22 | 0.61 |
| 16 | 1.56 | 0.78 | 0.39 | 3.91 | 1.96 | 0.98 | 7.82 | 3.91 | 1.96 |
| 19 | 1.86 | 0.93 | 0.46 | 4.64 | 2.32 | 1.16 | 9.29 | 4.64 | 2.32 |
| 37.9 | 3.71 | 1.85 | 0.93 | 9.26 | 4.63 | 2.32 | 18.53 | 9.26 | 4.63 |
| 64.6 | 6.32 | 3.16 | 1.58 | 15.79 | 7.90 | 3.95 | 31.58 | 15.79 | 7.90 |

对照用户给的例子：S=37.9 ms、ω=20°/s → 0.758° → **6.47 px**（与 6.5 px 一致）；v=0.3 m/s → 11.4 mm → 1 m 处 **5.57 px**（与“11 mm 位移、近景明显”一致）。S=64.6 ms 时 1 m/1 m·s⁻¹ 已达 **31.6 px**，足以撕裂近景。

> 表是“残差”上界估计；实际拼接还会被静态标定、重叠区融合、LUT 影响（仓库既有 cam1/cam2 接缝鬼影是另一问题）。这里的用途是排序，不是预测最终图像质量。

---

## 5. 结论与优先级

### P0（运动场景必做）：硬件触发 —— 但目前只能算“最有希望”，未端到端验证

- 相机支持 `TriggerSource=Line2/Line5` + `RisingEdge`，`TriggerDelay` 可做每路补偿；两条线也可设 `Strobe` 输出。物理上需要把**同一触发源**接到四台的 Line2（或 Line5）输入；若没有外部信号源，可把**主相机的 Strobe 输出**接到三台从相机的输入（主相机自由运行，从相机按主相机曝光起点触发）。
- 预期把 skew 压到**触发线/曝光起点抖动级别**：估计 **<0.1–0.5 ms**（未实测；无信号源/无线缆，无法在本机验证）。若成立，yaw 40°/s 也只有 ≤0.34 px，平移 1 m/s@1m 只有 ≤0.5 px。
- **风险（实测已见）**：1840 四路同时曝光会触发传输截断（§3.2）。硬件触发同样会让四路同时曝光，所以**硬件触发必须和降突发一起做**，否则可能从“65 ms 错位”变成“0 帧”。候选组合：
  - 4 路分到两个 USB 控制器/两个 hub（每 hub 2 路，突发减半）；
  - 降几何到 1440 宽/1440×1080（帧 2.2 MB，文档里 4 路 20 fps 可跑）；
  - 降 fps 到 5–8（降低平均带宽；对单次突发帮助有限，需实测）；
  - 增大 `image_node_num`/`usb_transfer_ways`（本次 2 路仅从 0/16 提到 2/17 配对，单独不够）。

### P1（若不能布线）：1440 几何 + 软触发错峰 —— 已有可用的 19 ms 量级方案

- 仓库文档实测（2026-12-03，非本次）：4×1440×1080@20 软触发 `0/5/10/15 ms` 错峰，skew **P50 15.98 / P95 17.82 ms**（另一份 P3 报告 P50 19.21 / P95 22.71 ms），配对 100%。
- 换算：19 ms → yaw 20°/s **3.2 px**、0.5 m/s@1m **4.6 px**；比 65 ms 好一个量级，但运动下仍可见。**本机未复测 1440**，引用的是仓库既有数据。
- 代价：1440 需要对应 LUT；分辨率下降。

### P2（1840 四路、不布线）：时间戳后处理——**不能减小 skew**，只能按时间戳做运动补偿

- 4×1840@10 自由运行时每路精确 10.0 fps，相位近似固定（0/21/41/64 ms，20 s 漂移 2–4 ms）。但四路相位都落在同一个 100 ms 周期内，**任何“跨轮选最近帧”的方案都无法把 max−min 压到 64 ms 以下**：把任一路换到下一帧只会让跨度变成 79 ms 或更大。所以 `SyncSelector` 的选帧/配对逻辑不是瓶颈，改它救不了运动错位。
- 可行的后处理只有**图像域运动补偿**：用每帧时间戳和平台 yaw/平移速度估计，对近景重叠区做 warp。这属于拼接算法改动、不是采集端改动，效果依赖运动估计精度，本次不评估。
- 若把 `max_skew_ms` 提高到 >65 ms，只是让错位帧进入拼接（错位仍在），不构成修复。

### P3（辅助，不解决 skew）

- **缩短曝光** 15 ms → 5 ms：单帧延迟从 ~33 ms 降到 ~22 ms（按 §3.3 线性外推），运动模糊减小；skew 不变。适合高速 yaw 时配合 P0/P1。
- **降 fps**：不改善自由运行相位差（65 ms 与 10 fps 无因果），只省带宽；4×1840@20 的 270 MB/s 超出单 hub 实际吞吐，是 20 fps 不可用的可能原因（未复测）。
- **提高 `max_skew_ms`**：只是让 65 ms 的错位帧通过，**不要**当作修复。

### 改动优先级（按“运动场景收益 / 风险”）

1. **先做硬件触发可行性验证**（2 路、1440 几何，Line2 公共触发）：确认线序、TriggerActivation、Strobe 极性；目标 skew <1 ms。
2. **再解决 1840 突发**：2+2 分 hub 或 1440 几何；在 2 路硬件触发稳定后再上 4 路。
3. 若硬件触发短期不可行：**1440 软触发错峰（19 ms）** 作为可交付的过渡方案。
4. 后处理不要指望“选帧/相位补偿”减小 1840 的 skew（相位同周期，已论证不可行）；只能做图像域运动补偿，需另评估。
5. 缩短曝光作为运动模糊优化，与以上并行。

---

## 6. 未验证 / 待办

- 硬件触发端到端（Line2/Line5 接线、Strobe 主从、TriggerActivation/极性、线缆延迟）：**未做**，无信号源与线缆。
- 1840 软触发 incomplete 的根因（URB 耗尽 vs 相机帧率裁剪）：**未分离**；建议后续用 2 路 + 提高 `AcquisitionFrameRate`/关闭帧率限制的专用固件/配置实验确认。
- `capture_bench` 退出后相机仍保留 `TriggerMode=On`（实测）；这对其它会显式配置触发模式的路径影响不大，但任何“假设相机默认 Off”的旧脚本会拿不到帧，需注意。
- 1440 软触发：**未在本机复测**，数据来自 `docs/DESIGN_01_CAPTURE_SYNC.md`（2026-12-03）。
- 自由运行相位差的长期稳定性（>20 s、温度/重启后）：**未测**；即使稳定也救不了 64 ms（见 P2），只影响 drift 描述。
- `Counter0` 是否可跨相机共享时基：**未验证**。
- 4×1840@20 分 hub 的带宽/截断：**未测**。

## 7. 附：关键日志行

```
# 自由运行
sets=201 pair_ok=1 (0.498%) ... skew_ms: p50=64.638 p95=68.897 p99=75.087 max=78.013 n=201
camera 0..3: 10.0 fps, interval P50 99.99 ms

# 4 路软触发 0 错峰
sets=0 pair_ok=0 ... timeouts=40
incomplete frame from DB3391027: transport=613140 expected=3385600 lost_packets=0

# 2 路软触发 + 大缓冲（唯一成功配对）
sets=17 pair_ok=2 (11.765%) ... skew_ms(paired): p50=0.802 p95=1.915 n=2

# 单相机
sets=81 pair_ok=81 (100.000%) skew 0

# 读出
exposure 15000us: total 30.20/32.83/37.52 ms (min/median/max)
exposure  1000us: total 16.30/17.40/23.95 ms
freerun max: 136 frames / 4.03 s = 33.744 fps, tick interval 29.781 ms
```
