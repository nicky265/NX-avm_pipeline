# 采集端时间同步摸底（2026-12-04 16:18–16:28，sync_v1）

对象：四路海康 MV-CB060-10UC-S（USB3，同一 5Gbps hub）+ `/home/a1/hik-4/hik-quad_gpu`。
目的：运动拼接（yaw ≤40°/s、平移 ≤1 m/s）前，回答“采集端还能把 skew 压到多少、要改哪里”。
约束：未改仓库源码、未 commit；只读 `/opt/MVS` 与仓库；本目录为唯一产物目录。

## 一句话结论

- **SDK/相机支持硬件触发**：`TriggerSource=Line2/Line5/Counter0/Software`，`TriggerActivation=RisingEdge/FallingEdge/LevelHigh/LevelLow/AnyEdge`，`TriggerDelay 0–16 s`；没有 Line0/Line1，没有 `ExposureStartDelay`，`AcquisitionFrameRateEnable`/`DeviceTimestampTickFrequency` 节点不存在。
- **仓库已有软件触发与设备时间戳，但没有硬件触发配置入口**：`camera_source.cpp:140` 把 `trigger_source` 写死成 `"Software"`；`SyncConfig.max_skew_ms=50` 写死在 `include/hikquad/live/sync.hpp:22`，无配置项。
- **实测 4×1840×1840@10fps 自由运行 skew P50 64.6 ms（P95 68.9 / max 78.0），只有 0.5% 的 set 能被 `max_skew_ms=50` 接受**——即当前 4 路 10fps 对拼接实际不可用，不只是“skew 偏大”。
- **1840 几何下软件触发 2 路以上就出现 incomplete frame**（`transport=0.12–1.27 MB / expected=3.386 MB`，`lost_packets=0`），4 路 0 错峰时 40 次触发 0 帧；1 路软触发 81/81 正常。因此**软件触发不是 1840 四路的可行路线**。
- 2 路大 USB 缓冲下偶发配对成功时，0 错峰软触发 skew 仅 **0.80 / 1.92 ms（n=2）**，证明“同时触发”本身能对齐，瓶颈是 1840 帧突发时 USB/传输层截断，不是触发机制。
- 单帧时序：exposure 15 ms 时 trigger→帧到 **32.8 ms（中位，30.2–37.5）**；exposure 1 ms 时 **17.4 ms（16.3–23.9）**；自由运行最大 **33.7 fps / 29.78 ms 帧周期**。读出+3.39 MB 传输约 15–16 ms。
- 优先级：**外部/主相机硬件触发（Line2/Line5）> 降几何到 1440 换可用软触发（≈16–19 ms）> 缩曝光（只治运动模糊）> 降 fps（不治 skew）**。后处理“跨轮选帧”也救不了 1840：四路相位都落在同一 100 ms 周期内，选帧无法把 64 ms 压小（见 findings §5 P2）。硬件触发端到端未验证（无线可接），标注见 findings。

## 产物

| 文件 | 内容 |
|---|---|
| `findings.md` | 完整证据、SDK 能力表、仓库代码位置、实测方法/日志、量化表、改动优先级（含“后处理不能减小 skew”的论证） |
| `logs/probe_caps.txt` | 4 台相机 Trigger/Line/Exposure 能力探针输出 |
| `logs/readout_DB3391027.txt` | exposure 15 ms / 1 ms 的 trigger→frame 延迟（各 12 次） |
| `logs/freerun_max_DB3391027.txt` | 1840 自由运行最大帧率（33.74 fps，帧周期 29.78 ms） |
| `logs/bench_freerun_1840_10fps.{txt,csv}` | 4×1840@10 自由运行 20 s，skew P50 64.6 ms |
| `logs/bench_softtrig_1840_10fps_d0.{txt,csv}` | 4×1840@10 软触发 0 错峰，0 set / 40 timeout |
| `logs/bench_softtrig_1840_10fps_c1.{txt,csv}` | 1×1840@10 软触发，81/81 配对，skew 0 |
| `logs/bench_softtrig_1840_10fps_c2_bigbuf.{txt,csv}` | 2×1840@10 软触发 0 错峰 + 16 node/2 MB 缓冲：17 set、2 配对、skew 0.80/1.92 ms |
| `logs/bench_softtrig_1840_10fps_c4_stagger.{txt,csv}` | 4×1840@10 软触发 0/5/10/15 ms 错峰，0 set |
| `configs/live-1840-f10-*.json` | 本次实测用配置（free-run / soft-trigger / 大缓冲） |
| `probe/sync_probe.cpp` | 能力/延迟探针源码（独立编译，不改仓库） |

## 复现命令

```bash
# 能力探针
g++ -O2 -std=c++17 -I/opt/MVS/include probe/sync_probe.cpp -o /tmp/sync_probe \
  -L/opt/MVS/lib/aarch64 -lMvCameraControl -Wl,-rpath,/opt/MVS/lib/aarch64
/tmp/sync_probe --caps
/tmp/sync_probe --readout DB3391027
/tmp/sync_probe --freerun DB3391027

# 4 路自由运行 20 s（configs/live-1840-f10-fr.json 已含 fps=10）
cd /home/a1/hik-4/hik-quad_gpu
flock -w 20 /tmp/hikq-cam.lock ./build-09-a/tools/capture_bench \
  --config /home/a1/hik-4/avm_pipeline/output/20261204-1640_sync_v1/configs/live-1840-f10-fr.json \
  --source camera --duration 20 --csv /tmp/bench.csv

# 软触发（0 错峰）
HIKQ_SOFT_TRIGGER_DELAY_US="0,0,0,0" ./build-09-a/tools/capture_bench \
  --config .../configs/live-1840-f10-sw.json --source camera --duration 20 --csv /tmp/bench_sw.csv
```

## 注意事项

- 探针与 bench 都在 `flock /tmp/hikq-cam.lock` 下运行。`capture_bench` 退出时**不会**把 `TriggerMode` 复位（实测下次打开读到 `cur=1`，设置会留在相机里直到断电）；本次结束时已用探针把四台都恢复为 `TriggerMode=Off`（复核读数 cur=0）。运行中的 replay 进程（`config/live-dir04.json`）不占相机。
- `*******XOpenDisplay Fail *******` 是 MVS SDK 尝试开 GUI 的无害提示，不影响测量。
- 本次只测 1840 几何；1440 的软触发数据引用仓库既有文档，未在本机复测（见 findings 标注）。
