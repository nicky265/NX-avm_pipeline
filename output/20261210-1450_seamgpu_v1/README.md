# 20261210-1450_seamgpu_v1 — 逐帧求缝上 GPU 的耗时原型

一次性的评估型 run：**只回答「如果每帧在线求缝、且放在 GPU 上要多少 ms」**，不产出可接线固件、不改运行时。

## 结论

1/4 网格（走廊 24 列、192 行）：**端到端 1.51 ms**（p50，p95 1.53）——remap 降采样 0.57、代价图 0.56、
DP 0.30、滤波+偏移表 0.05。1/2 网格 4.03 ms，全分辨率 13.3 ms。接进 `hik_quad_gpu` 的融合 kernel 时，
DP+滤波+偏移表约 **+0.35 ms/帧**（偏移表 6 KB、零上传；用上一帧的缝则 0 ms、1 帧陈旧）。

## 文件

| 文件 | 内容 |
|---|---|
| `20261210-1450_seamgpu_v1_report.md` | 报告：三段计时、占用率分析、接线方案与代价 |
| `20261210-1450_seamgpu_v1_timing.csv` | 全部 TIMING 行（scale/stage/seams/p50/p95/label/run） |
| `20261210-1450_seamgpu_v1_parity.md` | 与 `seam.solve_seam` 的逐行一致性、方法与已知差异来源 |
| `20261210-1450_seamgpu_v1_parity.csv` | 同上，机器可读 |
| `20261210-1450_seamgpu_v1_arch.png` | 四阶段框图（matplotlib） |
| `manifest.json` | 输入/代码/产物的 sha256、关键数字 |

代码在 [`avm_pipeline/tools/seam_gpu_proto/`](../../tools/seam_gpu_proto/README.md)（CMake + `.cu` + `prep_inputs.py` + `report.py`）。

## 复跑

```bash
cd /home/a1/hik-4/avm_pipeline/tools/seam_gpu_proto
python3 prep_inputs.py                        # 导出 /tmp/seamgpu（约 7 s，200 MB）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j4
./build/seam_gpu_bench --dir /tmp/seamgpu --mode parity --scales 4,2,1    # 正确性
./build/seam_gpu_bench --dir /tmp/seamgpu --mode bench  --scales 4,2 --iters 50 > /tmp/bench.log
python3 report.py --logs /tmp/bench.log       # 重新生成 timing.csv / arch.png
```

`report.py` 默认读 `/tmp/bench_run1.log`、`/tmp/bench_run2.log`、`/tmp/bench_run3.log`、
`/tmp/bench_n1.log` 和 `/tmp/parity_all.log`；本 run 就是这些文件的产物。

## 环境与噪声

- Orin，cc 8.7，4 SM，7.8 GB 统一内存；CUDA 13.2（`/usr/local/cuda/bin/nvcc`）。
- 测速期间 GPU 空闲（`gpu.0/load` 0→9，`GR3D_FREQ 0%`），但 CPU 有 1–2 核被别的进程占满
  （疑似 `encode-probe`），与 GPU 共享 DDR 带宽 → A 段（纹理采样）数字偏保守。
- 重复测量：N=4 三轮、N=2 两轮、N=1 一轮，所有阶段 p50 漂移 ≤1%（p95−p50 ≤3%），
  噪声本就很小，故未再「隔 2 分钟」补测。
