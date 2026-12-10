# seam_gpu_proto — 逐帧求缝的 CUDA 原型（独立，不接入运行时）

自包含的最小复现包：把 `avm_pipeline/src/seam.py` 的求缝流程（remap → 代价图 → DP → 逐行偏移/权重）
搬到 GPU，只测耗时与正确性。**不改 `hik-quad_gpu/`、不碰已有 run 和 `src/*.py`。**

## 输入从哪来

`prep_inputs.py` 一次性导出到 `/tmp/seamgpu`（约 7 s，约 200 MB）：

| 文件 | 内容 |
|---|---|
| `gray_c{0..3}.f32` | 4 路 1840×1840 灰度（uint8 → float），GPU 侧建 tex2D 纹理 |
| `N{n}/mapx_c{k}.f32`, `mapy_c{k}.f32` | PLUT 的采样坐标，按 N 分块均值下采样（无效=-1） |
| `N{n}/valid_c{k}.u8` | LUT 有效掩码（下采样后仍有效的块） |
| `N{n}/warp_c{k}.f32` | CPU `cv2.remap` 的参考灰度（A 段对照） |
| `N{n}/lo_s{s}.i32`, `hi_s{s}.i32`, `xeq_s{s}.f32` | 每条缝每行的走廊边界与静态缝列（已 /N） |
| `N{n}/bcorr_s{s}.u8` | 走廊掩码（band） |
| `N{n}/ecorr_abs_s{s}.f32` | `\|I_a−I_b\|` 走廊能量（CPU，参考公式） |
| `N{n}/ecorr_grad_s{s}.f32` | `0.4Êc+0.4Êg` 走廊能量（带内 p5/p95，CPU） |
| `N{n}/ref_abs_s{s}.f32`, `ref_grad_s{s}.f32` | **未修改**的 `seam.solve_seam` 在同一能量上的路径（参考） |

源数据：`avm_pipeline/20261204-1405_geom_v1/camera_{k}/lut.bin`（PLUT）、
`hik-quad_gpu/data/audit-1840/cam{k}.png`、`avm_pipeline/20261204-2200_alt1n16_v1/seam_paths.npy`。
n ∈ {1,2,4}；1/4 网格 h=192 w=768 corridor=24，1/2 是 384/1536/48，1/1 是 768/3072/96。

## 编译与运行

```bash
cd avm_pipeline/tools/seam_gpu_proto
python3 prep_inputs.py                       # 只需一次
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j4

./build/seam_gpu_bench --dir /tmp/seamgpu --mode parity --scales 4,2,1   # 正确性
./build/seam_gpu_bench --dir /tmp/seamgpu --mode bench  --scales 4,2 --iters 50  # 测速
python3 report.py                            # 汇总成 output/<run>/ 下的 csv/png
```

参数：`--dir` 输入目录、`--mode parity|bench|all`、`--iters`、`--scales 4,2,1`。
输出是行式记录：`DEVICE,...`、`SCALE,...`、`TIMING,<stage>,<N>,<seams>,<p50>,<p95>,<iters>,<note>`、
`PARITY,<check>,n=..,max=..,mean=..,p95=..,gt0.5=..,gt1=..`。

## 四个阶段

- **A**：`remap_gray_kernel`，每相机一个 grid.y 切片，`tex2D` 双线性在 `map/N` 处采样 1/N 网格灰度 + valid。
- **B**：`hist_kernel`（带内 p5/p95，Ec 256 线性 bin、Eg 1024 log bin，shared atomic）→
  `hist_finalize_kernel`（分位数 + 反量化）→ `combine_kernel`（`abs` 或 `0.4Êc+0.4Êg`，写进走廊列）。
- **C**：`dp_kernel`：**一条缝一个 block**，列方向并行、行方向串行；D 值放 shared 双缓冲，
  每行 2 次 `__syncthreads`；thread 0 回溯后做与参考相同的 `median9 → MA9 → clip`（`filter_kernel`）。
  另有 `dp_warp_kernel`（4 条缝 = 4 个 warp，1 个 block/1 SM）作为对照，实测更慢，保留作证据。
- **D**：`offsets_kernel`（768×4 int16，行按 `r*768/full_h` 取整行路径、`×N` 回全景列）+
  `band_weights_kernel`（只重写缝两侧 ±feather 的羽化带）与 `fill_weights_kernel`（整块重填）对照。

计时：`cudaEvent` 包住单次 launch，预热 8 次，50 次取 p50/p95；每阶段单独计时，另有端到端组合。
GPU 是 Orin（4 SM），`nvidia-smi` 的 util/mem 在该 iGPU 上返回 N/A，用
`/sys/devices/platform/gpu.0/load` 和 `tegrastats`（`GR3D_FREQ`）判断占用。

## 结果

见 `avm_pipeline/output/20261210-1450_seamgpu_v1/`：`*_report.md`（结论与接线方案）、
`*_timing.csv`、`*_parity.md`/`*_parity.csv`、`*_arch.png`、`manifest.json`。
