# 20261204-1405_geom_v1 — 3072×768 柱面 LUT 候选重建

用 `Calibration/2027-12-4_1_1840`（ROI offset 616,104，cx=882.82）的 4 路标定，按
`src/lut.cpp` 的 `buildCylindricalLut` 单一公式重生成的**全幅一致**柱面 LUT，
用于验证并替代"下半幅被拉伸"的旧 LUT（见 `../docs/03-geom-audit.md`）。

**状态：候选版本，尚未接入 live 配置。** 目录自包含：不软链任何旧文件。

## 目录

```
camera_0..3/
  intrinsics.yml   # 标定原始输入（逐字节复制）
  extrinsics.yml
  lut.bin          # 3072×768 PLUT v1, mapx/mapy float32, 18,874,392 B
  weight.bin       # 3072×768 PWGT v1, 单平面 float32, 9,437,208 B
manifest.json      # 输入/输出 sha256、覆盖、密度、与旧 LUT 差异、A/B 元数据
src/build_geom_v1.py  # 从 yml 重建 weight.bin + manifest 的脚本
```

## 复现

```bash
cd /home/a1/hik-4/hik-quad_gpu
./build-09-a/tools/lut_gen \
  --calib ../Calibration/2027-12-4_1_1840 \
  --out   ../avm_pipeline/20261204-1405_geom_v1 \
  --width 3072 --height 768 --sigma 35 --fov 360

cd /home/a1/hik-4/avm_pipeline
python3 20261204-1405_geom_v1/src/build_geom_v1.py \
  --calib ../Calibration/2027-12-4_1_1840 \
  --old-lut ../Calibration/2027-12-4_1_1840 \
  --out 20261204-1405_geom_v1 --outdir output/20261204-1405_geom_v1
```

`lut_gen` 写 `intrinsics.yml` / `extrinsics.yml` / `lut.bin`；脚本用**几何光轴夹角**
重写 `weight.bin`（`softmax(-angle/8°)` + 1e-3 截断 + 补覆盖，见 manifest 的
`weight_scheme`），并重算 manifest 的统计字段。

## 参数与几何

| 项 | 值 |
|---|---|
| focal | 3072 / 2π = 488.924 px |
| 水平视场 | 360° |
| 垂直视场 | y=±384 → 俯仰 ±38.11° |
| 水平采样 | 8.53 px/deg（旧 2048×512 为 5.69 px/deg） |
| 源/全景 Jacobian（行中位） | 0.847（底）…1.698（地平线附近） |
| 覆盖 | 1 摄 22.27%，2 摄 77.18%，3 摄 0.56%（含 <0.2% 边缘权重） |
| weight 和 | 恒为 1.0 |

## 与旧 LUT 的关系

旧 `Calibration/2027-12-4_1_1840` 的 3072×768 是 2026 年 2048×512 的 1.5× 上采样再
x−76 平移（逐像素验证，差值 0.00）。其第 391 行以下（2048 版第 256 行以下）来自
旧文件裁剪，几何错误。本目录行 0‑391 与旧 LUT 逐位相同（公共有效区 max|Δ|=0.0000），
行 392‑767 全部重算：mapx/mapy 相对旧值 p99≈117/121 px，底行 v 从 402 变为 532
（俯仰从 48.49° 回到真值 38.11°，少看约 10.4° 地面）。完整每 32 行表见
`../output/20261204-1405_geom_v1/density_by_row.csv`。

## 已知事项

1. **取景变化**：垂直只到 ±38.11°，旧"拉伸版"底部到 ≈48.5°。需要更多地面可另建
   3072×1166（focal 不变 → ±50°），不要在本目录上改。
2. **fold-back 保留**：当前 `buildCylindricalLut` 用畸变半径 `theta_d` 与
   `fold_radius` 比较（而非 θ），90°–150° 背向光线被回卷判为有效（cam0 55.7 万像素）。
   它们的 `weight.bin` 为 0，所以拼接时不参与；但只读 lut.bin 的消费者会采到。
   未做 mask，以保持与 `lut_gen` 输出一致（详见 manifest `foldback_note`）。
3. **权重角度来源**：不使用 `tools/lut_weight_ramp.py` 的 `field_angle()` 反解，
   改用 extrinsics 的几何夹角——反解会把上述回卷像素解成小角度，导致错误的相机
   主导（`build_geom_v1.py` 中有注释说明）。

## A/B 验证（静帧 `hik-quad_gpu/data/audit-1840`）

```bash
./build-09-a/hik_quad_stitch --calib ../Calibration/2027-12-4_1_1840_ramp8 \
  --input data/audit-1840 --out .../20261204-1405_geom_v1_ab_old.png
./build-09-a/hik_quad_stitch --calib ../avm_pipeline/20261204-1405_geom_v1 \
  --input data/audit-1840 --out .../20261204-1405_geom_v1_pano_new.png
```

上半幅像素完全一致（mean|Δ|=0.0），下半幅 mean|Δ|=21.2（p99=139）；旧图在门/箱子、
椅腿、桌沿处出现上下半幅错位造成的双影，新图消失。LUT 差值热图见
`../output/20261204-1405_geom_v1/diff_mapx.png` / `diff_mapy.png`（上半幅全 0）。
