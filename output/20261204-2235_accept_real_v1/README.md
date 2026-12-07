# 20261204-2235_accept_real_v1 — 实拍素材验收（A/B/C）

**一句话：以后验收就用这套“实拍 8 帧（4 静 + 4 动）+ audit/fullres”流程，不要再用合成图/单帧素材代替实拍。**

自包含目录：三版 run 与素材在下方固定路径时，拷走本目录即可复跑。

## 版本

| 标签 | 路径 | 说明 |
|---|---|---|
| A | `Calibration/2027-12-4_1_1840` | 旧版 σ35 软权重，不加增益 |
| B | `avm_pipeline/20261204-2200_alt1n16_v1` | 3072×768，geom+gain+DP seam N=16 |
| C | `avm_pipeline/20261204-2030_vfov_v1` | 3072×1166，N=16；只比共同视场 rows 199..966 |

真值 M6 固定 `avm_pipeline/20261204-1405_geom_v1`；素材 `avm_pipeline/data/20261204-1730_motion_v1`（4×1840×1840, 10 fps, 900 帧）。

## 固定帧集（验收口径）

| 段 | 源帧 |
|---|---|
| 静止 | 30, 120, 650, 820 |
| 运动 | 200, 400, 480, 573 |
| 时序 | 600–699（100 帧，静止） |

## 复跑

```bash
cd /home/a1/hik-4/avm_pipeline
python3 output/20261204-2235_accept_real_v1/20261204-2235_accept_real_v1_collect.py prepare metrics
python3 output/20261204-2235_accept_real_v1/20261204-2235_accept_real_v1_finish.py temporal
python3 output/20261204-2235_accept_real_v1/20261204-2235_accept_real_v1_finish.py motion
python3 output/20261204-2235_accept_real_v1/20261204-2235_accept_real_v1_finish.py figures
python3 output/20261204-2235_accept_real_v1/20261204-2235_accept_real_v1_report.py
# 重跑时序渲染：TEMPORAL_FORCE=1 python3 ..._finish.py temporal
```

耗时（本机 aarch64，共享负载下）：metrics ~12 min；temporal ~8 min；motion ~3 min；figures ~30 s。内存：单帧 4×1840×1840×3 ≈ 40 MB，时序只累加 sum/sumsq，从不缓存 900 帧。

**取帧规则**：一律顺序 `grab/retrieve`；mp4v 随机 seek 会偏 1–2 帧，`frames.json.seek_check` 是校验记录，正式帧不靠 seek。

## 期望值范围（同一素材/同一 run 下）

| 指标 | A | B | C |
|---|---|---|---|
| M7.resid p95（静/动） | 26–38 | 0 | 2.1–2.6 |
| M2.frac | 32–46% | 0.3–0.6% | 0.8–1.2% |
| M6.psnr（静/动） | 16.4–22.2 | 22.0–25.7 | 21.1–25.5 |
| M3c.shift_p50 | 62–71 | 62–82 | 54–86 |
| temporal full std 中位 | ~1.27 | ~1.58 | ~1.56 |
| temporal 缝带 col std 中位均值 | ~1.12 | ~1.56 | ~1.48 |
| 跨缝 split（可信样本 f450） | — | ~26 px | — |

超出这些范围先查帧集/渲染路径是否一致，再怀疑版本。

## 交付物

见 `20261204-2235_accept_real_v1_report.md` §8。`manifest.json` 记录 run_id、inputs、files+sha256。

## 已知注意

- M1/M1*/M2 是权重派生，不看合成图；排序用 M7/M3c/M3.onpath + 目检。
- M3a/M3b 已退出门槛（比较的是不同场景点）。
- A 的双影是软融合近距视差，不是 LUT 生成问题；seam2（cam2/cam1 门区）三版都最差。
