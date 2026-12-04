# avm_pipeline — 四路环视画面合成（标定资产 · 融合方案 · 验收）

本仓库是四路鱼眼环视（3072×768 / 3072×1166 柱面全景）的**画面合成工程**：
生成给实时运行时用的 LUT / 融合权重 / 接缝掩膜 / 光度增益，并给出可复算的验收证据。

- **运行时**在另一仓库 `hik-quad_gpu`（C++/CUDA，Jetson Orin NX）：它只消费本仓库某个 `<run_id>/` 目录作为 `calibration_dir`。
- 本仓库只负责两件事：**生成什么给运行时用** + **怎么证明它更好**。

---

## 1. 交付候选（这是什么/该用哪个）

| 编号 | run_id | 画布 | 内容 | 运行时实测 |
|---|---|---|---|---|
| **备选方案 1（推荐）** | `20261204-2200_alt1n16_v1` | 3072×768，vFOV ±38.15° | 几何修正 LUT + 逐相机 BGR 增益 + DP 接缝（增益后重解）+ 羽化 **N=16** | GPU `stitch` p50 **19.78 ms**，`pairs_failed=0`，health=healthy |
| **备选方案 2** | `20261204-2030_vfov_v1` | 3072×1166，vFOV ±50.0° | 同上几何+增益+接缝（N=16），画布加高，上下各多 11.9° | GPU p50 **13.34 ms**（bench，+22.9%） |
| 参照/回滚 | `20261204-1405_geom_v1` | 3072×768 | 只修几何（σ 软权重 ramp8），**无增益** | 用于对照与重新生成权重 |
| 旧版对照 | `hik-quad_gpu/Calibration/2027-12-4_1_1840` | 3072×768 | 出厂 LUT（σ=35° 软权重） | 双影带 50%，作为基线 |

三者差别（同一帧同机位，`output/20261204-2145_compare_v1/`）：

- 出厂 → `geom_v1`：门框/纸箱/椅腿的**双影消失**（根因是 `src/geom.py` 原先的 `_project()` 没有用外参平移 `T_cw`，上下半幅还用了两套公式）。
- `geom_v1` → `alt1n16`：相机间 18% 亮度差被消掉，缝从"50% 宽双影带"变成"一条锐边"。
- `alt1n16` → `vfov`：内容不变，多出上下各 11.9°（下部是地面）。

### 已知上限（别再重复试这些）
1. **近距视差不可消除**：四相机光心构成 **271×357 mm 矩形**，1 m 处未校正视差 **132–175 px**。无深度图时，`geom` 只能修"几何一致性"，修不了"同一物体在两路里的错位"。碗面/代理面（`output/20261204-2020_proxy_v1`、`output/20261204-2115_proxyrow_v1`）已证明：单深度面天花板 = 残差中位 −24%，逐行剖面也只对"深度随方位近似不变"的 2/4 条缝有效。
2. **缝上 10–40 灰的软亮度过渡不是融合算法能修的**：`output/20261204-2110_band_v1`（2 频段融合，8 组参数）确认大头是 **cam2 门口 255 削顶 + 内容差**；低频混合反而把邻相机内容搬过来（M7 ×13.9）。
3. 三种光度模型（径向暗角 PVIG、4×4 2D 场 PFLD、多频段）都没过门槛，详见 `docs/04-experiments.md`。

---

## 2. 快速开始

```bash
# 用某一路 1840×1840 输入目录（4 张 png）离屏拼一张
hik-quad_gpu/build-09-a/hik_quad_stitch \
  --calib      /home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1 \
  --input      <4 张 png 的目录> \
  --out        /tmp/out.png

# 实时（需要相机或回放素材）
hik-quad_gpu/build-09-a/hik_quad_live \
  --config hik-quad_gpu/config/live-avm-3072x768.json   # 已指向备选方案 1
  --source replay --replay-dir <四路 mp4 目录> --replay-mode videos --duration 5
```

注意：`hik_quad_stitch` **不读 `gain.json`**（`hik_quad_live` 才读）。离屏复核必须先把增益烘进输入帧，
用 `camera_k/gain.json` 的 3×256 表（`srgb_round(clamp(g_lin*linear(v/255)))`，BGR 顺序），否则会以为增益没生效。

### 重新生成一个版本

```bash
python3 tools/avm_build.py geom    --calib <标定目录> --out <新run> --width 3072 --height 768
python3 tools/avm_build.py weights --calib <新run> --out <新run> --N 16          # DP 接缝 + 羽化
python3 tools/avm_build.py gain    --calib <新run> --frames <帧目录> --out <新run>
python3 tools/avm_build.py selfcheck <新run>
```

---

## 3. 验收协议（2026-12-04 起）

**主判据**（看最终合成图）：

| 指标 | 含义 | 工具 |
|---|---|---|
| `M7` 双影残留 | 输出与"该像素最优单相机全景"的近似偏差（p50/p95） | `src/metrics.py` |
| `M3c` 几何对应残差 | 缝上先求"同一物理点"的亚像素位移，再看残差（`shift_p50 / resid_best / explained_frac`） | `src/seam_m3c.py` |
| `M3.onpath` | 沿缝逐行的刀口台阶（p50/p95/`>30 灰`行数） | `src/metrics.py` |
| 目检 | 4 条缝 1:1×2 + 线缆/门框/移动物体穿缝 | `output/*/` |
| 时序稳定性 | 静止段连续 100 帧，缝两侧 ±32 px 的逐列时间标准差 | `output/20261204-2235_accept_real_v1/` |

**辅助指标**（不要单独用作结论）：`M1 / M1* / M2` 只读"权重 + 单相机渲染"，
**完全不读最终合成图** —— 任何保留原权重的改动都会"零变化通过"。`M3a / M3b / ΔE` 已退出验收门槛
（它们比的是"两台相机看不同场景点"，数学上不可达，见 `docs/01-metrics.md` §12）。

**帧集**：`data/audit-1840/`（亮场静帧）+ `data/replay/fullres_frames/`（3072×2048 全幅，需裁 ROI 616/104）
+ **实拍 8 帧**（`data/20261204-1730_motion_v1`，源帧 30/120/650/820 静止段、200/400/480/573 运动段）。
M6（PSNR）必须固定真值权重：`--ref-weights 20261204-1405_geom_v1`。

---

## 4. 命名规则（所有版本/产物必须遵守）

    <run_id> = YYYYMMDD-HHMM_<tech>_v<N>

- `YYYYMMDD-HHMM`：生成时刻，Asia/Shanghai，24h 制，例 `20261204-1410`
- `<tech>`：技术标签，小写 ASCII，允许 `-` 连接多个（≤24 字符）
- `v<N>`：同一技术第几版，从 1 开始

`<tech>` 词表（新增请先登记，不要临时造同义词）：`base`（基线 σ=35°）、`ramp`（窄斜坡）、`gain`（光度）、
`seam`（接缝/羽化）、`geom`（几何重生成）、`dp`（外参平移）、`depth`（深度分层）、`alt1n16`/`vfov`（候选标签）、
`proxy`（代理面）、`band`（多频段）、`field`/`vignette`（增益场/暗角）、`accept`（验收）。

产物：`output/<run_id>/<run_id>_<desc>.<ext>`。

## 5. 目录布局

```
avm_pipeline/
├── README.md                 本文件（总览 + 方案登记 + 坑）
├── latest.json               当前推荐版本指针（primary / alternate_1 / alternate_2）
├── history.md                版本流水
├── docs/                     规格、调研、复盘、验收口径
├── src/                      生成器与评测代码（可复用）
├── tools/                    CLI（avm_build / avm_eval / avm_proxy / avm_photometric）
├── <run_id>/                 一个版本 = 一个自包含目录
│   ├── manifest.json         run_id / 时间 / 来源 / 参数 / 结构自检 / 校验和
│   ├── README.md             这一版做了什么、为什么、怎么复现
│   └── camera_0..3/          intrinsics.yml extrinsics.yml lut.bin weight.bin gain.json
└── output/<run_id>/          证据（报告/指标/CSV；大图与视频不入库）
```

硬性要求：
1. **版本目录自包含**：拷到别处、`calibration_dir` 指过去就能跑；**不要用软链**。
2. 产物文件名以 `<run_id>_` 开头。
3. 每版必须带 `manifest.json` 与结构自检（`max|Σw−1|`、空洞数、`weight>1e-6 但 map<0` 的像素数、覆盖率）。
4. 运行时只吃 `<run_id>/`；不改它的几何/融合语义就不用动 C++。

## 6. 与运行时的接口

`hik-quad_gpu` 的 live 配置 `calibration_dir` 指向本仓库某个 `<run_id>/`；目录内
`camera_N/{intrinsics.yml,extrinsics.yml,lut.bin,weight.bin}` 与原标定目录同构，
`camera_N/gain.json`（可选，3×256 8-bit 表，`BGR` 顺序）缺失时按恒等处理。
运行时有启动期硬门禁：magic/version/尺寸、`Σw≈1`、`weight>1e-6 ⇒ map≥0`，任一不过直接拒绝启动。

## 7. 踩过的坑

1. **`hik_quad_stitch` 不读 `gain.json`**（live 才读）；离屏复核要自己先烘增益。
2. **`hik_quad_capture` 只认 `config/default.json` 的 schema**；`offset_x/offset_y` 必须写在 `defaults` 里，缺省 0（不写就等同不裁剪，LUT 全错位）。
3. **`avm_build.py geom` 会覆盖目标目录里已有的 `lut.bin`**；重生成请换新目录。
4. **weights 必须在首次归一化前乘 map 有效性掩膜**，否则留 `weight>1e-6 但 map=-1` 的泄漏像素（曾 105,970 个），运行时门禁会拒绝启动。
5. `metrics.py --baseline` 会抢占 `--ref-weights`（并可能重写 baseline 的 metrics.json），跑分二选一。
6. 相位相关/ORB 在"灯开关变化 + 有人走动"的实拍对上不可信（resp 0.003–0.03），别用来判断位姿。
7. 出厂 `geom_v1` 的 `cam0/cam3` LUT 接受折返（`theta_c>90°` 但 `theta_d≤fold_radius`）像素，但 `weight=0`，从未参与渲染；只读 `lut.bin` 的第三方 consumer 要自己按 `weight` 过滤。
8. 全景是 **y 向下**：row 0 = 天花板，row 767 = 地面，地平线在 383.5/384.5（写"地面侧"判断时容易搞反）。
9. `render.save_panorama()` 用无扩展名临时文件，会抛 `could not find a writer`（已知未修，绕开即可）。

## 8. 版本登记表

| run_id | 类型 | 做了什么 | 结论 |
|---|---|---|---|
| `output/20261204-1400_base_v1` | 产物 | 现状基线全景 + 指标冻结 | 基线：双影带 50%、M2 38% |
| `20261204-1405_geom_v1` | 版本 | 3072×768 单公式几何 LUT（±38.15°），修上下半幅不一致 | 通过 geom 全部自检 |
| `20261204-1512_gain_v1` | 版本 | 逐相机全局 BGR 增益（远场重叠带 LS） | 采用 |
| `output/20261204-1527_seamgain_v1` | 产物+版本 | 增益后重解 DP 接缝 + 羽化 N=16 | 备选方案 1 的接缝来源 |
| `20261204-1755_final_v1` | 备选（旧） | 同上，羽化 N=32 | 已被 N=16 取代（成对带内 M1 3.3× 更差） |
| **`20261204-2200_alt1n16_v1`** | **备选方案 1** | 几何+增益+DP 接缝+羽化 N=16 | 运行时已接入 |
| **`20261204-2030_vfov_v1`** | **备选方案 2** | 3072×1166，vFOV 100.03° | 共同视场指标不退化 |
| `output/20261204-1545_gain_v2` | 尝试 | 径向暗角 PVIG | 否决（M1* 变差） |
| `output/20261204-1615_field_v1` | 尝试 | 4×4 2D 增益场 PFLD | 否决（两套数据系数矛盾） |
| `output/20261204-1650_photometric_v3` | 诊断 | 修 far/no-far 掩膜 bug 后重估 | 平滑场无解 |
| `output/20261204-2020_proxy_v1` | 尝试 | 代理面（碗）重投影，单 h | 机制确认、参数不足（−24% 中位） |
| `output/20261204-2115_proxyrow_v1` | 尝试 | 逐行深度剖面 | 2/4 缝有效，但换场景失效 → 不进主方案 |
| `output/20261204-2110_band_v1` | 尝试 | 2 频段 Laplacian 融合 | 否决（搬内容，M7 ×13.9） |
| `output/20261204-1610_eval_v1` | 产物 | 六候选统一指标表 | 历史数字来源 |
| `output/20261204-1740_motionab_v1` | 产物 | 实拍运动 A/B（运行时逐帧） | 双影消失 |
| `output/20261204-2235_accept_real_v1` | 产物 | **实拍帧集验收**（指标 + 时序稳定性 + 跨缝） | 见其 README |

## 9. 方案登记（截至 2026-12-04 22:30）

| 编号 | run_id | 状态 | 说明 |
|---|---|---|---|
| **备选方案 1（主用）** | `20261204-2200_alt1n16_v1` | 已接入运行时 | 结构自检全绿，replay 56 帧 `pairs_failed=0`、GPU p50 19.78 ms、GAIN 生效 |
| 备选方案 1（旧，N=32） | `20261204-1755_final_v1` | 保留回滚（二进制不入库） | 唯一差别羽化 32；成对带内 M1 3.90→12.88 |
| **备选方案 2** | `20261204-2030_vfov_v1` | 备选（1166，GPU 13.34 ms p50） | 共同视场指标不退化；配置 `hik-quad_gpu/config/live-avm-1166.json` |
| 折中点 978 | — | 未构建 | ±45.0°，估算 GPU 11.86 ms（+9.3%） |
| 主方案 | — | 待定 | 用户 2026-12-04 21:59 反馈 C/D/E 均可；二轮方向已评估完（G3 不可行、P1 否决、1166 可行） |
