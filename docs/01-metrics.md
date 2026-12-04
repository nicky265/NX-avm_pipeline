# 统一评测指标 M1–M6：公式级定义与参考伪代码

| 项 | 值 |
|---|---|
| 文档编号 | 01-metrics（配套 `01-optimization-spec.md`） |
| 状态 | 冻结 v1.0 |
| 日期 | 2026-12-04 |
| 用途 | 供 `avm_pipeline/src/metrics.py` 直接翻译成 Python；**所有版本、所有实现、所有 A/B 图都只认这一套** |
| 输入契约 | 一个 run 目录（`lut.bin`/`weight.bin`/`gain.json`）+ 一批冻结帧；缺 `metrics.json` 的版本不参与比较 |

本文所有公式与 `01-optimization-spec.md` 的符号一致：`W,H` 输出尺寸，`focal = W/2π`，`θ(x) = (x+0.5−W/2)/focal`，`φ(y) = atan(((y+0.5)−H/2)/focal)`，`d = (cosφ·sinθ, sinφ, cosφ·cosθ)`，`θ_k = acos(R_cw,k e_z · d)`，`w_k` 为 LUT 权重（跨相机已归一，`Σw=1`）。

---

## 0. 通用约定（先读，全部指标共用）

### 0.1 域与精度

- 全部中间量 `float32`（`dE2000` 内部用 `float64`）；**不做 8-bit 取整**，避免 1 灰阶量化把差值抹平。输出前只 `clip(0,255)`。
- 亮度 `Y = 0.114·B + 0.587·G + 0.299·R`（BT.601，与 `cv2.COLOR_BGR2GRAY` 一致）。
- 采样：与运行时 `CpuStitchEngine` 完全相同的双线性 + 上界夹取，见 0.3。指标必须与"运行时实际输出"可比，因此不允许换插值核（不用 Lanczos、不做超采样）。
- 随机性：只允许出现在 RANSAC/相位相关内部，且固定种子；同一输入两次运行 `metrics.json` 数值必须逐位相同（`np.float32` 求和顺序固定）。

### 0.2 输入

```python
run = RunDir(path)          # 读 lut.bin/weight.bin（PLUT/PWGT，24B 头，行优先 float32）
calib = read_calib(path)    # 每相机 K/D/R_cw/T_cw + circle_radius + fold_radius
frames = FrozenFrames(dir)  # camera_0..3 的 1840×1840 静态冻结帧（见 0.6）
gain = load_gain(run)       # 缺失 → 全部 g=1；含 per_camera[k].gain_bgr_linear
```

### 0.3 采样原语（必须与运行时一致）

```python
def sample(img: np.ndarray(Hs,Ws,C), mapx: np.ndarray(H,W), mapy: np.ndarray(H,W)):
    """返回 (val[H,W,C] float32, valid[H,W] bool)"""
    ok = (mapx >= 0) & (mapy >= 0) & (mapx <= Ws-1) & (mapy <= Hs-1)
    mx = np.minimum(mapx, Ws-1-1e-3)     # 运行时行为：上界夹取
    my = np.minimum(mapy, Hs-1-1e-3)
    x0 = np.floor(mx).astype(np.int32); y0 = np.floor(my).astype(np.int32)
    fx = (mx - x0)[...,None]; fy = (my - y0)[...,None]
    x1 = np.minimum(x0+1, Ws-1); y1 = np.minimum(y0+1, Hs-1)
    v = (img[y0,x0]*(1-fx)*(1-fy) + img[y0,x1]*fx*(1-fy) +
         img[y1,x0]*(1-fx)*fy     + img[y1,x1]*fx*fy)
    return v, ok
```

### 0.4 光度层（M1/M2/M3/M6 的唯一输入）

```python
def srgb_to_linear(c):   # c ∈ [0,1]
    return np.where(c <= 0.04045, c/12.92, ((c+0.055)/1.055)**2.4)
def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x*12.92, 1.055*x**(1/2.4) - 0.055)

def build_layer(cam_img, mapx, mapy, g_bgr):
    """增益在**线性域**乘，再编码回 sRGB[0,255]；g=1 时必须与直接采样差 ≤0.5 灰阶"""
    v, ok = sample(cam_img, mapx, mapy)
    lin = srgb_to_linear(v/255.0) * g_bgr[None,None,:]
    out = linear_to_srgb(lin) * 255.0
    return out.astype(np.float32), ok
```

> **口径说明**：像素融合（`P = Σ w·R`）在 sRGB 域做（运行时如此）。增益放线性域是为了物理正确（乘性关系），再编码回 sRGB 后融合，两者不冲突。

### 0.5 可靠像素（所有灰阶类指标的掩膜，逐路）

```python
def reliable(R):                       # R: float32 [H,W,3] 0..255
    Y = luma(R)
    mx = R.max(axis=2)
    return (Y >= 8) & (mx < 250) & np.isfinite(Y)
```
`reliable` 的补集叫 `excluded`；每个指标都要报 `excluded_frac`，超过 30% 时在 `flags` 里记 `high_exclusion`。

### 0.6 静态冻结帧（M1–M4/M6 唯一合法输入）

```python
def frozen_frames(dir, n_min=15):
    fr = [read(camera_k) for k in 0..3 for each frame]
    med = per_camera_pixelwise_median(fr)          # float32
    dev = fraction of pixels with |fr - med| > 2   # 单帧 vs 中值
    assert dev <= 0.01, "场景未冻结，重拍"          # 超过 1% 判无效
    return med
```
- 采集条件：三脚架固定、场景静止、四路 `ExposureAuto=Off`、`GainAuto=Off`、`BalanceWhiteAuto=Off`、同一触发/同一时刻缓存。
- 已知偏斜：`data/audit-1840/` 四路跨相机偏斜 37.65 ms，冻结场景下**无害**，允许直接使用；其 `meta.json` 的 `skew_ms` 原样写进 `metrics.json`。
- **动态集（运动物体、卷帘鬼影）不得进入本函数**，见 §8。

### 0.7 相机对的选择

```python
def top_pair(Wt):
    """Wt[H,W,4] 权重。返回 a,b (每像素两个最大相机的索引) 与其权重"""
    order = np.argsort(-Wt, axis=2)
    a, b = order[...,0], order[...,1]
    wa = np.take_along_axis(Wt, a[...,None], 2)[...,0]
    wb = np.take_along_axis(Wt, b[...,None], 2)[...,0]
    return a, b, wa, wb
```
三相机像素（237 px 量级）取权重前两名；一对一错时按此规则固定，避免不同实现选不同对。

### 0.8 参考带（固定分母，跨版本可比）

```python
def ref_band(calib, W, H, ramp_ref=8.0, w_min=0.05):
    """不依赖被测权重！只用几何：两路 softmax(ramp_ref) 权重都 ≥ w_min 的像素"""
    th = theta_field(calib, W, H)              # θ_k[H,W,4]
    w  = softmax_normalized(-th/deg2rad(ramp_ref))
    band = (np.sort(w,axis=2)[:,:,-2] >= w_min)   # 第二大的权重 ≥ 门限
    return band                                 # 3072×768 时约占 29.9%
```
`ref_band` 一经定义不许改（否则历史版本不可比）。换 `H` 时 band 的**比例**不变（权重只依赖角度），band 的像素数随 `W·H` 变。

### 0.9 等权缝（M3 用，独立于被测权重）

```python
def seam_locus(calib, W, H):
    """四条缝的逐行列位置 x_eq[H,4]，float32；用 01-optimization-spec §1.3 闭式：
       n = f_a - f_b; A,B = n_x,n_z; R=hypot(A,B); psi=atan2(B,A); C=-n_y*tan(phi)
       theta_seam = asin(C/R) - psi  （取靠近两相机方位角中点的一支）
       x = W/2 + theta_seam*focal - 0.5
    """
```
M3 必须用 `x_eq`（等权线），**不许**用被测版本的 argmax 边界或 DP 缝：否则"缝挪走了"会被当成"台阶变小了"，指标失去可比性。DP 缝的质量另由 M2/M6 反映。

---

## M1 双影能量（带内，按被测权重）

**定义**：在两路都参与融合的像素上，两路增益校正后亮度差的平均与 90 分位。

```
D(p)   = |Y_a(p) − Y_b(p)|,  a,b = 权重前两名
active = (w_a > 0.05) ∧ (w_b > 0.05) ∧ valid_a ∧ valid_b ∧ reliable_a ∧ reliable_b
M1.mean = mean_{active} D
M1.p90  = percentile_{active}(D, 90)
M1.n    = |active|,   M1.frac = |active| / (W·H)
```

伪代码：

```python
def M1(metrics_ctx):
    a,b,wa,wb = top_pair(Wt)
    Ra,ok_a = build_layer(frames[a], mapx[a], mapy[a], gain[a])
    Rb,ok_b = build_layer(frames[b], mapx[b], mapy[b], gain[b])
    D = np.abs(luma(Ra) - luma(Rb))
    act = (wa > 0.05) & (wb > 0.05) & ok_a & ok_b & reliable(Ra) & reliable(Rb)
    if act.sum() < 0.005 * W * H:
        return dict(mean=nan, p90=nan, n=int(act.sum()), flag="insufficient_active")
    return dict(mean=float(D[act].mean()), p90=float(np.percentile(D[act],90)),
                n=int(act.sum()), frac=float(act.mean()),
                excluded_frac=float(1 - act.mean()))
```

- **单位**：灰阶（0–255）。**方向**：越小越好。
- **采集**：静态冻结帧。**动态集禁止**。
- **读数注意**：带越窄，`act` 越小且留下的是"两路差最大"的那批像素（近缝处视差最大），所以 **M1 单独看会被窄带"惩罚"**（审计实测 p90 100→130）。它的作用是**保证窄带没有把最坏情况放大**，真实改善看 M1\*。

### M1\* 全景重影能量（固定分母，验收用）

**定义**：把"外来相机的内容泄漏量"按权重积分，除以固定的全景像素数（或固定的参考带像素数）。它对"带宽变窄"单调下降，且对"带内差变大"敏感，正好补 M1 的盲区。

```
ghost(p) = min(w_a, w_b) · D(p)                     # 真值取主用相机时，混入的另一路误差
M1*.pano = Σ_p ghost(p) / (W·H)                     # 单位：灰阶/全景像素
M1*.band = Σ_p ghost(p) / |ref_band|                # 单位：灰阶/带内像素
M1*.gate = M1*.band                                  # §4 门槛用这个
参考带外 ghost 恒为 0（min(w)=0），因此"带外记 0"自动成立
```

```python
def M1_star(ctx):
    g = np.minimum(wa, wb) * D
    g = np.where(reliable(Ra) & reliable(Rb) & ok_a & ok_b, g, 0.0)
    return dict(pano=float(g.sum()/(W*H)),
                band=float(g[ctx.ref_band].sum()/ctx.ref_band.sum()))
```

- **单位**：灰阶。**方向**：越小越好。
- **采集**：静态冻结帧。
- **自检**：两路常数 128/160、权重 0.5/0.5 时，`M1*.band = 0.5×32 = 16`；把权重改成 0.95/0.05 时 `= 0.05×32 = 1.6`，降 10 倍。

---

## M2 重影面积占比（按被测权重）

**定义**：两路权重都 >0.05、且增益校正后亮度差 >25 灰阶的像素占**全景**的比例。

```
M2 = |{p : w_a>0.05 ∧ w_b>0.05 ∧ reliable ∧ |Y_a−Y_b| > 25}| / (W·H)
```

```python
def M2(ctx):
    D = np.abs(luma(Ra) - luma(Rb))
    act = (wa>0.05) & (wb>0.05) & ok_a & ok_b & reliable(Ra) & reliable(Rb)
    bad = act & (D > 25)
    return dict(frac=float(bad.mean()), px=int(bad.sum()),
                frac_of_active=float(bad.sum()/max(act.sum(),1)))
```

- **单位**：%（占全景）。**方向**：越小越好。
- **门限 25 灰阶**：固定，不许按对比度自适应（否则版本间不可比）。
- **采集**：静态冻结帧。
- 审计基线：`0.42 × 49.8% ≈ 20.9%`（下界，因为 >0.05 的带比 >0.25 的带宽）。

### M2\* 潜在重影面积（场景不变性检查）

**定义**：不看权重，只看几何上"两路能同时看到且在参考带内"的区域里 `D>25` 的比例。

```
M2* = |{p ∈ ref_band : reliable ∧ |Y_a−Y_b| > 25}| / |ref_band 内 reliable 像素|
```

- **用途**：它是场景 + 几何的属性，**同一批帧上跨权重版本必须几乎不变**（相对差 ≤1%）。若变了，说明帧/几何/增益变了，A/B 无效。
- 不进验收门槛，只作有效性断言。

---

## M3 接缝台阶

**定义**：沿等权缝法向，两侧窗口的亮度相对差（%）与 Lab ΔE2000。法向近似水平（缝倾斜 1–2°，水平偏移与法向夹角 <3.5%，可忽略）。

### 窗口

对每行 `r`（`x_s(r) = x_eq(r)` 有效时），窗口宽 `Wk = 16`：

```
L 窗口：列 ∈ [x_s − k − Wk/2, x_s − k + Wk/2)   （全景列取模，环绕）
R 窗口：列 ∈ [x_s + k − Wk/2, x_s + k + Wk/2)
k_a = 16          （M3a：台阶）
k_b(r) = max(24, floor(half_band(r) − 12))  （M3b：总差；让 16 px 窗口整体落在带内、离带边 4 px）
```

`half_band(r)`：该行参考带 `[lo_r, hi_r]` 的半宽 `(hi_r − lo_r)/2`；带外行跳过。

> **⚠ 口径缺陷（2026-12-04 修订，必须读）**：`L/R` 两个窗口取的是**同一列坐标附近**的
> 全景像素，而缝两侧来自**不同相机**，同一全景列在两个相机里对应的是**不同的物理点**。
> 1.5 m 地面处 ±16 px 窗口横跨约 190 mm、3 m 墙面处约 375 mm（见 M3c 实测：本场景
> `(2,1)` 缝门框处两路同一物理面片相距 **~70 px**）。因此 `M3a/M3b` 的差值 = 台阶 + 视差，
> 两项无法分离；此前三次"光度场"拟合补不掉，是因为它们本就在解一个不存在的平滑光度场。
>
> **裁决**：`M3b` **已退出验收门槛**（`deprecated_as_gate: true`），只作诊断输出；
> `M3a` 保留为诊断。验收改用 **`M3c`（几何错位/光度分离）+ `M3.onpath`（刀口锐度）** 组合。

### 计算

```
（逐行，窗口内只取 reliable 且 ok 的像素；可靠像素 <8 个则跳过该行）
Ȳ_L, Ȳ_R = 窗口内 Y 的均值
rel(r)   = (Ȳ_R − Ȳ_L) / (0.5·(Ȳ_R + Ȳ_L))          # 有符号相对差
step(r)  = 100 · |rel(r)|                            # %
ΔE(r)    = ΔE2000(mean_Lab(L 窗口), mean_Lab(R 窗口))
M3a.step  = median_r step(r);  M3a.p95 = percentile(step, 95)
M3a.dE    = median_r ΔE(r)
M3b 用 k_b(r) 重复一遍 → M3b.step / M3b.dE
```

```python
def M3(ctx, k_mode):
    for r in rows:                                   # 4 条缝 × H 行
        xs = seam[r, s]
        if k_mode == "b":  k = max(24, int(half_band[r] - 12))   # 窗口外沿 = half_band-4
        else:              k = 16
        Lc = np.arange(round(xs)-k-8, round(xs)-k+8) % W
        Rc = np.arange(round(xs)+k-8, round(xs)+k+8) % W
        yl, ok_l = gather_reliable(Y, r, Lc); yr, ok_r = gather_reliable(Y, r, Rc)
        if min(ok_l.sum(), ok_r.sum()) < 8: continue
        step[r] = 100*abs(yr.mean()-yl.mean())/(0.5*(yr.mean()+yl.mean()))
        dE[r]   = deltaE2000(mean_lab(Lab, r, Lc), mean_lab(Lab, r, Rc))
    return median/p95
```

- **单位**：`%`（相对均值）与 `ΔE2000`（无量纲）。**方向**：越小越好。
- **两分量**：`M3a`（k=16）测"可见台阶"，`M3b`（k=带半宽−12）测"总光度差"。宽过渡会把总差摊平而 M3a 偏小，所以两个都要报、都要卡。
- **采集**：静态冻结帧。
- **边界**：
  - 窗口跨越全景左/右边界时**按模取列**（全景是 360°，必须环绕）。
  - 窗口压到相机足印外（`ok=0`）时只用剩余可靠像素；不足 8 个跳过该行。
  - `Ȳ_R + Ȳ_L < 1`（全黑）→ 该行跳过（除零保护）。
  - 所有行都被跳过 → `NaN` + `flag="no_valid_seam_rows"`。
- **诊断（不进门槛）**：`M3.hard` = 逐行 `|Y(x_s+3) − Y(x_s−3)|` 的 p95，用来抓"硬边"（羽化太窄 + 增益错时的典型症状）。

### M3.onpath 刀口可见度（硬缝版主指标）

沿**实际缝线**（`seam_paths.npy` 存在时用其 `(H,4)` 列，否则退回闭式 `x_eq(h)`）逐行取缝两侧最近的相邻列 `x_left`、`x_right`：

```
jump(r)  = |Y(r, x_right) − Y(r, x_left)|            # 最近两列，不做窗口平均
g(r)     = mean_{c∈[x_c−16, x_c+16]} |Y(r, c+1) − Y(r, c)|
ratio(r) = jump(r) / g(r)                            # >3 视为突兀
```

- 只统计两列都 `ok` 且 `reliable` 的行；`g(r)<1e−6` 的行不参与 `ratio`。
- 输出：`step_p50/p75/p95/step_max`、`rows`、`rows_gt30`（台阶 >30 灰）、`frac_rows_gt30`、`grad_ratio_p50/p95`、`abrupt_rows/abrupt_frac`（ratio>3）。
- **方向**：越小越好。硬缝版必须报；软缝/宽羽化下它应自然变小。

---

### M3c 缝上几何对应点残差（新主指标）

**定义**：在每条缝上**逐行**做局部几何对齐，再比残差——即"先找同一物理点，再比亮度"，
而不是在同一个全景列上比两个不同物理点（M3a/M3b 的错误）。

**逐行算法**（实现：`avm_pipeline/src/seam_m3c.py: estimate_row_shift`，由 `metric_M3c` 汇总）：

```
r  = 行号；xc = seam[r, s]                       # 该行缝的列坐标（seam_paths 或闭式 x_eq）
φ  = atan((r + 0.5 − H/2) / focal)              # 行 → 俯仰角，用于 near/far 分组
A  = Ya[r−hr : r+hr+1, wrap(xc−hc : xc+hc+1)]   # 相机 a 的核心窗，hc=24, hr=5
V  = oks & map_valid & (Y≥8) & (Y<250)          # 严格 valid、不饱和、不极暗
搜索 s = (dx, dy) 使 mean|A − Yb(r+dy, xc+dx 处同尺寸窗)| 最小：
    - dx ∈ [−96, 96]、dy ∈ [−24, 24]，SSD（cv2.matchTemplate TM_SQDIFF）一次给全部 dx 响应；
    - 抛物线亚像素（x），y 方向在粗网格 ±6 px 内按 1 px 用 MAD 细化再抛物线（±0.5 px）；
    - 残差一律用 **mean absolute difference**（灰阶），SSD 只用于定位，避免增益/偏移把位移带偏。
resid_zero = mean|A − Yb(同列, 无位移)|          # = M3a/M3b 风格的同列比较
resid_best = mean|A − Yb(位移 s* 后)|           # 几何对齐后的残差
explained  = 1 − resid_best / resid_zero         # 位移能解释掉多少差异
```

**输出**（`metrics["M3c"]`，含 `per_seam` 每缝一份）：

| 字段 | 含义 |
|---|---|
| `shift_p50/p90`、`near_*`、`far_*` | `|s*|`（px）的中位/p90；`near`=φ<−8°，`far`=φ>+8°。`p90` 在近场会被 ±160 px 搜索上界截断，跨版本比较只用 `p50` |
| `dx_p50`、`dy_p50` | 有符号分量；`dy_p50` 恒偏一侧 = 未建模的外参 pitch |
| `resid_zero_p50`、`resid_best_p50` | 灰阶差，零位移 vs 最优位移 |
| `explained_frac`（`_p10`） | 中位（及 p10）`1 − resid_best/resid_zero`；≥0.8 几何主导，≤0.3 光度主导 |
| `flat_rows` / `low_resp_rows` / `no_window_rows` / `boundary_rows` | 跳过的行（**计数，不静默丢弃**） |
| `per_seam[].seam/pair/mid_deg` | 缝号、相机对、等权缝方位角 |

- **掩膜**：只用两路都 `oks & map_valid`、`Y≥8`、`Y<250` 的像素参与残差；窗口内梯度 p95 <4
  灰阶视为 flat 跳过并计数；`|dx|` 命中搜索边界（≥158 px）的行计入 `boundary_rows`；**近场地面/天花板行的真实视差可超过 ±160 px，此时 `shift_p90` 会被窗上界截断，判读以 `shift_p50` + `boundary_rows` 比例为准**。
- **单位/方向**：位移 px（越小越好）；`explained_frac` 无量纲（**越高越说明"变差是几何"**）。
- **为什么这样就不会骗人**：它先求"同一物理点在哪"，再在同一物理点上比亮度；光度场差异
  只会体现在 `resid_best`，几何错位只会体现在 `shift` 与 `explained_frac`，两者可分离。
- **什么时候仍会骗人**：① 窗口内几乎无纹理（张开孔/纯色墙面）→ flat 跳过，`rows` 变少，
  中位数只覆盖有纹理的行，不代表整条缝；② 重复纹理（栅栏、瓦片）→ 位移可能锁到错误周期；
  ③ 位移超过 ±96 px（极近物体、标定严重失配）→ 命中 `boundary_rows`，此时 `explained_frac`
  会被低估；④ 两层中有一路在窗口内被遮挡（近处物体）→ 求出的"最优位移"是遮挡边界而非外参误差。
- **几何一致性约束**：`M3c` 的 `dx` 与 `M4` 的块位移是同源的；若 `M4.med_far` 正常而
  `M3c.shift_p90` 很大，说明问题集中在缝两侧局部（外参/近距视差），不是全局几何。

---

## M4 几何一致性

**定义**：在重叠区做分块相位相关，统计位移的幅度。分水平/垂直两个分量，并区分远场（`|d|≤1`）作为几何指标。

### 块与有效判据

```
块 32×32，步长 16（重叠 50%）
块内需满足：两路**严格 map valid**（LUT 坐标在源图内且未 fold-back；**不要求两路权重都 >0**，硬缝下第二权重恒为 0 仍有效）、ref_band 覆盖 ≥60%、可靠像素 ≥60%；块内参考权重相机对必须恒定（不跨缝切换）
纹理门限：两路块的 Y 标准差均 ≥8，且 max|∇Y| ≥ 12（否则相位相关无峰）
相位相关：cv2.phaseCorrelate(A·win, B·win)，win = 32×32 Hann
有效：response ≥ 0.10
```

```python
def M4(ctx):
    dx=[]; dy=[]; resp=[]
    for (i,j) in blocks(32, stride=16):
        if coverage < 0.6 or stdA < 8 or maxgrad < 12: continue
        w = hann32()
        (sx, sy), r = cv2.phaseCorrelate((Ya-cut)*w, (Yb-cut)*w)
        if r < 0.10: continue
        dx.append(sx); dy.append(sy)          # 单位：px，"把 b 对齐到 a 所需的平移"
    D = hypot(dx,dy)
    far = D <= 1.0
    return dict(
      med   = median(D),                 # 几何一致性主指标
      p90   = percentile(D,90),          # 视差尾巴
      med_far = median(D[far]),          # 远场（真几何）
      med_dx = median(dx), med_dy = median(dy),   # 分分量：dy 是纯几何信号，dx 含视差
      p90_far = percentile(D[far],90),
      frac_near = mean(D > 2.0),         # 近景块占比（供 S2/S4 当掩膜用）
      n_blocks = len(D))
```

- **单位**：px。**方向**：越小越好（`frac_near` 除外，它是场景量）。
- **采集**：静态冻结帧。
- **远场判据**：`|d| ≤ 1.0 px`。这不是循环定义——块位移 `d` 与"远/近"是同一个测量；M4 的 `med`（全体中位）作几何指标、`p90`/`frac_near` 作视差指标，两者分别落在审计给定的区间（远场 0.07–0.56 px，近景 5–27 px）。
- **符号约定**：`phaseCorrelate(A,B)` 返回"把 B 对齐到 A"的平移。实现时必须用 §6 自检 5（把 A 平移 (+3,0) 得到 B，断言返回 `dx ≈ +3`）钉死符号；符号不确定时 `M4` 的 `med` 仍可用（只取模），但 §2.d 的 Δp 注入会出错。
- **边界**：
  - 全黑/全饱和块：`std` 门限自动剔除。
  - 低纹理（白墙）：`maxgrad < 12` 剔除；若有效块 <20 个 → `NaN` + `flag="low_texture"`。
  - 块跨全景左右边界：两路都用模索引取列，保证块内容连续。
  - 亚像素分辨率：`phaseCorrelate` 自带抛物插值，精度约 0.05–0.1 px；不要用整数位移替代。

---

## M5 覆盖率与权重和（不需要帧）

**定义**：只读 `weight.bin` 与几何。

```
M5.holes      = |{p : Σ_k w_k(p) < 0.5}|                  # 黑洞像素
M5.max_sumdev = max_p |Σ_k w_k(p) − 1|
M5.mean_sumdev= mean_p |Σ_k w_k(p) − 1|
M5.band25     = |{p : 第二大权重 ≥ 0.25}| / (W·H)         # 双影带
M5.band05     = |{p : 第二大权重 ≥ 0.05}| / (W·H)         # 过渡带
M5.support    = |{p : 第二大权重 ≥ 1e-3}| / (W·H)         # 支持带
M5.footprint  = 每相机 w>0 的像素数 / (W·H)
M5.wrap_ok    = max_p |w(p, x=0) − w(p, x=W−1)|（权重应在环绕处连续；只做冒烟）
```

```python
def M5(ctx):
    S = Wt.sum(axis=2)
    return dict(holes=int((S < 0.5).sum()),
                max_sumdev=float(np.abs(S-1).max()),
                mean_sumdev=float(np.abs(S-1).mean()),
                band25=float((np.sort(Wt,2)[:,:,-2] >= 0.25).mean()),
                band05=float((np.sort(Wt,2)[:,:,-2] >= 0.05).mean()),
                support=float((np.sort(Wt,2)[:,:,-2] >= 1e-3).mean()),
                footprint={k: float((Wt[:,:,k]>0).mean()) for k in range(4)})
```

- **单位**：px / 无量纲 / %。**方向**：`holes=0`、`sumdev→0`、`band*→小`。
- **采集**：**只需 LUT**，无帧；每版必跑，是"权重文件是否合法"的第一道闸。
- **门限**：`holes==0`；离线写入后 `max_sumdev ≤ 1e-6`；运行时加载归一化后 `≤1e-4`；`band25` 必须与 §2.a 的扫描表一致（8° 时 11.1%±0.3%），否则说明 ramp 或归一化实现错了。
- **边界**：`Wt` 含 NaN → 直接 `flag="nan_weight"` 并判失败（不要静默 `nanmean`）。

---

## M6 与单相机真值的一致性（可选，诊断用）

**定义**：把融合结果和"缝侧主用相机"的单路渲染比 PSNR/SSIM。它回答"混合里掺了多少另一路的内容"，是唯一对**带宽变窄**单调改善的 dB 指标。

```
参考权重 W_ref = 由 --ref-weights 指定的 run 的 weight.bin
k*(p) = argmax_k W_ref[k,p]              # 固定的 max-weight 相机
T(p)  = R_ref[k*(p)](p)                  # 该相机的单独全景（真值，跨候选固定）
P(p)  = Σ_k w_k(p) · R_k(p)              # 被测 run 的最终融合（与运行时同一公式）
mask  = ref_band ∧ reliable(P) ∧ reliable(T) ∧ ok_T
M6.psnr = 10·log10(255² / mean_{mask}(P_Y − T_Y)²)
M6.ssim = mean_SSIM(P_Y, T_Y; 11×11 高斯 σ=1.5)  只在 mask 内计
M6.psnr_far = 同上，但限制在 |d_block| ≤ 1 px 的块（纯光度，剔除视差影响）
```

`--ref-weights` 缺省优先级：baseline（且 LUT 几何相同）→ `avm_pipeline/20261204-1405_geom_v1` → 其它 baseline → 被测 run 自身。真值必须**固定**：硬缝版若用自己的权重选相机，刀口处 P 与 T 逐像素相同，PSNR 会虚高到 99 dB；固定参考真值后候选与基线同台比较。JSON 记录 `M6.truth_basis = "ref: <run_id>"`。

```python
def M6(ctx, ref):
    P = (Wt[...,None] * stack(Rk)).sum(axis=-1)          # 被测 run 的最终融合
    T = ref.layers[ref.argmax_camera]                     # 固定参考真值
    mask = ctx.ref_band & reliable(P) & reliable(T)
    mse = ((luma(P)-luma(T))[mask]**2).mean()
    psnr = 99.0 if mse <= 1e-9 else 10*np.log10(255**2/mse)
    return dict(psnr=float(psnr), ssim=float(ssim(luma(P),luma(T),mask)))
```

- **单位**：dB / 无量纲。**方向**：越大越好。
- **采集**：静态冻结帧。
- **为什么固定参考真值**：若用被测 run 自己的 max-weight 相机，硬缝处 P 与 T 逐像素相同，PSNR 会虚高到 99 dB，指标失去意义。固定 `--ref-weights` 的 max-weight 相机后，候选与基线用同一真值，PSNR 才能比较"混合里掺了多少另一路"。
- **变体（诊断）**：`M6_cam_k`：真值取相机 k 单路，mask 限制在 k 的足印 ∩ ref_band，用来查"某一路被稀释得特别厉害"。
- **边界**：`mask` 为空 → `NaN` + flag；全同 → 99 dB（不是 `inf`，避免 JSON 序列化失败）。

---

## M7 双影残留（启发式，不依赖权重）

**定义**：在固定参考带（几何 θ 场 + 8° softmax，`w_min=0.02`）内，把最终输出 `P` 与"参考权重选出的两台相机"的单路全景比较，取较近者，报残差；再用二阶导能量抓结构性双线。

```
a,b   = 参考权重 top-2
D(p)  = min(|Y_P − Y_a|, |Y_P − Y_b|)         # 只取两台，避免第三路稀释
M7.residual_p95  = percentile(D[band], 95)
M7.residual_mean = mean(D[band])
## B 类缺陷：动目标穿缝（成对指标，2026-12-04 新增）

**为什么单指标会骗人**：软羽化（ramp8）下横穿缝的物体会"半透明地出现两次"——名义足迹上
每个像素只拿到一半亮度，于是"缺失率" `gap_frac` 变好（物体看起来还在），但双影能量爆炸；
硬缝（N=32）则相反：`gap_frac` 变差（物体在缝上被切掉/只从一台相机取到），双影很小。
**任何单个数字都会奖励其中一种病**，所以 B 类必须成对看，且必须报几何量。

**场景**（实现：`avm_pipeline/src/motion_b.py: stage_crossing`）：
静态 audit 单帧，在 3 m 视差模型下把 ~80 px 宽的亮块（灰 235）逐帧横穿 `(2,1)` 缝，
20 帧、20 px/帧；每路 layer 按该路的 panorama-x 视差偏移 `off_k` 涂块，再用被测权重融合。

```
dY          = Y(frame) − Y(no_object)                     # 灰阶增量
nominal     = dY[220:548, x_obj ± 40]                     # 物体名义足迹
B.gap_frac  = frac(nominal ≤ 40)                          # = 1 − 覆盖率，越低越好
                                                          #  与历史 object_crossing.csv 的
                                                          #  gap_frac_at_nominal 同义
B.coverage  = 1 − B.gap_frac
B.inband_M1 = mean over 缝带±16 px 内物体像素 of
              min(w_a, w_b) · |Y_a − Y_b|                 # 缝带内双影能量，越低越好
B.split_px  = median |off_a − off_b|                      # 物体左右两半的几何错位（模型给出，
                                                          #  与融合策略无关）
B.split_px_measured                                        # 由两层亮块列中位差实测，应≈split_px
```

**判定（`motion_b.paired_verdict`）**：

```
impr_gap    = (gap_frac_new  ≤ gap_frac_base − 0.01)
impr_ghost  = (inband_M1_new ≤ 0.95 · inband_M1_base)
joint = improved  if impr_gap and impr_ghost
      = worse     if (not impr_gap) and (not impr_ghost)
      = mixed     否则            → 不算改善
```

- `split_px` 不随融合策略变化（纯几何），用来证明"双影位置"没被指标口径改动。
- **什么时候会骗人**：① 场景里物体亮度接近背景（dY 阈值 40 灰是硬编码）→ 全都"缺失"；
  ② 物体横穿的不是被评估的缝（漏检）；③ `gap_frac` 会被宽羽化"稀释"变好而 `inband_M1`
  同步变差——这正是成对规则要抓的；④ B 只用 1 张静态帧 × 合成位移，不含真实运动模糊。

---

# 结构项
d2(p) = |Y_P(x+1) − 2Y_P(x) + Y_P(x−1)|
global = median(d2[band])
zone   = 距任一条缝线 ≤100 px 的像素
M7.ghost_ratio = mean(d2[band ∧ zone]) / max(global, eps)
```

- **方向**：越小越好；`ghost_ratio>1.5` 只作为"双线"提示 flag（`M7_double_edge_hint`），不是精确鬼影检测。
- 平坦带的 `global` 为 0 时退化为"缝区外背景均值"，避免除零。
- 硬缝若复刻某一路相机，`residual` 应接近 0；错位/双曝光会在缝区抬高 `ghost_ratio`。

---

## 7. 边界情况总表（实现必须逐条处理）

| 情况 | 判定 | 处理 | 报告 |
|---|---|---|---|
| 无重叠（band 空） | `ref_band.sum()==0` 或 `act.sum()==0` | M1/M1\*/M2/M3/M6 = `NaN` | `flag="no_band"` |
| 全黑 | 窗口/掩膜内 `Y<8` 全被剔 | 该行/该块跳过；全空 → `NaN` | `flag="all_dark"` |
| 过曝饱和 | 任一路 `max_c ≥ 250` | 该像素剔除 | 报 `excluded_frac` |
| 弱纹理 | 块 `std<8` 或 `maxgrad<12` | M4 剔除该块 | `flag="low_texture"` 若有效块 <20 |
| 权重空洞 | `Σw<0.5` | M1/M2 不计（无对）；M5 计 holes | 必须 0，否则失败 |
| 权重 NaN | `~isfinite(w)` | 直接失败，不参与任何均值 | `flag="nan_weight"` |
| 窗口跨全景边界 | `col<0 or col≥W` | 模 `W` 环绕 | — |
| 窗口压到足印外 | `ok=0` | 只用可靠像素；<8 个跳过该行 | — |
| 全黑导致除零 | `Ȳ_R+Ȳ_L < 1` | 跳过该行 | — |
| 两路完全相同 | mse=0 | PSNR 截 99 dB | — |
| 输出尺寸不同（H 变了） | `run.out.h != baseline.out.h` | 只在共同 φ 区间比较；禁止把旧下半幅当参照 | `flag="h_changed"` |
| 帧数不足 | `<15` 或中值偏差 >1% | 拒绝评测 | `flag="bad_frames"` |
| 动态场景误入 | 存在运动/卷帘鬼影 | 拒绝用于 M1–M3/M6 | `flag="not_frozen"` |

---

## 8. 动态集（与静态评测物理隔离）

动态数据只允许产生两个诊断量，写 `metrics_dynamic.json`，**不参与 §4 验收，不得并入 M1/M2/M3**：

- **D1 卷帘/异步鬼影**：运动边缘处相邻相机差 `>40` 灰阶的像素占比（%）。来源是 37.65 ms 跨相机偏置 + 卷帘，不是权重；混入 M1 会让"权重改好但动态没变"看起来没改善。
- **D2 帧间稳定性**：相邻帧之间 `max|w_pano − w_pano'|`、缝位置 `max|x_s(r) − x_s'(r)|`；用于验证 §2.c 的 EMA/滞回是否生效。门限：缝位移 ≤1 px/帧（EMA 后）。

动态采集协议：三脚架固定、有人/车横向穿越、四路同一触发、≥100 帧、逐帧评测后报分位数（p50/p90），并**在同一次运行里**同时报静态帧结果，两者写不同文件。

---

## 9. metrics.json schema（唯一输出）

```json
{
  "schema": 1,
  "run_id": "20261204-1530_geom-ramp8-gain_v1",
  "baseline_run_id": "20261204-1410_base_v1",
  "out": {"w": 3072, "h": 1024, "focal": 488.923985},
  "frames": {"dir": "data/audit-1840", "n": 15, "skew_ms": 37.65, "median_dev": 0.002},
  "band": {"ramp_ref_deg": 8.0, "w_min": 0.05, "px": 1234567, "frac": 0.299},
  "gain": {"source": "gain.json", "closure_residual": 0.021, "hash": "sha256:..."},
  "metrics": {
    "M1":  {"mean": 18.4, "p90": 96.0, "n": 1234567, "frac": 0.30, "excluded_frac": 0.02},
    "M1_star": {"pano": 3.1, "band": 10.4},
    "M2":  {"frac": 0.052, "px": 420000, "frac_of_active": 0.17},
    "M2_star": {"frac": 0.21},
    "M3":  {"a_step_p50": 2.1, "a_step_p95": 3.4, "a_dE_p50": 2.2, "a_dE_p95": 3.1,
            "b_step_p50": 2.6, "b_dE_p50": 2.4, "rows": 3020, "hard_p95": 4.0,
            "onpath": {"step_p50": 2.0, "step_p95": 8.0, "rows_gt30": 0,
                       "frac_rows_gt30": 0.0, "grad_ratio_p95": 2.1,
                       "abrupt_frac": 0.02}}, 
    "M4":  {"med": 0.31, "p90": 9.2, "med_far": 0.22, "p90_far": 0.9,
            "med_dx": 0.05, "med_dy": 0.03, "frac_near": 0.11, "n_blocks": 8100},
    "M5":  {"holes": 0, "max_sumdev": 1.2e-7, "mean_sumdev": 3.0e-8,
            "band25": 0.111, "band05": 0.299, "support": 0.719,
            "footprint": {"0": 0.74, "1": 0.73, "2": 0.74, "3": 0.73}},
    "M6":  {"psnr": 31.4, "ssim": 0.982, "psnr_far": 33.9, "psnr_cap": 99.0,
            "truth_basis": "ref: 20261204-1405_geom_v1"},
    "M7":  {"residual_p95": 12.0, "residual_mean": 3.1, "ghost_ratio": 1.2,
            "band_w_min": 0.02, "heuristic": true}
  },
  "truth": {"basis": "ref: 20261204-1405_geom_v1", "fixed": true},
  "checks": {"periodic": true, "area_ratio_p99": 0.021, "row_monotone": true,
             "top_half_identity_px": 0.0, "sum_max_dev": 1.2e-7},
  "dynamic": null,
  "flags": [],
  "verdict": {"pass": true, "failed": []}
}
```

`verdict` 由 §4 门槛机械判定：`failed` 列出门槛项（`"M3.b_step_p50 > 3"` 这类字符串），**不允许人工覆盖**。

---

## 10. M0 自检用例（合成图，必须先过）

实现完 `metrics.py` 后跑这 6 条，任何一条不符不许进入正式评测：

| # | 合成输入 | 期望 |
|---|---|---|
| 1 | 两路常数 128，权重 0.5/0.5，无饱和 | `M1.mean=0`，`M2.frac=0`，`M3a/b.step=0`，`M6.psnr=99`，`M5.holes=0` |
| 2 | 两路常数 128 / 160，权重 0.5/0.5 | `M1.mean=32`、`M1.p90=32`；`M2.frac≈band 占比`；`M1*.band=16`；`M3b.step=22.2`；融合 144，`M6.psnr=20log10(255/16)=24.05 dB` |
| 3 | 两路常数 128/160，权重 0.95/0.05 | `M1*.band=1.6`（比 #2 降 10 倍）；`M2.frac=0`（0.05 不满足 `>0.05`，用 0.06 则计入） |
| 4 | 两路常数 255 / 200（饱和） | 所有灰阶指标 `NaN` + `flag="all_saturated"`，不得输出 0 |
| 5 | A 平移 (+3,0) 得 B（含纹理块） | `M4.med ≈ 3.0 ± 0.05`，用于钉死 `phaseCorrelate` 符号 |
| 6 | 权重全 0（人为坏文件） | `M5.holes = W·H`，`M1/M2/M6 = NaN`，`verdict.pass=false` |

另加两条几何自检（属 §2.e 验证，由 `checks` 输出）：
7. 用旧 LUT 行 0..390 的 φ 反查新 LUT：`max|Δmap| ≤ 0.05 px`。
8. `A_meas/A_model − 1` 的 p99 `≤ 3%`，且逐行中位数的相邻差 `≤1.5%`。

---

## 11. 复现规则（跨版本可比的前提）

1. 同一 `frames.dir` + 同一 `band`（`ramp_ref=8, w_min=0.05`）+ 同一 `H`（否则只在共同 φ 比较）。
2. 增益必须来自同一个 `gain.json`（哈希写进 `metrics.json`）；不同版本比较光度指标时**必须同增益**，否则只能比较 M5 与几何。
3. 固定 `numpy`/`opencv-python` 版本并写入 `metrics.json` 的 `env`（`phaseCorrelate` 的亚像素实现跨版本可能差 0.01 px）。
4. 大数组求和使用 `float64` 累加器（`np.mean(..., dtype=np.float64)`），避免不同分块顺序导致末位漂移。
5. A/B 图与指标必须来自同一次运行：`output/<run_id>/` 与 `metrics.json` 同目录，图名以 `<run_id>_` 开头（README 硬性要求）。

## 12. 每个指标"量的到底是什么、什么情况下会骗人"（速查）

| 指标 | 量的是什么 | 方向 | 会骗人的情形 |
|---|---|---|---|
| `M1.mean` | 被测权重下，固定参考带内相邻相机亮度差 × 两权重乘积双线性项（灰阶） | ↓ | 权重 ramp 变宽会让 `w_a·w_b` 变小 → 双影"变少"但其实是摊平；近距物体视差也会被算成双影 |
| `M1*.pano` | 同上但分母固定为全景面积，跨权重可比 | ↓ | 同上；带外的大错位不计入 |
| `M2.frac` | 双影能量超过阈值的像素占全景比 | ↓ | 阈值附近大面积弱双影被漏计；面积小但很亮的双影被低估 |
| `M2*.frac` | 权重无关的"潜在"重影面积（用固定参考权重算后乘回本权重） | ↓ | 依赖参考权重的可靠性；场景本身无纹理时无意义 |
| `M3a.step/dE` | 缝两侧 ±8..16 px 同列窗口的亮度相对差/ΔE | ↓ | **两窗口是不同物理点**（视差混入），判不出是台阶还是错位 |
| `M3b.step/dE` | 更宽窗口（带半宽−12）的总差 | ↓（**已弃用为门槛**） | 同上，且宽窗把真实台阶摊平；只作诊断 |
| `M3.onpath.*` | 缝线上最近相邻列的跳变 / 局部梯度比（刀口锐度） | ↓ | 无纹理缝线、软羽化下 ratio 无意义（分母小）；只反映"刀口"，不反映错位 |
| `M3c.shift_p50/p90` | 使两路同物理面片最相似的位移（px） | ↓ | 无纹理→跳过；重复纹理→锁错周期；>±96 px 命中搜索边界 |
| `M3c.dy_p50` | 位移垂直分量（px，有符号） | ≈0 最好 | 纹理水平方向单一（aperture problem）时 dy 不可靠；只能看系统偏移，不能看单行 |
| `M3c.explained_frac` | 位移能解释掉的差异比例 | ↑（诊断几何占比） | 两层中一路被遮挡时会把遮挡边界当成几何；`resid_zero` 很小时比值不稳（实现里要求 `resid_zero≥2`） |
| `B.gap_frac` | 物体名义足迹里"缺失"（dY≤40）的比例 | ↓ | 物体对比度低时全缺失；软羽化下被稀释成"缺物体" |
| `B.inband_M1` | 缝带内物体像素的双影能量 | ↓ | 只在被评估的那条缝上统计；物体未穿缝时恒为 0 |
| `B.split_px` | 物体两半的几何错位（3 m 视差模型） | ↓ | 只是模型值；换成 1.5 m 近距应更小，不代表实际场景 |
| `M4.med/med_far` | 重叠区分块相位相关位移（px） | ↓ | 整块平均会掩盖缝附近局部错位；近距场景 med 天然偏大 |
| `M5.*` | 覆盖、Σw、空洞、重叠支撑率（不需帧） | 见文档 | 只查权重，不与画面一致；`band25` 等阈值口径不同 |
| `M6.psnr/ssim` | 与固定参考权重真值的相似度 | ↑ | 真值本身有错位/鬼影时，越像真值反而越"好" |
| `M7.residual_p95` | 参考带内零均值滤波残差的 p95（鬼影启发式） | ↓ | 强纹理/高频场景天然高；不是精确鬼影检测 |

**验收组合（替代旧口径）**：`M3.onpath.step_p95` 必须改善 + `M3c.dy_p50/shift_p90/resid_best/explained_frac` 不得回退；
B 类用 `gap_frac`+`inband_M1` 成对判定；`M3b` 仍输出但不再参与判定。
