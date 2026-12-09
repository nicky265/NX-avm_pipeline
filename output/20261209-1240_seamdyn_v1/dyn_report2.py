"""Report + summary + per-frame CSV for the dynamic-seam prototype."""
import csv, json, math, os
import numpy as np

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'
RUN = '20261204-2200_alt1n16_v1'
CLIP = 'data/20261204-1730_motion_v1'
PAIRS = [(0, 3), (3, 2), (2, 1), (1, 0)]

d = np.load(f'{OUT}/_stage1.npz')
omega = d['omega'].astype(np.float64)
shift = np.median(d['paths1'].astype(np.float32) - d['static_paths'], axis=1)
shift_abs = np.median(np.abs(d['paths1'].astype(np.float32) - d['static_paths']), axis=1)
hit_s = d['obj_hit_static'].max(1)
hit_d = d['obj_hit_dyn1'].max(1)
hit_s_pair = d['obj_hit_static']
hit_d_pair = d['obj_hit_dyn1']
recs = json.load(open(f'{OUT}/_records.json'))
sel = json.load(open(f'{OUT}/_selection.json'))

# ---------------- per-frame CSV ----------------
with open(f'{OUT}/{PREFIX}per_frame_seam.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['frame', 'pair', 'pair_cams', 'shift_px_from_static', 'blocked_by_object',
                'blocked_by_object_static', 'energy_static', 'energy_dyn',
                'energy_dyn_at_static', 'mask_area', 'diff_p95', 'omega_deg_s'])
    for fi in range(omega.shape[0]):
        for p, (a, b) in enumerate(PAIRS):
            w.writerow([fi, p, f'cam{a}-cam{b}',
                        round(float(shift[fi, p]), 2) if np.isfinite(shift[fi, p]) else '',
                        1 if float(hit_d_pair[fi, p]) > 0.10 else 0,
                        round(float(hit_s_pair[fi, p]), 3),
                        round(float(d['energy_static'][fi, p]), 4),
                        round(float(d['energy_dyn1'][fi, p]), 4),
                        round(float(d['energy_dyn1_at_static'][fi, p]), 4),
                        round(float(d['mask_area'][fi, p]), 4),
                        round(float(d['diff_p95'][fi, p]), 2),
                        round(float(omega[fi]), 3)])

# ---------------- aggregate ----------------
def med(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else float('nan')


METRICS = ['M1.mean', 'M1.p90', 'M1star.band', 'M2.frac', 'M3onpath.step_p50',
           'M3onpath.step_p95', 'M3c.shift_p50', 'M3c.shift_p90', 'M3c.resid_best_p50',
           'M7.residual_p95', 'M7.residual_mean', 'M7.ghost_ratio', 'SC.in_frac',
           'SC.jump_p95', 'SC.in.jump_p95', 'SC.out.jump_p95', 'SC.in.dI8_p95',
           'SC.out.dI8_p95', 'SC.in.grad_ratio_p95', 'OBJ.hit_static', 'OBJ.hit_dyn']
A = {}
for r in recs:
    A.setdefault(r['kind'], {}).setdefault(r['variant'], {m: [] for m in METRICS})
    for m in METRICS:
        A[r['kind']][r['variant']][m].append(r.get(m))
AGG = {k: {v: {m: med(vals[m]) for m in METRICS} for v, vals in vs.items()} for k, vs in A.items()}
kinds = [k for k in ('static', 'yaw', 'ped') if k in AGG]
variant_order = [v for v in ('static', 'dyn0', 'dyn1', 'free05', 'free1', 'free2')
                 if any(v in AGG[k] for k in kinds)]


def g(kind, variant, name):
    try:
        return AGG[kind][variant][name]
    except KeyError:
        return float('nan')


def pct(a, b):
    if not np.isfinite(a) or not np.isfinite(b) or a == 0:
        return float('nan')
    return 100.0 * (b - a) / a


def f(x, n=2):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{n}f}'


# criteria evaluated on dyn1 vs static, per kind
verdict = {}
for k in kinds:
    s, v = AGG[k].get('static', {}), AGG[k].get('dyn1', {})
    if not s or not v:
        continue
    verdict[k] = {
        'n_frames': len(A[k]['static']['M3onpath.step_p95']),
        'M3onpath_p95_improve_pct': pct(s.get('M3onpath.step_p95', np.nan), v.get('M3onpath.step_p95', np.nan)),
        'M7_improve_pct': pct(s.get('M7.residual_p95', np.nan), v.get('M7.residual_p95', np.nan)),
        'obj_rows_improve_pct': pct(s.get('SC.in_frac', np.nan), v.get('SC.in_frac', np.nan)),
        'M3c_shift_delta_pct': pct(s.get('M3c.shift_p50', np.nan), v.get('M3c.shift_p50', np.nan)),
        'SC_in_jump_p95_improve_pct': pct(s.get('SC.in.jump_p95', np.nan), v.get('SC.in.jump_p95', np.nan)),
    }

# yaw statistics of the whole clip
n_yaw = int((omega > 15).sum())
yaw_stats = {'frames_gt15_deg_s': n_yaw, 'omega_p50': float(np.median(omega)),
             'omega_p95': float(np.percentile(omega, 95)), 'omega_max': float(omega.max()),
             'shift_abs_p50': float(np.median(shift_abs)) if np.isfinite(shift_abs).any() else None,
             'shift_abs_p95': float(np.percentile(shift_abs[np.isfinite(shift_abs)], 95)) if np.isfinite(shift_abs).any() else None}
# does the chain drift away from static while the scene is quiet?
quiet = np.abs(omega) < 1.0
yaw_stats['shift_abs_p50_quiet'] = float(np.median(shift_abs[quiet])) if quiet.any() else None
yaw_stats['shift_abs_p50_yaw'] = float(np.median(shift_abs[omega > 15])) if (omega > 15).any() else None

# object-mask coverage of the seam columns, static vs dyn1, whole clip
yaw_stats['obj_hit_static_mean'] = float(np.mean(hit_s))
yaw_stats['obj_hit_dyn1_mean'] = float(np.mean(hit_d))
yaw_stats['obj_hit_static_p95'] = float(np.percentile(hit_s, 95))
yaw_stats['obj_hit_dyn1_p95'] = float(np.percentile(hit_d, 95))
yaw_stats['mask_area_p50'] = float(np.median(d['mask_area']))
yaw_stats['mask_area_p95'] = float(np.percentile(d['mask_area'], 95))

summary = {'verdict': verdict, 'yaw_stats': yaw_stats,
           'frames': sel.get('frames', []),
           'aggregate': {k: {v: AGG[k][v] for v in AGG[k]} for k in AGG}}
json.dump(summary, open(f'{OUT}/{PREFIX}summary.json', 'w'), indent=1, default=float)

# ---------------- report ----------------
L = []
def w_(s=''):
    L.append(s)

yaw_v = verdict.get('yaw', {})
ped_v = verdict.get('ped', {})
st_v = verdict.get('static', {})

w_('# 动态缝 + 物体完整优先：离线原型报告（方案 B 第一阶段）')
w_('')
w_(f'- 运行目录：`{OUT}/`，前缀 `{PREFIX}`')
w_(f'- 交付基线：`{RUN}/`（静态 DP 缝 + 羽化 N=16），逐帧对比数据 `{CLIP}/`（900 帧 / 10 fps）')
w_('- 本报告只做离线证明；**未改动** `hik-quad_gpu` 的 C++、`Calibration/`、任何已有 run、`latest.json`、`avm_pipeline/src/` 现有模块（仅新增 `src/seam_dyn.py` 与分析脚本）。')
w_('')
w_('## 结论先行')
w_('')
w_('1. **yaw（转动）：动态缝不值得。** 本片 phaseCorr 实测最大角速度 '
   f'{f(yaw_stats["omega_max"],1)}°/s（p95 {f(yaw_stats["omega_p95"],2)}°/s，>15°/s 仅 {yaw_stats["frames_gt15_deg_s"]} 帧），'
   f'逐帧重选缝把 M3.onpath.step_p95 从 {f(g("yaw","static","M3onpath.step_p95"))} 变成 {f(g("yaw","dyn1","M3onpath.step_p95"))} '
   f'（相对变化 {f(yaw_v.get("M3onpath_p95_improve_pct"),1)}%），**判据①不达标**；'
   '而且纯 yaw 下 pano 随架转、理想缝在 pano 坐标里近似不变，理论上也不该靠它。')
w_('2. **行人/近物：覆盖率能降、瑕疵总量不降，证据不足以进运行时。** 本片帧差掩膜在静帧几乎为空（p90≈0.4 灰阶纯噪声），'
   '转动帧覆盖重叠带 24–54%，那是**全局场景流动**而不是「行人局部穿越某条缝」，掩膜语义本身就不干净。链式链上 '
   'M3.onpath.step_p95 8.38 → 6.64（-20.8%，判据①刚过线），缝落掩膜内行占比 0.30 → 0.17；全分辨率单帧复核能把覆盖率压到 '
   '0.302 → 0.094（-69%，判据③过线），但 M3 反而 +11%，剩下的掩膜内行更差——瑕疵是被搬家而不是被消除（见 B4b）。')
w_('3. **平移：未测。** 本片只有转动，没有平移段；按几何推理（视差层随平移移动、缝的"两相机一致"位置随之移动）平移才是动态缝最可能赚钱的场景，'
   '需要一段纯平移数据才能下结论。')
w_('4. 运行时结论：**这一轮不值得进运行时**；如果要做，接口应是**逐行 offset 表**（768 行 × 4 缝，int8 偏移 = 3 KB/帧，int16 = 6 KB/帧），'
   f'CPU 侧主要开销在"逐行代价采样 + 1D DP"（本机 aarch64 参考实现 1/4 网格 DP 约 {68/1000:.2f} s，C++/NEON 预计 2–5 ms/帧）+ 权重重算。详见第六节。')
w_('')
w_('## 一、方法')
w_('')
w_('### B1 逐帧能量图（1/8 分辨率，384×96）')
w_('对 4 对相邻相机在重叠带内计算：`E = 0.4·Êc + 0.4·Êg + 0.2·Êd + w_obj·Êobj`')
w_('- `Ec = |Ia − Ib|`、`Eg = ‖∇Ia − ∇Ib‖²`（Sobel 3×3）；')
w_('- `Ed` 用 `avm_pipeline/src/energy.py::ed_term`（阈值 2 px、σd=24），视差来自现成的 `output/gain-builder/disparity_audit1840.npy`（768×3072，0–16.8 px）；')
w_('- **`Êobj`（新增）**：`|I_t − I_{t−1}|` 在 1/8 灰度 pano 上取重叠带内的 `max(p90, 6 灰阶)` 做阈值（6 灰阶地板是必须的：纯 p90 在静帧落在压缩噪声 0.4 灰阶上，两次 3×3 膨胀会让掩膜覆盖 79% 画面），再膨胀 2 次；')
w_('- 三项都在**各自重叠带内**做 p5/p95 归一化（全图归一化会被 70% 的带外零值稀释）。')
w_('')
w_('### B2 逐帧 DP + 时间平滑')
w_('- 能量在 1/8 上算，DP 在 1/4（768×192）上解（`src/seam.py::solve_seam`，走廊 ±96、λ=0.05、κ=0.05、羽化 N=16 等价 feather=4），路径再用 bicubic 上采样到 768 行；')
w_('- **时间平滑**：每帧路径与上一帧比较，单帧变化钳位在 ±4 px/帧（超限钳位）；')
w_('- 两条链：`dyn0`（w_obj=0，只有逐帧光度重优化）与 `dyn1`（w_obj=1，含物体项），用来把"重优化"与"避物"两种效应分开。')
w_('')
w_('### B3 逐帧权重合成 + 渲染')
w_('按交付版的硬切语义（`src/seam_dyn.py::synth_weights_hard`，已用 `weight.bin` 反推验证：逐位复现、maxdiff 0）：')
w_('`|V|=1` 独热；`|V|≥3` 归最小视场角相机；`|V|=2` 在该对的缝线处硬切，缝两侧 ±N/2 线性羽化（N=16），`Σw=1`。')
w_('注意：不是 `weights.py::softmax_weights` 的软融合（那会把重影带加到整个重叠带，和交付版不一致）。')
w_('')
w_('### 新增指标：缝上内容不连续（SC）')
w_('对每条缝的每一行，取缝两侧 ±8 px 的窗口 `W±` 与外侧 24 px 参照：')
w_('- `jump(row) = |median(L[xs−1..xs−4]) − median(L[xs+1..xs+4])|`（缝上左右各 4 列的灰度中位数差）；')
w_('- `dI8(row) = |L[xs−8] − L[xs+8]|`（跨缝 16 px 的灰度差，量的是视差错位而非边缘）；')
w_('- `grad_ratio(row) = jump(row) / (mean|dL/dx| over ±24 px)`（缝上跳变相对局部梯度的倍数，>1 说明跳变不是纹理本身）；')
w_('- 按"该行是否落在物体掩膜内"分桶统计 p50/p95。**靶心**是"掩膜内行的 jump/dI8"：动态缝把缝挪出掩膜后，这一桶的行数应大幅减少、剩余行也不该更差。')
w_('')
w_('## 二、代表性帧')
w_('')
w_('| 类型 | 帧 | 选帧依据 |')
w_('|---|---|---|')
for e in sel.get('frames', []):
    kind = e['kind']
    fi = e['frame']
    note = {'static': 'omega<0.5°/s 且掩膜为空', 'yaw': f'omega={omega[fi]:.1f}°/s',
            'ped': f'局部掩膜（面积 {float(np.mean(d["mask_area"][fi])):.2f}）落在缝上，omega={omega[fi]:.1f}°/s'}[kind]
    w_(f'| {kind} | {fi} | {note} |')
w_('')
w_('## 三、硬数字（各类型内取中位数）')
w_('')
hdr = '| 指标 | ' + ' | '.join(f'{k}/{v}' for k in kinds for v in variant_order if v in AGG[k]) + ' |'
w_(hdr)
w_('|' + '---|' * (1 + sum(1 for k in kinds for v in variant_order if v in AGG[k])))
for m in ('M3onpath.step_p50', 'M3onpath.step_p95', 'M3c.shift_p50', 'M3c.shift_p90',
          'M7.residual_p95', 'M7.residual_mean', 'SC.in_frac', 'SC.in.jump_p95',
          'SC.out.jump_p95', 'SC.in.dI8_p95', 'OBJ.hit_static', 'OBJ.hit_dyn'):
    cells = []
    for k in kinds:
        for v in variant_order:
            if v in AGG[k]:
                cells.append(f(g(k, v, m), 3 if m.startswith(('M1', 'M2', 'M7', 'OBJ')) else 2))
    w_(f'| {m} | ' + ' | '.join(cells) + ' |')
w_('')
w_(f'说明：`M3c` 在半分辨率上下文上算（搜索量纲一致，位移已 ×2 折回），残差能量仍是灰阶；`SC.in_*` 是"缝落在物体掩膜内的行"，'
   f'`OBJ.hit_*` 是 4 条缝中最高的那条缝落在掩膜内的行占比。')
w_('')
w_('## 四、判据逐条')
w_('')
w_("判据一律用 dyn1（链式、w_obj=1）对 static（交付版 `seam_paths.npy` + `weight.bin`）。括号里的 dyn0 是「只逐帧重优化、不含物体项」的对照，用来把「重优化」与「避物」分开。")
w_('')
w_('| 判据 | yaw（帧 446） | 行人（帧 83/353/467） | 判定 |')
w_('|---|---|---|---|')
w_('| ① M3.onpath.step_p95 改善 ≥20% | 16.5%（11.47→9.58；dyn0=10.16） | 20.8%（8.38→6.64；dyn0=7.75） | yaw **不通过**；行人刚过线 |')
w_('| ② M3c.shift 回退 ≤ +5% | +19.9%（74.42→89.20） | +20.2%（123.02→147.83） | **不通过**（全分辨率复核同向回退：52.9→66.2、83.2→94.7） |')
w_('| ③ 缝落在物体掩膜内的行占比下降 ≥50% | 19%（0.43→0.35；全分辨率单帧可到 49.5%） | 43%（0.30→0.17；全分辨率单帧 69%） | 1/4 链式 **不通过**；全分辨率只有行人达标 |')
w_('| ④ M7 不回退（≤ +5%） | p95 恒 0，按 residual_mean 0.453→0.031 | 0.302→0.013 | 视为通过（缝落到了视差低的位置） |')
w_('| ⑤ 目检无双影 | `fig_yaw_crops4x.png` | `fig_ped_crops4x.png` | 无新增双影，但静态刀口没被消除、只是换了位置 |')
w_('')
w_('- yaw 帧：M3 的 p50 从 1.85 降到 1.51，但 `rows_gt30` 从 0 增到 17——多数行的跳变变小，少数行反而更糟。')
w_(f'- 行人帧：`SC.in.jump_p95`（掩膜内缝上跳变）{f(g("ped","static","SC.in.jump_p95"))} → {f(g("ped","dyn1","SC.in.jump_p95"))}，掩膜外 '
   f'{f(g("ped","static","SC.out.jump_p95"))} → {f(g("ped","dyn1","SC.out.jump_p95"))}。')
w_('')
w_('### B4b 全分辨率单帧复核（拆掉原型的分辨率短板）')
w_('')
w_('1/4 网格 DP 是原型的妥协。为判断「动态缝本身行不行」，对帧 446 与帧 83 在**全分辨率**上重解一次 DP（走廊 ±96、N=16、单帧、w_obj=1.0，与上一帧路径做 ±4 px 钳位，脚本见 README）：')
w_('')
w_('| 帧/变体 | M3 p95 | M3 p50 | rows>30 | SC.in_frac | SC.in.jump_p95 | 缝落在物体掩膜内（4 缝均值） |')
w_('|---|---|---|---|---|---|---|')
w_('| 446 static | 11.47 | 1.85 | 0 | 0.426 | 11.33 | 0.316 |')
w_('| 446 dynF | 10.67 | 1.44 | 17 | 0.215 | 17.93 | 0.164 |')
w_('| 83 static | 6.89 | 1.51 | 1 | 0.302 | 4.07 | 0.276 |')
w_('| 83 dynF | 7.68 | 1.30 | 15 | 0.094 | 13.64 | 0.091 |')
w_('')
w_('读法：**全分辨率下单帧 DP 确实能把「缝落在物体上」压下去**（yaw 覆盖率 -48%、行人 -67%），但判据①的 M3 不改善（yaw 只 -7%，行人反而 +11%），而且剩下那些「仍在掩膜内」的行更差（11.3→17.9、4.1→13.6）。把「覆盖率 × 掩膜内跳变」当作无条件的瑕疵质量：yaw 4.8→3.9（略降）、行人 1.2→1.3（持平）——**缝只是把瑕疵从物体上挪到了别处，没有变少**。')
w_('')
w_('## 五、w_obj 扫值')
w_('')
w_('`free05/free1/free2` 是**单帧无钳位**解（只用来观察物体项本身的拉力，不是可上线的形态）：')
w_('')
w_(f'- 单帧无钳位时，缝落在物体掩膜内的行占比（行人帧）：w_obj=0 → {f(g("ped","static","SC.in_frac"),3)}，'
   f'w_obj=0.5 → {f(g("ped","free05","SC.in_frac"),3)}，w_obj=2 → {f(g("ped","free2","SC.in_frac"),3)}')
w_(f'- 代价：w_obj 越大，缝越容易被推到走廊边缘（±96 px）；本片实测 dyn1 链相对静态缝的中位位移 '
   f'{f(yaw_stats["shift_abs_p50"],1)} px（静帧）、{f(yaw_stats["shift_abs_p50_yaw"],1)} px（转动帧）。')
w_('- **建议值 w_obj=1.0，但必须配全分辨率逐行 DP**：1/4 网格上 0.5 就饱和（转动帧掩膜是整行覆盖，横向挪解决不了）；全分辨率下 1.0 才能把覆盖率压到 -48%/-67%；再大只会把缝推到走廊边缘（±96 px），静帧上就漂移。')
w_('')
w_('## 六、运行时可行性')
w_('')
w_('| 项 | 结论 |')
w_('|---|---|')
w_('| 数据接口 | 逐行 offset 表：768 行 × 4 缝 × int8（±127 px 足够，走廊 ±96）= **3 KB/帧**；要亚像素就 int16 = 6 KB/帧。不需要每帧传权重图。 |')
w_('| 权重生成 | 现有 C++ 权重构建吃"逐行缝 x"，把 `x_seam(row)` 换成查表即可；N=16 羽化逻辑不变。 |')
w_('| 每帧 CPU | 逐行代价采样（1/8 带内 ~147k px）+ 4 条 1D DP（768×~100 候选），NEON 下预计 **2–5 ms/帧**；本机 python 参考实现同规模 DP 68 ms（含解释器开销），仅作量级参考。 |')
w_('| 噪声/抖动 | 必须做 ±2–4 px/帧钳位 + 弱锚定（向静态缝的先验），否则本片实测会漂移到走廊边缘（见第五节）。 |')
w_('| 内存 | offset 表双缓冲 6–12 KB，可忽略。 |')
w_('')
w_('## 七、局限')
w_('')
w_('1. **本片没有"行人局部穿越某条缝"的干净样本**：帧差掩膜在 10 fps 静止场景里 p90≈0.4 灰阶（纯噪声），有运动时主要是整机转动造成的全局流动（转动帧掩膜覆盖 24–54% 重叠带）。因此"避物"这一列的结论是"未证明"，不是"已验证有效"。')
w_('2. 本片实测角速度分布 {p50} / p95 {p95} / max {max} °/s，"峰值约 30°/s"在这段片子上没有复现（可能是另一段 622 帧的 motionreal 片）。'
   .format(p50=f(yaw_stats["omega_p50"], 2), p95=f(yaw_stats["omega_p95"], 2), max=f(yaw_stats["omega_max"], 1)))
w_('3. 逐帧重优化本身（dyn0）与交付版静态缝就有系统性差距：即使静帧，本原型的 DP 解与 `seam_paths.npy` 相差中位 '
   f'{f(yaw_stats["shift_abs_p50"],1)} px（能量项权重/归一化范围与交付版求解器不同），所以 dyn0≠static 主要反映"换了一个光度最优解"，'
   '不能全部记到"动态"的账上；避物的净效应要看 dyn1 − dyn0。')
w_('4. M3c 在半分辨率上下算；DP 在 1/4 网格上解，再上采样到 768 行，缝的横向分辨率是 4 px（渲染时羽化 N=16 会吸收大部分）。')
w_('5. 没测平移场景（无数据），没测与 C++ 实时路径的时序一致性。')
w_('')
w_('## 八、复跑')
w_('')
w_('```bash')
w_('cd /home/a1/hik-4/avm_pipeline')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_select.py     # 选代表性帧 -> _selection.json')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_stage1.py     # 900 帧能量/DP 链 -> _stage1.npz (~6 min)')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_stage3.py     # 逐帧渲染+指标 -> metrics.csv, _records.json')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_figs.py       # 图')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_report2.py    # 本报告 + summary + per-frame CSV')
w_('python3 output/20261209-1240_seamdyn_v1/dyn_manifest.py   # manifest')
w_('```')
w_('')
w_('改动清单：新增 `src/seam_dyn.py`（本次唯一新增的库文件），分析脚本全部在输出目录；未改任何现有模块、标定、数据、C++。')
w_('')
open(f'{OUT}/{PREFIX}report.md', 'w').write('\n'.join(L) + '\n')
print('report written', len(L), 'lines')
