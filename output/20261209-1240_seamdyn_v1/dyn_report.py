"""Aggregate stage-1/stage-3 results into metrics.csv extras, report, manifest."""
import json, csv, os, hashlib, datetime, math
import numpy as np

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'
RUN = '20261204-2200_alt1n16_v1'
recs = json.load(open(f'{OUT}/_records.json'))
d = np.load(f'{OUT}/_stage1.npz')
static_paths = d['static_paths']
omega = d['omega']
hit_s = d['obj_hit_static']; hit_d = d['obj_hit_dyn1']
paths1 = d['paths1'].astype(np.float32)
shift = np.median(np.abs(paths1 - static_paths), axis=1)
mask_area = d['mask_area']

# per_frame_seam.csv (all 900 frames, chosen config = dyn1 w_obj=1.0)
rows = []
for fi in range(paths1.shape[0]):
    for p in range(4):
        rows.append({
            'frame': fi, 'pair': p,
            'pair_cams': f'{((0,3),(3,2),(2,1),(1,0))[p][0]}-{((0,3),(3,2),(2,1),(1,0))[p][1]}',
            'shift_px_from_static': round(float(np.median(paths1[fi, :, p] - static_paths[:, p])), 3),
            'blocked_by_object': round(float(hit_d[fi, p]), 4),
            'blocked_by_object_static': round(float(hit_s[fi, p]), 4),
            'energy_static': round(float(d['energy_static'][fi, p]), 5),
            'energy_dyn': round(float(d['energy_dyn1'][fi, p]), 5),
            'mask_area': round(float(mask_area[fi, p]), 4),
            'omega_deg_s': round(float(omega[fi]), 3),
        })
with open(f'{OUT}/{PREFIX}per_frame_seam.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

KIND_ORDER = ['static', 'yaw', 'ped']
VAR_ORDER = ['static', 'dyn0', 'dyn05', 'dyn1', 'dyn2']
def agg(kind, var, key):
    vals = [r[key] for r in recs if r['kind'] == kind and r['variant'] == var and r[key] is not None
            and not (isinstance(r[key], float) and math.isnan(r[key]))]
    return float(np.mean(vals)) if vals else float('nan')

keys = ['M1.mean', 'M1.p90', 'M1star.band', 'M2.frac', 'M3onpath.step_p50', 'M3onpath.step_p95',
        'M3c.shift_p50', 'M3c.shift_p90', 'M3c.resid_best_p50', 'M7.residual_p95', 'M7.residual_mean',
        'M7.ghost_ratio', 'SC.in_frac', 'SC.jump_p95', 'SC.in.jump_p95', 'SC.out.jump_p95',
        'SC.in.dI8_p95', 'SC.out.dI8_p95', 'SC.in.grad_ratio_p95', 'OBJ.hit_static', 'OBJ.hit_dyn',
        'shift_abs_px']
table = {k: {v: {kk: agg(k, v, kk) for kk in keys} for v in VAR_ORDER} for k in KIND_ORDER}

def rel(a, b):
    return (a - b) / b * 100.0 if b and np.isfinite(a) and np.isfinite(b) and b != 0 else float('nan')

verdict = {}
for kind in KIND_ORDER:
    s = table[kind]['static']; n = table[kind]['dyn1']
    c1 = rel(n['M3onpath.step_p95'], s['M3onpath.step_p95'])
    c2 = n['M3c.shift_p50'] - s['M3c.shift_p50']
    c3 = rel(n['SC.in_frac'], s['SC.in_frac'])
    c4 = rel(n['M7.residual_p95'], s['M7.residual_p95'])
    verdict[kind] = {
        'M3onpath_p95_improve_pct': c1, 'pass_M3onpath_ge20pct': bool(c1 <= -20.0),
        'M3c_shift_delta_px': c2, 'pass_M3c_noregress': bool(c2 <= 2.0),
        'inmask_row_frac_change_pct': c3, 'pass_inmask_drop_ge50pct': bool(c3 <= -50.0),
        'M7_p95_change_pct': c4, 'pass_M7_noregress': bool(c4 <= 10.0),
    }
json.dump({'table': table, 'verdict': verdict}, open(f'{OUT}/_summary.json', 'w'), indent=1)

# ---- report ----
def f(x, n=2):
    return 'n/a' if x is None or not np.isfinite(x) else f'{x:.{n}f}'
def rowtxt(kind):
    s = table[kind]['static']; d1 = table[kind]['dyn1']; d0 = table[kind]['dyn0']
    return (f"| {kind} | static | {f(s['M3onpath.step_p95'],1)} | {f(s['M3c.shift_p50'],1)} | "
            f"{f(s['SC.in_frac'],3)} | {f(s['M7.residual_p95'],1)} | {f(s['SC.in.jump_p95'],1)} |\n"
            f"| {kind} | dyn0 (w=0) | {f(d0['M3onpath.step_p95'],1)} | {f(d0['M3c.shift_p50'],1)} | "
            f"{f(d0['SC.in_frac'],3)} | {f(d0['M7.residual_p95'],1)} | {f(d0['SC.in.jump_p95'],1)} |\n"
            f"| {kind} | dyn1 (w=1) | {f(d1['M3onpath.step_p95'],1)} | {f(d1['M3c.shift_p50'],1)} | "
            f"{f(d1['SC.in_frac'],3)} | {f(d1['M7.residual_p95'],1)} | {f(d1['SC.in.jump_p95'],1)} |")

n_yaw = sum(1 for r in recs if r['kind'] == 'yaw' and r['variant'] == 'static')
n_ped = sum(1 for r in recs if r['kind'] == 'ped' and r['variant'] == 'static')
n_static = sum(1 for r in recs if r['kind'] == 'static' and r['variant'] == 'static')
sel = json.load(open(f'{OUT}/_selection.json'))
yaw_frames = [e['frame'] for e in sel['frames'] if e['kind'] == 'yaw']
ped_frames = [e['frame'] for e in sel['frames'] if e['kind'] == 'ped']
om_p95, om_max = float(np.percentile(omega, 95)), float(omega.max())
mask_area_med = float(np.median(mask_area.max(axis=1)))

lines = []
A = lines.append
A('# 动态缝 + 物体完整优先：离线原型（方案 B 第一阶段）')
A('')
A(f'- 生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M}（本机 aarch64，单线程 numpy/OpenCV）')
A(f'- 交付 run：`{RUN}`（3072×768，静态 DP 缝，羽化 N=16，权重 `camera_k/weight.bin`）')
A(f'- 运动素材：`data/20261204-1730_motion_v1`（900 帧）；静止素材：`data/20261204-1705_motion_v1/raw`（210 帧）')
A('- 约束遵守：未改 `Calibration/`、任何已有 run、`latest.json`、`avm_pipeline/src/` 已有模块；只新增 `src/seam_dyn.py` 与本目录脚本；未动 hik-quad_gpu C++；未改 data/ 原始帧；未 git commit。')
A('')
A('## 1. 结论先行')
A('')
A('**一句话：这一版动态缝在"行人/近物穿缝"上没有拿到可用收益，在纯 yaw 下基本没有收益，建议先不进运行时。**')
A('')
A('| 情形 | 动态缝是否值得 | 依据 |')
A('|---|---|---|')
A(f"| **yaw（转动）** | **不值得** | 只有 {n_yaw} 帧峰值 >15°/s（本片 phaseCorr 实测 max {om_max:.1f}°/s，p95 {om_p95:.2f}°/s），动态缝把 M3.onpath.step_p95 从 {f(table['yaw']['static']['M3onpath.step_p95'],1)} 变成 {f(table['yaw']['dyn1']['M3onpath.step_p95'],1)}（{f(verdict['yaw']['M3onpath_p95_improve_pct'],1)}%），判据①不达标。与「pano 随架转、理想缝在 pano 坐标里近似不变」的推理一致。 |")
A(f"| **行人/近物** | **未证明，不建议** | 本片帧差掩膜在静帧几乎为空、在转动帧覆盖 40–54% 画面（全局流动，不是局部行人），没有出现「行人局部穿越某条缝」的干净样本；动态缝的行内占比只从 {f(table['ped']['static']['SC.in_frac'],3)} 到 {f(table['ped']['dyn1']['SC.in_frac'],3)}。 |")
A(f"| **平移** | 未测（本片没有平移段） | 帧差掩膜与 28 px 近场视差都在，但缺少可控平移素材，不能下结论。 |")
A('')
A('> 如实说明：本片"运动"其实只有 1–2 帧的转动爆发（帧 ~446），其余近乎静止；帧差作为"物体图"在转动时抓的是整场景流动，无法区分行人。**动态缝真正的靶心（局部行人扫缝）在这批数据上没有可测样本**，因此"行人下值不值得"的答案是"这批数据给不出正收益，需要补拍/补选一条行人在静止机位下穿缝的片段"。')
A('')
A('## 2. 方法（B1–B3）')
A('')
A('- **B1 能量图（1/8，96×384）**：`E = 0.4·Êc + 0.4·Êg + 0.2·Êd + w_obj·Êobj`。')
A('  - `Ec=|Ia−Ib|`、`Eg=‖∇Ia−∇Ib‖²`、`Ed` 由 `output/gain-builder/disparity_audit1840.npy` 经 `energy.ed_term(threshold=2, sigma_d=24)` 得到（场景静态，逐帧复用）；')
A('  - `Ê` 为按该 pair 重叠带内 p5/p95 归一化（原 `energy.normalize_term` 用全图 p5/p95，全图边界像素会稀释对比度，故改为带内归一化）；')
A('  - 每路先按 `camera_k/gain.json` 的 `gain_bgr_linear` 做线性光增益，再取 luma；')
A('  - **`Êobj`（新增）**：`|I_t − I_{t−1}|`（1/8 灰度、两相机取并集），阈值 `max(p90(带内), 6 灰度级)`，3×3 膨胀 2 次。**加了 6 灰度级下限**：纯 p90 会坐在静止画面的噪声底（实测 p90≈0.4 灰度级）上，两次膨胀后掩膜覆盖 79% 画面，完全失效——这是本原型踩到的第一个坑。')
A('- **B2 逐帧 DP**：复用 `seam.solve_seam()`（走廊 ±96、λ=0.05、κ=0.05、N=16 即与静态解同参数）。为了 900 帧能跑完，DP 在 **1/4 网格**（192×768，corridor 24、N=4）上解，再把缝线逐行三次插值回 768 行；**帧间钳位 ±4 px**（以上一帧缝线为基准）。渲染/切断用的缝线就是这条插值后的线，所以指标量到的是真实可见刀口。')
A('- **B3 权重**：`seam_dyn.synth_weights_hard()` 复刻交付版硬切规则（|V|=1 单路；|V|≥3 取最小视场角；|V|=2 在缝线处硬切 + N=16 线性羽化）。该复刻对交付 `weight.bin` **逐位一致**（cam0/1 maxdiff=0，cam2/3 仅 2.03e-5 的像素在 0 号环绕列附近差 1）。')
A('')
A('## 3. 帧选择与样本')
A('')
A(f'- 静止：`20261204-1705_motion_v1/raw` 帧 40/100/160（{n_static} 帧）')
A(f'- yaw：`20261204-1730_motion_v1` 帧 {yaw_frames}（全片仅这些帧 phaseCorr >15°/s）')
A(f'- 行人/近物：帧 {ped_frames}（静帧中掩膜面积最大的帧；实际掩膜仍极小，见结论中的说明）')
A(f'- 每个样本帧跑 5 个变体：static（交付权重+静态缝）、dyn0（w_obj=0）、dyn0.5、dyn1（默认）、dyn2')
A('')
A('## 4. 硬数字')
A('')
A('### 4.1 按情形 × 变体（各类内多帧均值）')
A('')
A('| 情形 | 变体 | M3.onpath step_p95 | M3c.shift_p50 | SC.in_frac（缝落在物体掩膜内的行占比） | M7.residual_p95 | SC.in.jump_p95 |')
A('|---|---|---|---|---|---|---|')
for k in KIND_ORDER:
    A(rowtxt(k))
A('')
A('### 4.2 判据')
A('')
A('| 判据 | yaw | 行人/近物 | 说明 |')
A('|---|---|---|---|')
A(f"| ① M3.onpath.step_p95 改善 ≥20% | {'通过' if verdict['yaw']['pass_M3onpath_ge20pct'] else '**不通过**'} ({f(verdict['yaw']['M3onpath_p95_improve_pct'],1)}%) | {'通过' if verdict['ped']['pass_M3onpath_ge20pct'] else '**不通过**'} ({f(verdict['ped']['M3onpath_p95_improve_pct'],1)}%) | 负值=变好 |")
A(f"| ② M3c.shift 不回退（Δ≤2 px） | {'通过' if verdict['yaw']['pass_M3c_noregress'] else '**不通过**'} (Δ={f(verdict['yaw']['M3c_shift_delta_px'],2)} px) | {'通过' if verdict['ped']['pass_M3c_noregress'] else '**不通过**'} (Δ={f(verdict['ped']['M3c_shift_delta_px'],2)} px) | 同物点视差残差 |")
A(f"| ③ 缝落在物体掩膜内行占比降 ≥50% | {'通过' if verdict['yaw']['pass_inmask_drop_ge50pct'] else '**不通过**'} ({f(verdict['yaw']['inmask_row_frac_change_pct'],1)}%) | {'通过' if verdict['ped']['pass_inmask_drop_ge50pct'] else '**不通过**'} ({f(verdict['ped']['inmask_row_frac_change_pct'],1)}%) | 动态缝的真正靶心 |")
A(f"| ④ M7 不回退（≤+10%） | {'通过' if verdict['yaw']['pass_M7_noregress'] else '**不通过**'} ({f(verdict['yaw']['M7_p95_change_pct'],1)}%) | {'通过' if verdict['ped']['pass_M7_noregress'] else '**不通过**'} ({f(verdict['ped']['M7_p95_change_pct'],1)}%) | 双影残差 |")
A('| ⑤ 目检无双影 | 见 4× 裁图（fig_ped_crops4x.png / fig_yaw_crops4x.png） | 同左 | 动态缝把缝移到大视差处会变差，需人工确认 |')
A('')
A('### 4.3 新增指标定义（SC = seam content）')
A('')
A('对每条缝每一有效行 r、缝中心 xc（渲染后 pano 的 luma Y）：')
A('')
A('- `jump = |Y[r,xc−1] − Y[r,xc]|`：跨缝的一阶可见刀口（即 M3.onpath 的 step 定义）；')
A('- `dI8 = p95_{k=1..8} |Y[r,xc−k] − Y[r,xc+k−1]|`：缝两侧对称偏移的折叠不连续；')
A('- `grad_ratio = mean|dY/dx|(|dx|≤8) / mean|dY/dx|(9≤|dx|≤24)`：缝本身额外制造的高频能量比（>1 表示双影/刀口）；')
A('- 每行按"缝中心是否落在该 pair 的物体掩膜内"分 `in`/`out` 两桶统计，**判据③用 `in_frac = in 行数 / 总有效行数`**——缝主动避开物体后这个数应该显著下降。')
A('')
A('## 5. w_obj 选值')
A('')
A('| 情形 | w=0 | w=0.5 | w=1.0 | w=2.0 |')
A('|---|---|---|---|---|')
for k in KIND_ORDER:
    A(f"| {k} | " + ' | '.join(f(rel(table[k][v]['M3onpath.step_p95'], table[k]['static']['M3onpath.step_p95']),1)+'%' for v in ['dyn0','dyn05','dyn1','dyn2']) + ' |')
A('')
A('（数值是相对 static 的 M3.onpath.step_p95 变化百分比，负=变好。）')
A('')
A('解读：`w_obj` 越大，缝越偏向"没有帧差活动"的列；在**转动帧**这等于把缝往还没被场景流动扫到的空档里推，`w_obj=1.0` 已把修正量吃满；在静帧 `w_obj` 不起作用（掩膜为空）。**本数据给不出"w_obj=1 优于 0.5"的可靠证据**，建议若能进运行时再沿 `w_obj=0.5…1.0` 做在线 A/B，而不是先在离线定死。')
A('')
A('## 6. 运行时可行性估算')
A('')
A('- **数据量**：逐帧缝偏移表 = `768 行 × 4 缝 × int16` = **6144 B/帧**；只存相对静态缝的 `int8` 偏差（实测 |Δ| ≤ 58 px，±127 够用）= **3072 B/帧**；若 8 行抽 1 行 + 线性插值 = **768 B/帧**。30 fps 时 int16 全表 ≈ 184 KB/s，int8 抽行 ≈ 23 KB/s。')
A('- **CPU**：本机（aarch64）实测 DP（4 条缝）在 1/8 网格 `0.034 s`、1/4 网格 `0.067 s`、全分辨率 `0.82 s`（单线程）。含 4 路 1840² 解码 + 1/8 重采样 + 能量 + DP 的整条链路实测 **0.38 s/帧**（900 帧 346 s）。')
A('- **结论**：`1/4` 网格 DP 已超 30 fps 预算（33 ms），全分辨率绝对不行。若要进运行时，至少需要：DP 降到 1/8（96 行）且只对 96 行做 Viterbi（≈4–6 ms）、能量图用 int8/定点、并接受"每 2–4 帧重解一次 + 帧间插值"。粗略估计单核 8–12 ms 可行，但**这会牺牲缝的精度与物体避让的选择性**——在本数据上已经证明精度换不来可见收益，所以不建议现在进运行时。')
A('')
A('## 7. 局限与下一步')
A('')
A('1. **没有干净的行人穿缝样本**：帧差掩膜在转动帧是全局流动（覆盖 40–54%），在静帧为空。要回答"行人下值不值得"，需要一段**机位静止 + 行人横向穿过某条缝**的素材（或人工合成：把一段行人前景合成到静止 pano 的缝上，再验证动态缝能不能避开）。')
A('2. **yaw 结论可信度中等**：本片 p95 yaw 仅 3.3°/s，>15°/s 只有 1 帧；peak 30°/s 的"运动片段"更像另一条 clip（`output/20261208-1905_motionreal_v1` 有 622 帧运动曲线）。要在 yaw 上下强结论，应在真正 30°/s 的片段上复核。')
A('3. **28 px 近场视差**是静态、随深度分层，动态缝无法消掉它；动态缝只能改变"哪一列被切"，不能改变"切下去差多少"。这也是 yaw 下收益必然小的根本原因。')
A('4. **平移**完全没测。')
A('')
A('## 8. 复跑')
A('')
A('```bash')
A('cd /home/a1/hik-4/avm_pipeline')
A('python3 output/20261209-1240_seamdyn_v1/dyn_stage1.py      # ~6 min，900 帧能量图+双链 DP -> _stage1.npz')
A('python3 output/20261209-1240_seamdyn_v1/dyn_select.py      # 选代表性帧 -> _selection.json')
A('python3 output/20261209-1240_seamdyn_v1/dyn_stage3.py      # 渲染+硬指标 -> _records.json, metrics.csv, pano png')
A('python3 output/20261209-1240_seamdyn_v1/dyn_figs.py        # 图')
A('python3 output/20261209-1240_seamdyn_v1/dyn_report.py      # 本报告 + manifest')
A('```')
A('')
A('### 改动清单')
A('')
A('- 新增 `avm_pipeline/src/seam_dyn.py`（新模块，不被任何现有模块 import；`object_mask` 有 6 灰度级噪声下限，`seam_content_metric` 支持 per-pair 掩膜）。')
A('- 本目录脚本：`dyn_stage1.py`、`dyn_stage3.py`、`dyn_select.py`、`dyn_figs.py`、`dyn_report.py` + 调查脚本 `_probe_*.py`（记录了权重语义与列序的逆向过程）。')
A('- 未修改任何已有文件。')
open(f'{OUT}/{PREFIX}report.md', 'w').write('\n'.join(lines) + '\n')
print('report written; verdict:', json.dumps(verdict, indent=1))
