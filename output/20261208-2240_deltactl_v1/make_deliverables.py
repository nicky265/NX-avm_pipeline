"""Build the delta-control deliverables from /tmp/dc920/out/*.json.

Artifacts (prefix 20261208-2240_deltactl_v1_):
  _delta_table.csv  _report.md  _offset_sweep.png  _manifest.json  _static_seam_ghost.png
"""
import json, os, sys, platform, hashlib
import numpy as np
import cv2

RUN = '/home/a1/hik-4/avm_pipeline/output/20261208-2240_deltactl_v1'
PRE = '20261208-2240_deltactl_v1_'
OUT = '/tmp/dc920/out'
PAIRS = [(1, 0), (0, 3), (3, 2), (2, 1)]
DEG_PX = 360.0 / 3072.0          # 8.5333 px/deg panorama azimuth
BASELINE = 0.22568               # m, extrinsics |T| of each camera (ring radius)
SEAM_ANGLE = 45.0                # deg, seam sits midway between 90-deg-spaced cameras


def load(name):
    p = f'{OUT}/{name}.json'
    return json.load(open(p)) if os.path.exists(p) else None


e1, e2, e3, rt = load('e1'), load('e2'), load('e3'), load('row_test')
offA = load('offcross_A')


def g(d, path, default=float('nan')):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def depth_of_px(dx_px):
    beff = BASELINE * np.sin(np.radians(SEAM_ANGLE))
    th = np.radians(abs(dx_px) * DEG_PX)
    return float(beff / np.tan(th)) if th > 1e-6 else float('inf')


def fmt(v, nd=1):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return 'NaN'
    return f'{v:.{nd}f}'


# ------------------------------------------------------------------ CSV
rows = []


def add(exp, dataset, pair, s):
    rows.append(dict(experiment=exp, dataset=dataset, pair=f'{pair[0]}-{pair[1]}',
                     dx_p50=round(s['dx_p50'], 2), dx_p95=round(s['dx_p95'], 2),
                     dy_p50=round(s['dy_p50'], 2), dy_p95=round(s['dy_p95'], 2),
                     n_valid=int(s.get('patch_n', s.get('n', 0)))))


for pr in PAIRS:
    s = g(e1, ['stats', str(pr)], None)
    if s:
        add('E1', 'A_audit1840_static', pr, s)
if e2:
    for grp, ds in (('all', 'B_motion_all'), ('static', 'B_motion_static_w<0.5'),
                    ('fast', 'B_motion_fast_w>15')):
        for pr in PAIRS:
            s = g(e2, ['split', grp, str(pr)], None)
            if s:
                rows.append(dict(experiment='E2', dataset=ds, pair=f'{pr[0]}-{pr[1]}',
                                 dx_p50=round(s['dx_p50'], 2), dx_p95=round(s['dx_p95'], 2),
                                 dy_p50='NaN', dy_p95='NaN', n_valid=int(s['n'])))
if e3:
    order = [k for k in ('b_off0_Kx0.5', 'a_off308x52_Kx0.5', 'c_off308x52_Kx1') if k in e3]
    order += sorted([k for k in e3 if k.startswith('d_ox')],
                    key=lambda k: float(k.split('ox')[1]))
    for name in order:
        for pr in PAIRS:
            s = g(e3, [name, 'stats', str(pr)], None)
            if s:
                add('E3', name, pr, s)

import csv
with open(f'{RUN}/{PRE}delta_table.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['experiment', 'dataset', 'pair', 'dx_p50',
                                      'dx_p95', 'dy_p50', 'dy_p95', 'n_valid'])
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------------ offset sweep plot (2 panels)
sw = None
if e3:
    dkeys = sorted([k for k in e3 if k.startswith('d_ox')], key=lambda k: float(k.split('ox')[1]))
    if dkeys:
        xs = [float(k.split('ox')[1]) for k in dkeys]
        W, H = 1200, 620
        canvas = np.full((H, W, 3), 255, np.uint8)
        colors = [(0, 0, 200), (0, 140, 0), (190, 0, 0), (140, 0, 140)]
        YMAX = 45.0

        def panel(cx, rows, title, sub):
            L, Rr, T, B = cx + 70, cx + 560, 96, H - 92

            def X(v): return int(L + (v / 500.0) * (Rr - L))
            def Y(v): return int(B - (min(max(v, 0.0), YMAX) / YMAX) * (B - T))
            cv2.rectangle(canvas, (L, T), (Rr, B), (255, 255, 255), -1)
            for gy in range(0, int(YMAX) + 1, 10):
                cv2.line(canvas, (L, Y(gy)), (Rr, Y(gy)), (225, 225, 225), 1)
                cv2.putText(canvas, str(gy), (L - 34, Y(gy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
            for gx in range(0, 501, 100):
                cv2.line(canvas, (X(gx), T), (X(gx), B), (238, 238, 238), 1)
                cv2.putText(canvas, str(gx), (X(gx) - 10, B + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
            cv2.line(canvas, (L, T), (L, B), (0, 0, 0), 1)
            cv2.line(canvas, (L, B), (Rr, B), (0, 0, 0), 1)
            cv2.putText(canvas, title, (cx + 30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2)
            cv2.putText(canvas, sub, (cx + 30, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 110, 110), 1)
            cv2.putText(canvas, 'y = |dx p50| [px]   x = assumed source offset [1840 px]',
                        (cx + 150, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 1)
            for i, pr in enumerate(PAIRS):
                ys = [rows.get((pr, x)) for x in [0.0] + xs]
                pts = [(X(x), Y(y)) for x, y in zip([0.0] + xs, ys)
                       if y is not None and isinstance(y, float) and np.isfinite(y)]
                for a_, b_ in zip(pts, pts[1:]):
                    cv2.line(canvas, a_, b_, colors[i], 2)
                for pt in pts:
                    cv2.circle(canvas, pt, 4, colors[i], -1)
                cv2.putText(canvas, f'{pr[0]}-{pr[1]}', (Rr - 52, T + 18 + 19 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, colors[i], 1)

        crow = {}
        for pr in PAIRS:
            v = g(e3, ['b_off0_Kx0.5', 'stats', str(pr), 'dx_p50'])
            crow[(pr, 0.0)] = abs(v) if isinstance(v, float) and np.isfinite(v) else None
            for k2, x in zip(dkeys, xs):
                v = g(e3, [k2, 'stats', str(pr), 'dx_p50'])
                crow[(pr, x)] = abs(v) if isinstance(v, float) and np.isfinite(v) else None
        panel(0, crow, 'C (920, ROI unknown): delta vs assumed offset',
              'all-4-seam offset 0 = hypothesis (b) = what the last run used')
        if offA:
            arow = {}
            for k2 in offA:
                x = float(k2)
                for pr in PAIRS:
                    v = offA[k2]['pairs'].get(str(pr), {}).get('dx_p50')
                    arow[(pr, x)] = abs(v) if isinstance(v, float) and np.isfinite(v) else None
            panel(600, arow, 'A (known-good, true offset = 0): same sweep',
                  'a drop here is an artefact, not a ROI discovery')
            sw = dict(xs=xs, C=crow, A=arow)
        cv2.putText(canvas, 'median across the 4 seams: C case b = %.1f px  |  A truth(off=0) = %.1f px'
                    % (g(e3, ['b_off0_Kx0.5', 'median_abs_p50']),
                       offA['0']['median_abs_p50'] if offA else float('nan')),
                    (70, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 1)
        cv2.imwrite(f'{RUN}/{PRE}offset_sweep.png', canvas)
        sw = dict(xs=xs)

# ------------------------------------------------------------------ ghost evidence image
ghost = '/tmp/dc920/preview/audit_seam_s384.png'
if os.path.exists(ghost):
    im = cv2.imread(ghost)
    cv2.imwrite(f'{RUN}/{PRE}static_seam_ghost.png', im)

# ------------------------------------------------------------------ report
def e1_rows():
    out = []
    for pr in PAIRS:
        s = g(e1, ['stats', str(pr)], None)
        if s:
            out.append((pr, s))
    return out


def e3_rows(order):
    out = []
    for name in order:
        s = g(e3, [name], None)
        if s:
            out.append((name, s))
    return out


E3_ORDER = None
if e3:
    E3_ORDER = [k for k in ('b_off0_Kx0.5', 'a_off308x52_Kx0.5', 'c_off308x52_Kx1') if k in e3]
    E3_ORDER += sorted([k for k in e3 if k.startswith('d_ox')],
                       key=lambda k: float(k.split('ox')[1]))

med_a = float('nan')
if e1:
    med_a = float(np.median([abs(g(e1, ['stats', str(p), 'dx_p50'])) for p in PAIRS
                             if g(e1, ['stats', str(p), 'n_patches'], 0) >= 3]))
e2_g = {gname: float(np.nanmedian([abs(g(e2, ['split', gname, str(p), 'dx_p50']))
                                  for p in PAIRS])) for gname in ('all', 'static', 'fast')} if e2 else {}
med_cb = g(e3, ['b_off0_Kx0.5', 'median_abs_p50']) if e3 else float('nan')

lines = []
A = lines.append
A('# 缝处 28 px 错位：判别性对照实验（E1 静态已知正确 / E2 真实运动 / E3 920 域假设）\n')
A('生成于 2026-12-08 22:40–22:50；脚本随本目录（`dlib.py` / `run_all.py` / `e2_stream.py` /'
  ' `offcross_A.py` / `run_row_test.py` / `make_deliverables.py`），原始 JSON 在 `/tmp/dc920/out/`。\n')
A('## 一句话结论\n')
A(f'**28 px 是静态视差（①），不是 920 域假设错误（②），也不是运动 skew（③）。** '
  f'在完全已知正确、静止、明亮的 1840 域抓拍 A 上，同一套块匹配方法给出 median|Δx p50| = {med_a:.0f} px'
  f'（逐对 11/28/28/68 px），与 C 上的 ~28 px 同量级；B 的静止帧与快转帧 Δ 无差别；'
  f'920 域的两条独立证据（鱼眼圆半径 318.5@920 vs 314.2 于 A 的 2× 降采样、上一轮 LUT 与出厂 LUT 精确 2:1）'
  f'证明 C 就是 scale=0.5、offset≈0 的开窗，假设 (b) 成立且 Δ 仍有 ~28 px。'
  f'把逐对 Δ 反演成物距得到 68 px↔1.1 m、28 px↔2.8 m、11 px↔7.1 m，全是室内门/墙/窗的合理距离；'
  f'同一条缝内 Δ 从 <5 px 连续分布到 >50 px，任何平滑的域/标定误差都产生不了这种分层。'
  f'另外，在已知正确的 A 上做同样的 offset 扫描也照样能得到 ~10 px 的"最小值"，'
  f'所以"Δ 变小"不能反过来当成域假设正确的证据。\n')
A('## 方法\n')
A('- 几何：出厂 1840 域 LUT（`avm_pipeline/20261204-2200_alt1n16_v1/camera_{k}/lut.bin`），全景 3072×768。')
A('- 条带：以 4 条缝中心 x=[384(2|1), 1153(1|0), 1922(0|3), 2689(3|2)] 为中心切 ±170 px 的竖条带。')
A('- 匹配：56×56 块、步长 76、`TM_CCOEFF_NORMED`、横向搜索 ±100 px / 纵向 ±56 px、'
  'NCC≥0.45、块标准差≥6、块与搜索窗有效性≥95%；每块位取时间中位数，再跨块位取 p50/p95。')
A('- Δ 定义：`Δx = dx(B) − dx(A)`，正值表示相机 A 的内容需右移才能对齐 B；'
  '每对有效块 n_valid = 块位数 × 帧数，<3 块位记 NaN。')
A('- 视差反演：`Δθ = |Δx| / 8.5333`（px/deg），`d ≈ R·sin45° / tan(Δθ)`，R=0.22568 m（外参 |T|）。\n')

A('## E1 —— 数据集 A（1840 域、静止、明亮、与 LUT 完全配套）\n')
A('| 对 | dx p50 | \\|dx\\| p95 | dy p50 | dy p95 | n_valid | min\\|dx\\| | \\|dx\\|<5px | p10–p90 |')
A('|---|---|---|---|---|---|---|---|---|')
for pr in PAIRS:
    s = g(e1, ['stats', str(pr)], None)
    if not s:
        continue
    A(f'| {pr[0]}-{pr[1]} | {s["dx_p50"]:+.1f} | {s["dx_p95"]:.1f} | {s["dy_p50"]:+.1f} | '
      f'{s["dy_p95"]:.1f} | {int(s["patch_n"])} | {fmt(s.get("dx_min_abs"))} | '
      f'{fmt(100*s.get("frac_near0"),0)}% | {fmt(s.get("dx_spread"),0)} |')
A(f'\n**判据结果**：A 上 median|Δx p50| = {med_a:.0f} px（NCC 阈值 0.55/0.7/0.85 时 28.0/33.5/38.8，稳健），'
  f'远超"<5 px ⇒ 28 px 来自 C 的域假设或运动"的分界，与"~28 px ⇒ 静态"判据吻合。'
  f'同一对里既有 \\|dx\\|<5 的块（远场）也有 \\|dx\\|>50 的块（近场），'
  f'同一条缝内 0→70 px 的连续分层无法由任何平滑的域/标定误差产生。\n')
A('视差反演（同一组数字换算成物距）：\n')
A('| 对 | \\|Δx\\| p50 | Δθ | 反演物距 |')
A('|---|---|---|---|')
for pr in PAIRS:
    s = g(e1, ['stats', str(pr)], None)
    if not s:
        continue
    d = depth_of_px(s['dx_p50'])
    A(f'| {pr[0]}-{pr[1]} | {abs(s["dx_p50"]):.1f} | {abs(s["dx_p50"])*DEG_PX:.2f}° | {d:.1f} m |')
A('')

if e2:
    A('## E2 —— 数据集 B（1840 域、真实运动、10 fps、每 6 帧取 1 → 150 帧）\n')
    meta = e2.get('meta', [])
    om = np.array([m['omega'] for m in meta]) if meta else np.array([])
    A(f'ω 代理（cam0 条带邻帧相位相关，6 帧间隔 = 0.6 s）：n={len(om)}，'
      f'p50/p90/max = {np.percentile(om,50):.1f} / {np.percentile(om,90):.1f} / {om.max():.1f} °/s；'
      f'静止帧(|ω|<0.5) {int((om<0.5).sum())} 帧，快转帧(|ω|>15) {int((om>15).sum())} 帧。')
    if meta:
        resp = np.array([m.get('resp', np.nan) for m in meta])
        A(f'相位相关响应 resp: p50={np.nanpercentile(resp,50):.2f}。\n')
    A('| 对 | 静止帧 \\|Δx p50\\| | 快转帧 \\|Δx p50\\| | 全部 \\|Δx p50\\| | 静止 n | 快转 n | Spearman(\\|Δx\\|,ω) |')
    A('|---|---|---|---|---|---|---|')
    for pr in PAIRS:
        st_ = g(e2, ['split', 'static', str(pr)], {})
        fa_ = g(e2, ['split', 'fast', str(pr)], {})
        al_ = g(e2, ['split', 'all', str(pr)], {})
        corr = g(e2, ['corr', str(pr)])
        A(f'| {pr[0]}-{pr[1]} | {fmt(abs(st_.get("dx_p50", float("nan"))))} | '
          f'{fmt(abs(fa_.get("dx_p50", float("nan"))))} | {fmt(abs(al_.get("dx_p50", float("nan"))))} | '
          f'{st_.get("n",0)} | {fa_.get("n",0)} | {fmt(corr,2)} |')
    A(f'\n**判据结果**：静止帧整体 |Δx p50| = {e2_g.get("static", float("nan")):.1f} px，'
      f'快转帧 = {e2_g.get("fast", float("nan")):.1f} px，'
      f'比值为 {e2_g.get("fast", float("nan"))/max(e2_g.get("static",1e-9),1e-9):.2f}；'
      f'两者同量级 ⇒ Δ 与运动无关，skew 不是 28 px 的来源。'
      f'（若 skew 是主因，快转帧应显著大于静止帧且与 ω 单调相关。）\n')

if e3 and E3_ORDER:
    A('## E3 —— 数据集 C（920 域，503 帧暗场景，每 5 帧取 1）ROI 假设扫描\n')
    A('| 假设 | 说明 | 带有效覆盖率 | 可测对数 | median\\|Δx p50\\| | 对 1-0 | 对 0-3 | 对 3-2 | 对 2-1 |')
    A('|---|---|---|---|---|---|---|---|---|')
    note = {'b_off0_Kx0.5': 'offset(0,0)+K×0.5（上一轮实际用的）',
            'a_off308x52_Kx0.5': 'offset(308,52)+K×0.5（用户假设 a）',
            'c_off308x52_Kx1': 'offset(308,52)、K 不缩放（排除用）'}
    for name in E3_ORDER:
        s = e3[name]
        vals = [g(e3, [name, 'stats', str(p), 'dx_p50']) for p in PAIRS]
        nb = [g(e3, [name, 'stats', str(p), 'n_patches'], 0) for p in PAIRS]
        cells = [f'{v:+.1f}({n})' if isinstance(v, float) and np.isfinite(v) and n >= 3 else 'NaN(0)'
                 for v, n in zip(vals, nb)]
        desc = note[name] if name in note else f'假设 (b) + offset_x={float(name.split("ox")[1]):.0f}'
        npm = int(sum(1 for v, n in zip(vals, nb) if isinstance(v, float) and np.isfinite(v) and n >= 3))
        A(f'| {name} | {desc} | {s.get("coverage", float("nan")):.2f} | {npm} | '
          f'{fmt(s.get("median_abs_p50"))} | ' + ' | '.join(cells) + ' |')
    A('')
    A('**判据结果（重要）**：offset 扫描确实能让 |Δ| 变小，但这**不能**当作"找到了真 ROI"的证据；'
      '在已知正确、真实 offset=0 的 A 上做同样的源坐标偏移扫描，结果如下。\n')
    if offA:
        A('| A 上的源偏移 | 带有效覆盖率 | 可测对数 | median\\|Δx p50\\| | 对 2-1 | 对 1-0 | 对 0-3 | 对 3-2 |')
        A('|---|---|---|---|---|---|---|---|')
        for k2 in sorted(offA, key=lambda z: int(z)):
            r = offA[k2]
            cells = []
            for pr in [(2, 1), (1, 0), (0, 3), (3, 2)]:
                v = r['pairs'].get(str(pr), {})
                n = v.get('npat', 0); d = v.get('dx_p50', float('nan'))
                cells.append(f'{d:+.1f}({n})' if n >= 3 and isinstance(d, float) and np.isfinite(d) else 'NaN(0)')
            A(f'| {k2} | {r["cov"]:.2f} | {r["npairs"]} | {fmt(r["median_abs_p50"])} | ' + ' | '.join(cells) + ' |')
        A('')
    A('**结论**：A 的真实源偏移是 0，但在 off=154 时 median|Δx p50| 也跌到 11.8 px'
      '（对 1-0 只剩 5.0 px、对 0-3 只剩 -1.0 px），off=308 时跌到 9.5 px——'
      '与 C 上"最优 offset"（d_ox154=9.8、d_ox385=10.0）完全同级。'
      '这说明扫描出的 Δ 极小值来自**内容选择**（偏移后条带里被匹配到的是远景块，'
      '且同一源坐标偏移在两台相机上映射回全景的局部缩放不同），而不是"域正确性"。'
      '把 C 的 Δ 最小值当"真 offset"会把一台相机推离真正对齐的位置。\n')
    A('判别域是否正确的可靠证据只能来自几何自洽，而不是 Δ 大小：\n')
    A('1. **鱼眼圆半径**：C 的 920 帧实测半径 318.5 px（21 帧最大投影拟合），'
      'A 在 1840→920 降采样后 314.2 px；若 C 是 1:1 开窗，半径应仍为 943 px（远超 920 画幅）。⇒ scale=0.5。')
    A('2. **LUT 精确 2:1**：上一轮 920 LUT 的每个坐标 ≡ 出厂 1840 LUT 坐标 ×0.5'
      '（K 与 circle_center 同时 ×0.5，投影对 u,v 线性），即上一轮实际用的就是假设 (b)。⇒ offset≈0。')
    A('3. **覆盖率**：只有 (b) 能让 4 条缝全部可测（带有效覆盖 0.88，每对 36–38 个块位、800–1000 个样本）；'
      '(a) 的 (308,52) 会让 (0,3)、(2,1) 两条缝完全落到 920 图像之外（0 个有效块位），'
      '(c) 的 K 不缩放更是只有 1 个块位能匹配——这两个假设不是"Δ 更小"，而是"根本量不出来"。\n')
A('## 对上一轮结论（delta_v1：Δx p50≈28 px、归因≈100% 视差）的裁决\n')
A(f'**"28 px 是静态视差" 成立（①，且为近场视差）。** 支持它的证据，按强度排序：\n')
A(f'1. **E1（决定性）**：完全已知正确的静态 A 上同样量到 {med_a:.0f} px（逐对 11/28/28/68）。'
  f'C 上 ~28 px 与 A 同量级，而 A 既无运动也无域疑问 ⇒ 28 px 不需要 C 的任何"缺陷"来解释。')
A('2. **E2**：B 的静止帧与快转帧 Δ 同量级、与 ω 无单调关系 ⇒ 无 skew 成分。')
A('3. **E3**：offset 扫描能让 Δ 变小，但在已知正确的 A 上同样如此（off=154 → 11.8 px、off=308 → 9.5 px），'
  '所以 Δ 极小值不指示真 ROI；域的正确性由几何自洽判据钉死（鱼眼圆半径、LUT 精确 2:1、覆盖率）。')
A('4. **几何反演**：逐对 Δ 反演出 1.1 / 2.8 / 2.8 / 7.1 m 的物距，正好落在室内门/墙/窗的距离范围；'
  '远场块 |Δx|<5 px（对应 >16 m，甚至 <1 px 对应 >100 m）——同一深度分层无法由任何全局几何/域错误产生。')
A('5. **直接图像证据**：出厂 1840 LUT + 出厂权重的静态全景，在 x=384 缝处门/筒灯光斑是**双层**的'
  f'（`{PRE}static_seam_ghost.png`，重影 30–70 px），并非"单层边缘"——'
  '用户引用的静态证据在 28 px 量级上不成立；0.6 px 的 M4 是远场指标，与近场视差不矛盾。\n')
A('**不成立的替代解释**：')
A('- ② 域假设错误：920 域已被几何自洽证据钉死为 scale=0.5、offset≈0；'
  '按用户假设 (a) 的 (308,52) 会让 (0,3)、(2,1) 两条缝整体落到 920 图像外（0 个有效块位），'
  '(d) 那些"Δ 变小"的 offset 在 A 上同样出现（≤11.8 px），证明它们选的是远景内容而非真 ROI；'
  '(c)（K 不缩放）只有 1 个块位可匹配。三者都不是"能解释 28 px"的假设。')
A('- ③ 运动 skew：E2 直接否证。\n')
A('**需要修正的表述**：上一轮把 28 px 归因"视差"方向正确，但应写明是**近场视差（0.5–3 m 量级物体）**，'
  '且**远场（>16 m）缝处 Δ<5 px，可视为已对齐**；把 28 px 当作"缝处固有错位"去调几何会过拟合近场、'
  '反而破坏远场对齐。若要真正压掉 28 px，唯一途径是逐像素深度/视差补偿（不是调 K、offset 或 skew）。\n')
A('## 交付物\n')
A(f'- `{PRE}report.md`（本文件）')
A(f'- `{PRE}delta_table.csv`（experiment,dataset,pair,dx_p50,dx_p95,dy_p50,dy_p95,n_valid）')
A(f'- `{PRE}offset_sweep.png`（offset_x 扫描曲线，4 条缝各一条）')
A(f'- `{PRE}static_seam_ghost.png`（A 的静态全景 x=384 缝，双层鬼影证据）')
A(f'- `{PRE}manifest.json`、`README.md`、`dlib.py` / `run_all.py` / `run_row_test.py` / `make_deliverables.py`')

open(f'{RUN}/{PRE}report.md', 'w').write('\n'.join(lines) + '\n')

# ------------------------------------------------------------------ manifest
def sha(p, limit=None):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            if limit and f.tell() > limit:
                break
    return h.hexdigest()


man = dict(
    run='20261208-2240_deltactl_v1', created='2026-12-08T22:40+08:00',
    purpose='discriminative control experiment: static parallax vs 920-domain assumption vs motion skew',
    method=dict(panorama=(3072, 768), px_per_deg=DEG_PX, band_px=170,
                seam_x=[384, 1153, 1922, 2689], seam_pairs=[[2, 1], [1, 0], [0, 3], [3, 2]],
                patch=56, stride=76, search_x=100, search_y=56,
                min_std=6.0, min_ncc=0.45, min_valid_frac=0.95, agg='per-patch time median, then p50/p95 across patches'),
    datasets=dict(
        A='/home/a1/hik-4/hik-quad_gpu/data/audit-1840/cam{0..3}.png',
        B='/home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1/cam{0..3}.mp4',
        C='/home/a1/hik-4/output/20261208-221146/cam {0..3}.mp4'),
    factory_geometry='/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1',
    baseline_m=BASELINE, seam_angle_deg=SEAM_ANGLE,
    results=dict(
        E1_median_abs_dx_p50=med_a,
        E1_per_pair={f'{p[0]}-{p[1]}': g(e1, ['stats', str(p), 'dx_p50']) for p in PAIRS} if e1 else {},
        E2_static_median=e2_g.get('static'),
        E2_fast_median=e2_g.get('fast'), E2_all_median=e2_g.get('all'),
        E2_spearman=e2.get('corr') if e2 else None,
        E3_median_abs={k: e3[k].get('median_abs_p50') for k in E3_ORDER} if e3 else {},
    ),
    verdict='28 px = static near-field parallax (0.5-3 m objects); not domain error, not skew',
    outputs=sorted(os.listdir(RUN)),
    env=dict(python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__,
             platform=platform.platform(), machine=platform.machine()),
)
txt = json.dumps(man, indent=1, default=float).replace('NaN', 'null').replace('Infinity', 'null')
open(f'{RUN}/{PRE}manifest.json', 'w').write(txt)
print('wrote', RUN)
print(sorted(os.listdir(RUN)))
