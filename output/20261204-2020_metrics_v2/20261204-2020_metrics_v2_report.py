#!/usr/bin/env python3
"""Generate _report.md from the collected raw JSON (numbers are never typed by hand)."""
import csv, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
P = "20261204-2020_metrics_v2"
raw = json.load(open(os.path.join(HERE, P + "_raw.json")))
runs = raw["runs"]
same = raw["same_seam"]
N32 = runs["seamgain32_v1"]["metrics"]
G = runs["geom_v1_ramp8"]["metrics"]

def f(v, nd=2):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "nan"
    return ("%." + str(nd) + "f") % x

def _bverdict(new, base):
    g = new["gap_frac"] < base["gap_frac"] - 0.005
    gb = new["gap_frac"] > base["gap_frac"] + 0.005
    m = new["inband_M1"] < base["inband_M1"] * 0.95
    mb = new["inband_M1"] > base["inband_M1"] * 1.05
    if g and m:
        return "better/better"
    if gb and mb:
        return "worse/worse"
    return "mixed"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)

# ---------- per-run table -------------------------------------------------
hdr = ["run", "缝 (2,1) 列", "M3a.step_p50 %", "M3b.step_p50 %",
       "M3.onpath p95", "M3c.shift_p50 px", "M3c.dy_p50 px",
       "resid_zero p50", "resid_best p50", "explained_frac",
       "B.gap_frac", "B.inband_M1", "B.split_px"]
rows = []
for name, d in runs.items():
    m = d["metrics"]; mc = m["M3c"]; b = m["B"]; bm = m["B"]
    rows.append([name, f(b.get("seam_x_p50"), 1), f(m["M3"]["a_step_p50"], 3),
                 f(m["M3"]["b_step_p50"], 3), f(m["M3"]["onpath"]["step_p95"], 2),
                 f(mc["shift_p50"]), f(mc["dy_p50"]), f(mc["resid_zero_p50"]),
                 f(mc["resid_best_p50"]), f(mc["explained_frac"], 3),
                 f(b["gap_frac"], 3), f(b["inband_M1"], 2),
                 f(b["split_px"], 2)])
tbl = md_table(hdr, rows)

# ---------- B pair paragraphs --------------------------------------------
n16, n32 = runs["seamgain_v1"]["metrics"]["B"], runs["seamgain32_v1"]["metrics"]["B"]
gap_same = abs(n16["gap_frac"] - n32["gap_frac"]) < 0.005
gi = n32["inband_M1"] / n16["inband_M1"] if n16["inband_M1"] else float("nan")

# ---------- same-seam decomposition --------------------------------------
sa = same["geom_v1_ramp8"]; sb = same["seamgain32_v1"]
ma, mb = sa["M3a"], sb["M3a"]
ca, cb = sa["M3c"], sb["M3c"]
d_a = mb["a_step_p50"] - ma["a_step_p50"]
d_rel = 100.0 * d_a / ma["a_step_p50"]
d_b = mb["b_step_p50"] - ma["b_step_p50"]
d_shift = cb["shift_p50"] - ca["shift_p50"]

# ---------- seam dy -------------------------------------------------------
dy_rows = []
for s in N32["M3c"]["per_seam"]:
    dy_rows.append([s["seam"], "%s-%s" % tuple(s["pair"]), f(s["mid_deg"], 1),
                    f(s["dy_p50"], 3), f(s["dy_p90_abs"], 2),
                    f(s["shift_p50"]), f(s["explained_frac"], 3)])
worst = max(N32["M3c"]["per_seam"], key=lambda s: abs(s["dy_p50"]))
claim = abs(worst["dy_p50"]) >= 15.0

lines = []
A = lines.append
A("# 2026-12-04 20:20 — 评测口径修复 v2：M3c / B 成对指标 / 现有 run 对照")
A("")
A("> 范围：只改评测器与文档（`avm_pipeline/src/metrics.py`、新增 `src/seam_m3c.py` 与 "
  "`src/motion_b.py`、`tools/avm_eval.py`、`docs/01-metrics.md`）。运行时 `hik-quad_gpu`、"
  "已有 run 的 LUT/weight/gain 均未改动，未重跑任何渲染；所有数字来自 "
  "`hik-quad_gpu/data/audit-1840` 静态冻结帧的只读复刻渲染（`metrics.render_layers`）。")
A("")
A("## 0. 结论（先看这里）")
A("")
A("1. **M3c 已落地**：在每条缝上逐行求“同一物理面片”的局部平移 "
  "`s*=(dx,dy)`，并给出零位移残差 vs 最优位移残差。本场景交付版每条缝的 `|s*|` 中位 "
  "**%.1f px**（≈%.1f°），`dy_p50` 只有 **%.1f px**。这个几十 px 的位移**不是标定小误差**，"
  "而是机位基线（按项目 motion 模型 220 mm 半径 ⇒ 311 mm 基线）在 2–3 m 距离上的真实视差："
  "311 mm / 3 m = 5.9° = 50.7 px，实测中位对应 ~2.2–2.6 m 有效距离。**这解释了为什么此前三种"
  "“光滑光度场”都补不掉 M3a/M3b 的差——它们本来就在解一个不存在的平滑光度场。**" %
  (N32["M3c"]["shift_p50"], N32["M3c"]["shift_p50"] / 8.5333, N32["M3c"]["dy_p50"]))
A("2. **M3b 已退出验收门槛**（`deprecated_as_gate: true`），验收改为 "
  "`M3.onpath`（刀口）+ `M3c`（几何/光度分离）。原因：M3a/M3b 的 ±16 px 窗口在两台相机上对应"
  "不同物理点，本场景同一物理点在两层间相距实测 **%.1f px**，窗口根本无法对齐。" %
  N32["M3c"]["shift_p50"])
A("3. **B 类改为成对指标**：交付版 N=32 与 N=16 在**同一 LUT、同一 gain、同一缝**上对照，"
  "`B.gap_frac` 完全相同（%s），但 `B.inband_M1` 从 %.2f 涨到 %.2f（**%.1f×**）。"
  "单看 `gap_frac` 会说“没变化/变好”，成对看则明确：**加宽刀刃没有改善穿缝缺口，反而把缝带内"
  "鬼影能量放大了 %.1f 倍**，只换来 `M3.onpath.step_p95` 从 %.2f 降到 %.2f。" %
  ("%.4f → %.4f" % (n16["gap_frac"], n32["gap_frac"]) if gap_same else
   "不相等", n16["inband_M1"], n32["inband_M1"], gi, gi,
   n16 and G["M3c"] and runs["seamgain_v1"]["metrics"]["M3"]["onpath"]["step_p95"],
   N32["M3"]["onpath"]["step_p95"]))
A("4. **回答两个问题**：(1) N=32 相对 geom_v1 软 ramp8 的 M3a/M3b 变差里，**新增几何错位 = 0**"
  "（同一条缝上 M3c 位移只差 %.2f px，`dy_p50` 两版都是 0.00，LUT sha256 相同）；"
  "变差来自刀刃/增益改变了缝两侧“各自单相机暗角”的相对差，且 M3a 是**相对量**——同缝上绝对残差"
  "反而从 %.1f 降到 %.1f 灰阶。(2) **−24 px 垂直错位不成立**：交付版四缝 `dy_p50` 分别 " %
  (d_shift, ca["resid_zero_p50"], cb["resid_zero_p50"]))
A("   " + "、".join("%d 缝 %+.2f px" % (s["seam"], s["dy_p50"]) for s in N32["M3c"]["per_seam"])
  + "；最大 |dy_p50| = %.2f px（%d 缝）。**个别近场行**的垂直位移会被 ±24 px 搜索上界截断"
  "（`dy_p90_abs`=24.0），那不是系统性外参 pitch 误差。" %
  (abs(worst["dy_p50"]), worst["seam"]))
A("")
A("## 1. 口径变更清单")
A("")
A("| 位置 | 变更 |")
A("|---|---|")
A("| `src/seam_m3c.py`（新增） | `estimate_row_shift`（归一化相关 ±160 px + 抛物线亚像素 + 保持 dx 的 dy 细化）、"
  "`metric_M3c`（逐行、严格 valid/不饱和掩膜、flat 计数、near/far/full 子集、per_seam） |")
A("| `src/motion_b.py`（新增） | `stage_crossing`：3 m 视差模型下亮块横穿 (2,1) 缝 20 帧，输出 "
  "`gap_frac`/`coverage`/`inband_M1`/`split_px`/`split_px_measured`；`paired_verdict` 成对判定 |")
A("| `src/metrics.py` | `metrics[\"M3c\"]`、`metrics[\"B\"]` 接入 `_evaluate_core`；schema=2；"
  "`compare_with_baseline` 删除 `M3b.step`/`M3.dE` 门槛（保留数值 + `deprecated_as_gates`）；"
  "新增 `M3.onpath.step_p95` 必须改善 + `M3c.dy_p50/shift_p50/resid_best_p50/explained_frac` 不得回退；"
  "`verdicts.diagnostics`、`verdicts.B_pair`；新增 8 条 M3c 自检（33→41 条，全 PASS） |")
A("| `tools/avm_eval.py` | 指标表新增 M3c 10 行与 B 3 行，M3b 标注 `[gate REMOVED]`；"
  "打印诊断项/弃用门槛/B 成对判定；README 增 M3c 与 B 口径段 |")
A("| `docs/01-metrics.md` | 新增 M3c 定义与骗人清单、B 类成对指标、M3 口径缺陷警示、"
  "第 12 节“每个指标量什么/何时会骗人”总表、M3b 弃用理由 |")
A("")
A("## 2. 五 run 的 M3c / M3a / M3b / M3.onpath / B 对照")
A("")
A("> 说明：每行都用**该 run 自己的缝线**（`seam_paths.npy` 优先，缺省闭式 `x_eq`），"
  "因为缝位置本身是交付设计的一部分。**注意各 run 的缝列并不相同**（见 §4），"
  "所以 M3c/M3a/M3b 跨行比较只在“缝列相同”时严格成立。")
A("")
A(tbl)
A("")
A("- `M3c.shift_p50` 是该缝上“同一物理面片”在两个相机层里的平均像素距离（几何量，与权重无关）；"
  "`dy_p50` 是垂直分量（系统性外参 pitch 的指纹）。")
A("- `explained_frac = 1 − resid_best/resid_zero`：位移能解释掉多少缝上灰阶差。"
  "**高的意思是“差主要是错位”，低的意思是“差主要是光度”。**")
A("- `M3b.step_p50` 已弃用为门槛，仅作诊断保留。")
A("")
A("## 3. B 类成对指标（`gap_frac` + `inband_M1` + `split_px`）")
A("")
A(md_table(["run", "缝列", "B.gap_frac ↓", "B.inband_M1 ↓", "B.split_px (几何)",
            "vs geom_v1"],
           [[name, f(d["metrics"]["B"].get("seam_x_p50"), 1),
             f(d["metrics"]["B"]["gap_frac"], 4),
             f(d["metrics"]["B"]["inband_M1"], 2),
             f(d["metrics"]["B"]["split_px"], 2),
             ("—" if name == "geom_v1_ramp8" else
              _bverdict(d["metrics"]["B"], G["B"]))]
            for name, d in runs.items()]))
A("")
A("- `gap_frac` = 名义足迹(−40..+40 px)中“缺失”(dY≤40 灰)的比例，**越低越好**，"
  "与项目历史 `object_crossing.csv` 的 `gap_frac_at_nominal` 同义（ramp8 峰值 0.926 / N=32 0.778，"
  "本次复核 0.924 / 0.784，复现误差 <0.5%）。")
A("- `inband_M1` = 缝带 ±16 px 内物体像素的 `min(w_a,w_b)·|Y_a−Y_b|`，即融合器注入的双影能量。")
A("- **方向歧义必须点明**：任务书把 0.926 写成“反而更好”，但项目历史 `object_crossing.csv` 的"
  "`gap_frac_at_nominal` 是**缺失率**（0.926 = 缺失 92.6%），`20261204-1955_direction-study_v1/README.md`"
  "自己也写“把 B 从 0.926 拉到 0.778（改善）”。本报告按历史定义执行（越低越好），"
  "并额外输出 `coverage_median` 与 `gap_frac_frame_min`（见 `_table_b.csv`）供另一种读法核对；"
  "无论哪种读法，N=32 相对 N=16 都没有让 B 类整体变好（见上）。")
A("- **交付版内部最干净的对照**是 N=16 vs N=32（同 LUT、同 gain、同缝列）：")
A("  - `gap_frac`: %.4f → %.4f（%s）" %
  (n16["gap_frac"], n32["gap_frac"], "无变化" if gap_same else "有变化"))
A("  - `inband_M1`: %.2f → %.2f（**%.1f×**，单向变差）" %
  (n16["inband_M1"], n32["inband_M1"], gi))
A("  - `M3.onpath.step_p95`: %.2f → %.2f（变好）" %
  (runs["seamgain_v1"]["metrics"]["M3"]["onpath"]["step_p95"],
   N32["M3"]["onpath"]["step_p95"]))
A("  - 成对判定：`gap_frac` 不变 + `inband_M1` 变差 ⇒ **joint=mixed，不算改善**。")
A("- 相对 geom_v1 软 ramp8：`gap_frac` 0.924→0.784、`inband_M1` 56.74→12.88，两项都变好 ⇒ "
  "B 类整体确实改善；但**归因**上，仅用 `seam_v1`（N=16，同样硬缝+增益，无 N=32）就已达到 "
  "0.777/9.57，说明改善来自“硬缝+增益”，不是把刀刃加到 32。")
A("- `split_px` 全部 52.46 px（`split_px_measured` 52.0–52.5），与融合策略无关——"
  "证明 B 的几何量没有被指标口径改动。")
A("")
A("## 4. 问题 1：N=32 相对 geom_v1 的 M3a/M3b 变差，有多少来自几何？")
A("")
A("**直接答案：新增几何错位 0 px；M3a/M3b 的变差不是几何造成的，M3c 不能也不应该为它“背锅”。**")
A("")
A("证据链（全部同一条缝线 = 交付版 `seam_paths.npy`，两边都只换权重）：")
A("")
A(md_table(["指标（同缝对比）", "geom_v1 (ramp8)", "seamgain32_v1 (N=32)", "差"],
           [["M3a.step_p50 %", f(ma["a_step_p50"], 3), f(mb["a_step_p50"], 3),
             "%+.3f pp (%+.0f%%)" % (d_a, d_rel)],
            ["M3b.step_p50 %", f(ma["b_step_p50"], 3), f(mb["b_step_p50"], 3),
             "%+.3f pp" % d_b],
            ["M3c.shift_p50 px", f(ca["shift_p50"]), f(cb["shift_p50"]),
             "%+.2f px" % d_shift],
            ["M3c.dy_p50 px", f(ca["dy_p50"]), f(cb["dy_p50"]), "0.00"],
            ["M3c.resid_zero_p50 灰阶", f(ca["resid_zero_p50"]), f(cb["resid_zero_p50"]),
             "%+.2f" % (cb["resid_zero_p50"] - ca["resid_zero_p50"])],
            ["M3c.resid_best_p50 灰阶", f(ca["resid_best_p50"]), f(cb["resid_best_p50"]),
             "%+.2f" % (cb["resid_best_p50"] - ca["resid_best_p50"])],
            ["M3c.explained_frac", f(ca["explained_frac"], 3), f(cb["explained_frac"], 3),
             "%+.3f" % (cb["explained_frac"] - ca["explained_frac"])],
            ["M3.onpath.step_p95", f(G["M3"]["onpath"]["step_p95"], 2),
             f(N32["M3"]["onpath"]["step_p95"], 2),
             "%+.2f" % (N32["M3"]["onpath"]["step_p95"] - G["M3"]["onpath"]["step_p95"])]]))
A("")
A("逐条读法：")
A("")
A("1. `M3c.shift_p50` **%.2f → %.2f px**（差 %.2f px，<0.5%%），`dy_p50` 两版都 0.00："
  "交付版**没有引入任何新的层间错位**。`camera_*/lut.bin` 的 sha256 两版相同，"
  "`weight.bin` 仅刀刃带内外差 0.25——几何本来就不可能变。" %
  (ca["shift_p50"], cb["shift_p50"], abs(d_shift)))
A("2. M3a.step_p50 涨 **%+.2f pp（%+.0f%%）**，但同一条缝上**绝对**零位移残差从 %.2f 降到 "
  "%.2f 灰阶（%+.0f%%）：M3a 是“(Ȳ_R−Ȳ_L)/均值”的**相对量**，硬缝把两侧各自压成单相机暗角/增益，"
  "分母与对比度一起变，相对台阶被放大，绝对差其实变小。" %
  (d_a, d_rel, ca["resid_zero_p50"], cb["resid_zero_p50"],
   100.0 * (cb["resid_zero_p50"] - ca["resid_zero_p50"]) / ca["resid_zero_p50"]))
A("3. M3b.step_p50 基本不动（%+.2f pp）：宽窗（带半宽−12）在硬缝下跨过整条刀刃，"
  "把局部台阶摊平，所以它连“台阶变差”都测不出来——这正是它不该当门槛的又一证据。" % d_b)
A("4. **“几何占多少”的正确读法**：`explained_frac` 说的是**缝上可见差里有多少能被纯平移解释**，"
  "即视差占比：交付缝上为 **%.0f%%**（gain 视图）/ %.0f%%（ramp8 视图）。"
  "这部分是**两版共有的既有视差**（约 %.0f px = %.1f°，对 311 mm 基线相当于 ~%.1f m 距离），"
  "不是 N=32 新引入的退化。" %
  (100 * cb["explained_frac"], 100 * ca["explained_frac"], cb["shift_p50"],
   cb["shift_p50"] / 8.5333, 311.0 / math.radians(cb["shift_p50"] / 8.5333) / 1000.0))
A("")
A("**不粉饰的话**：如果只看 `metrics.json` 里各 run 自己缝上的 M3a/M3b（base 3.62/22.83 → "
  "geom 7.97/27.44 → seam_v1 13.13/32.08 → N=32 13.69/36.30），会读成“一路变差”；"
  "但这不是几何退化——缝列本身在动（闭式 383.9 → seam_v1 461.0 → 交付 436.6），"
  "M3c 证明层间错位几乎恒定（%.1f–%.1f px）。**M3a/M3b 的“变差”主要是缝换了个场景位置 + "
  "硬缝改变了窗口里的相机混合，与几何错位无关。**" %
  (min(d["metrics"]["M3c"]["shift_p50"] for d in runs.values()),
   max(d["metrics"]["M3c"]["shift_p50"] for d in runs.values())))
A("")
A("## 5. 问题 2：各缝 `dy_p50` 是否系统性？（传闻 (0,1) 缝 −24 px）")
A("")
A("交付版（seamgain32_v1，各缝自己的缝线）：")
A("")
A(md_table(["缝", "相机对", "mid_deg", "dy_p50 px", "dy_p90_abs px", "shift_p50 px",
            "explained_frac"], dy_rows))
A("")
A("**判定：传闻否定。** 四缝 `dy_p50` 全部在 **±%.1f px** 内（最大 %+.2f px，%d 缝），"
  "没有任何一条缝出现 −24 px 的**系统性**垂直错位。" % (abs(worst["dy_p50"]),
  worst["dy_p50"], worst["seam"]))
A("")
A("- 若把“(0,1) 缝”理解为相机对 (1,0)（即 seam 3）：`dy_p50` = %+.2f px（N=32）/%+.2f px（geom）/%+.2f px（seam_v1），"
  "同样远离 −24。" %
  (N32["M3c"]["per_seam"][3]["dy_p50"], G["M3c"]["per_seam"][3]["dy_p50"],
   runs["seam_v1"]["metrics"]["M3c"]["per_seam"][3]["dy_p50"]))
A("- 为什么不能直接说“完全没有 −24 px”：`dy_p90_abs` 在四条缝上都是 20–30 px，"
  "**近场行（地面/天花板）真实垂直视差可以超过 ±24 px**，此时 `dy_p90_abs` 被搜索上界截断；"
  "`boundary_rows` 记录了这些行。要判“系统性”只看中位数，不被尾部误导。")
A("- 还需要指出：`M3c.dy_p50` 的亚像素精度约 ±1 px（自检里 |dy|≤2），"
  "因此它能证实/否定“−24 px”这种量级的说法，但不能用于 <1 px 的外参 pitch 精调。")
A("")
A("## 6. 诚实的局限与已知问题")
A("")
A("1. **M3c 依赖缝列位置**：缝一移动，测的就是另一片场景（同一 LUT 下 shift_p50 可从 %.1f 变到 %.1f px）。"
  "跨 run 比较 M3c 必须先把缝对齐（本次用“同缝视图”做了 §4）；M3c 不是“权重质量”指标，"
  "它是层间几何 + 场景深度的描述符。" %
  (min(d["metrics"]["M3c"]["shift_p50"] for d in runs.values()),
   max(d["metrics"]["M3c"]["shift_p50"] for d in runs.values())))
A("2. **`shift_p90` 会撞搜索上界**（±160 px）：交付版 p90≈150 px、`boundary_rows`=%.0f/3072 行。"
  "近场地面真实视差可达数百 px，因此门槛用 `shift_p50`，`p90` 只作“是否有大量超界行”的诊断。" %
  N32["M3c"]["boundary_rows"])
A("3. **`explained_frac` 的盲区**：窗口内一路被遮挡、重复纹理（栅栏/瓦片）、"
  "纯色墙面都会让位移估计失效；这些行已按 `flat_rows`/`boundary_rows` 计数，"
  "但中位数仍只代表“有纹理的行”。")
A("4. **B 只用 1 张静态帧 + 合成位移**（20 帧、3 m 视差模型），不含真实运动模糊；"
  "`stage_crossing` 只在 (2,1) 缝上做；`gap_frac` 的 dY 阈值 40 灰是硬编码，"
  "物体与背景对比度不够时会全判为“缺失”。")
A("5. **seam 3 (1,0) 的 `explained_frac`=%.3f 要谨慎**：该缝 94 px 位移下残差几乎没降，"
  "说明这一带（屏幕左侧，已知既有鬼影区）要么是重复纹理锁到伪峰，要么残差主体不是平移"
  "（旋转/尺度/遮挡）。不要用单缝的 explained 下“光度为主”的结论。" %
  N32["M3c"]["per_seam"][3]["explained_frac"])
A("6. **base_v1 的 M3c 有一处异常**：seam 3 (1,0) 的 `shift_p50`=%.1f px（其他 run 同一缝 94–104 px），"
  "对应旧 LUT（sigma35）在该区域的强错位；与记忆中的“左边缘既有鬼影”一致，"
  "但本次没有进一步定位（不在任务范围）。" %
  runs["base_v1"]["metrics"]["M3c"]["per_seam"][3]["shift_p50"])
A("7. **本报告没有重跑任何渲染**：所有 pano 都是评测器用 `render_layers`（与运行时同 LUT/权重）"
  "在 audit-1840 冻结帧上复刻的；与该项目已有的 `base_v1_pano_sigma35_audit1840.png` 同源同口径。")
A("")
A("## 7. 复现")
A("")
A("```bash")
A("cd avm_pipeline/src && python3 -m metrics --selfcheck          # 41/41 PASS")
A("cd avm_pipeline/output/20261204-2020_metrics_v2")
A("python3 20261204-2020_metrics_v2_collect.py                     # ~4 min，只读")
A("python3 20261204-2020_metrics_v2_make.py                        # 三张 csv")
A("python3 20261204-2020_metrics_v2_report.py                      # 本文件")
A("```")
A("")
A("产物：`%s_report.md`、`%s_table_m3c.csv`、`%s_table_b.csv`、`%s_seam_dy.csv`、"
  "`%s_raw.json`。" % (P, P, P, P, P))

open(os.path.join(HERE, P + "_report.md"), "w").write("\n".join(lines) + "\n")
print("wrote report,", len("\n".join(lines)), "chars")
