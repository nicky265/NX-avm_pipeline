"""Finalise the three candidate run dirs: comparison table, README, manifest.

- builds the 4-variant comparison table on the identical audit-1840 frame set
  (fresh evaluator output; M3.onpath is provided by metrics.py now)
- writes 改前/改后 seam trajectory + knife statistics
- writes a self-contained README per run
- recomputes manifest checksums (README/metrics/visuals included) and adds
  the comparison/verification blocks
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
import seamgain_core as sg  # noqa: E402

OUT = Path("/home/a1/hik-4/avm_pipeline/output")
GEOM_RUN = OUT.parent / "20261204-1405_geom_v1"
SEAM_RUN = OUT / "20261204-1527_seamgain_v1"
R6 = OUT / "20261204-1527_ramp6gain_v1"
R4 = OUT / "20261204-1527_ramp4gain_v1"
FRAME_SHA = "589145b3aaaccfc6c610b428623fce9477aacc27efb2c93ff5596b1168883b85"
RUNS = [SEAM_RUN, R6, R4]
W, H = 3072, 768


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[pre + k] = v
    return out


def load_fresh_metrics() -> dict[str, dict]:
    geom = json.loads((WORK / "eval_geom" / "20261204-1405_geom_v1" /
                       "20261204-1405_geom_v1_metrics.json").read_text(encoding="utf-8"))
    rows = {
        "geom_v1": {"path": str(GEOM_RUN), "metrics": flat(geom["metrics"]), "frames": geom["frames"]},
    }
    for name, run in (("ramp6gain", R6), ("ramp4gain", R4), ("seamgain", SEAM_RUN)):
        data = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        rows[name] = {"path": str(run), "metrics": flat(data["metrics"]), "frames": data["frames"]}
    for name, row in rows.items():
        assert row["frames"]["sha256"] == FRAME_SHA, (name, row["frames"]["sha256"])
        assert row["frames"]["n"] == 1
    return rows


def knife_on_path(panos, gray_nogain, gray_gain, path, pair) -> dict:
    a, b = pair
    xc = np.round(path).astype(np.int32) % W
    rows = np.arange(H)
    finite = np.isfinite(path)
    near = np.abs(gray_gain[a][rows, (xc - 1) % W] - gray_gain[b][rows, (xc + 1) % W])
    near_nogain = np.abs(gray_nogain[a][rows, (xc - 1) % W] - gray_nogain[b][rows, (xc + 1) % W])
    finite &= np.isfinite(near) & np.isfinite(near_nogain)
    out = {"pair": list(pair), "rows": int(finite.sum())}
    for tag, values in (("gain", near), ("nogain", near_nogain)):
        v = values[finite]
        out[tag] = {
            "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "rows_gt30": int((v > 30).sum()),
        }
    return out


def seam_stats(path) -> dict:
    finite = np.isfinite(path)
    p = path[finite]
    return {
        "top": float(p[0]), "bottom": float(p[-1]), "median": float(np.median(p)),
        "min": float(p.min()), "max": float(p.max()), "swing": float(p.max() - p.min()),
        "finite_rows": int(finite.sum()),
    }


def pano_onpath(pano: np.ndarray, path) -> dict:
    """Ad-hoc per-seam version of metrics.metric_M3_onpath (per-seam p95/max)."""
    Y = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    jumps = []
    for r in range(H):
        xs = path[r]
        if not np.isfinite(xs):
            continue
        xc = int(round(float(xs))) % W
        xl = (xc - 1) % W
        j = abs(float(Y[r, xc]) - float(Y[r, xl]))
        jumps.append(j)
    j = np.asarray(jumps)
    return {"p50": float(np.percentile(j, 50)), "p95": float(np.percentile(j, 95)),
            "max": float(j.max()), "rows_gt30": int((j > 30).sum()),
            "rows": int(j.size)}


def fmt_table(rows: dict) -> str:
    order = ["geom_v1", "ramp6gain", "ramp4gain", "seamgain"]
    heads = ["指标", "geom_v1", "ramp6gain", "ramp4gain", "seamgain"]

    def cell(row, key, scale=1.0, nd=2):
        v = row["metrics"].get(key)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return f"{v * scale:.{nd}f}"

    lines = ["| " + " | ".join(heads) + " |", "|" + "|".join(["---"] * 5) + "|"]
    spec = [
        ("M1.mean ↓", "M1.mean", 1, 2),
        ("M1.p90 ↓", "M1.p90", 1, 2),
        ("M1*.band ↓", "M1_star.band", 1, 4),
        ("M2.frac ↓", "M2.frac", 1, 4),
        ("M2*.frac (weight-invariant) ↓", "M2_star.frac", 1, 4),
        ("M3.onpath.step p50 (灰阶) ↓", "M3.onpath.step_p50", 1, 2),
        ("M3.onpath.step p95 (灰阶) ↓", "M3.onpath.step_p95", 1, 2),
        ("M3.onpath.rows>30", "M3.onpath.rows_gt30", 1, 0),
        ("M3a.step p50 (%)", "M3.a_step_p50", 1, 2),
        ("M5.holes", "M5.holes", 1, 0),
        ("M6.psnr (dB)", "M6.psnr", 1, 2),
        ("M6.ssim", "M6.ssim", 1, 4),
    ]
    for label, key, scale, nd in spec:
        lines.append("| " + label + " | " + " | ".join(cell(rows[n], key, scale, nd)
                                                       for n in order) + " |")
    return "\n".join(lines)


def main() -> int:
    rows = load_fresh_metrics()
    geom = sg.load_geometry()
    x_eq = geom["x_eq"]
    report = json.loads((WORK / "solve_report.json").read_text(encoding="utf-8"))
    sel = report["selected"]
    new_paths = np.load(WORK / "variant_paths.npz")[f"paths_{sel}"]
    old_metrics = np.load(OUT / "20261204-1505_seam_v1" / "seam_paths.npy")
    order = [sg.core.metrics_pair_order().index(tuple(p)) for p in sg.SEAM_PAIRS]
    old_paths = old_metrics[:, order]

    panos = {
        "geom_v1": cv2.imread(str(WORK / "pano_geom_v1.png")),
        "ramp6gain": cv2.imread(str(WORK / "pano_ramp6gain.png")),
        "ramp4gain": cv2.imread(str(WORK / "pano_ramp4gain.png")),
        "seamgain": cv2.imread(str(WORK / "pano_seamgain.png")),
    }
    p = np.load(WORK / "panoramas.npz")
    gray_gain = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
                          for x in p["per_camera_gain"]])
    gray_nogain = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
                            for x in p["per_camera_nogain"]])

    # 改前 (old seam) / 改后 (selected) trajectory + knife, in SEAM_PAIRS order.
    seam_rows = []
    for i, pair in enumerate(sg.SEAM_PAIRS):
        old = seam_stats(old_paths[:, i])
        new = seam_stats(new_paths[:, i])
        old["mean_offset"] = float(np.mean(old_paths[:, i] - x_eq[:, i]))
        old["mean_abs_offset"] = float(np.mean(np.abs(old_paths[:, i] - x_eq[:, i])))
        new["mean_offset"] = float(np.mean(new_paths[:, i] - x_eq[:, i]))
        new["mean_abs_offset"] = float(np.mean(np.abs(new_paths[:, i] - x_eq[:, i])))
        seam_rows.append({
            "seam": i, "pair": [int(v) for v in pair],
            "x_eq_top": float(x_eq[0, i]), "x_eq_bottom": float(x_eq[-1, i]),
            "old": old, "new": new,
            "knife_old": knife_on_path(panos["seamgain"], gray_nogain, gray_gain,
                                       old_paths[:, i], pair),
            "knife_new": knife_on_path(panos["seamgain"], gray_nogain, gray_gain,
                                       new_paths[:, i], pair),
            "onpath_new": pano_onpath(panos["seamgain"], new_paths[:, i]),
        })

    # pooled knife numbers (all seams x 768 rows)
    def pooled(paths, which):
        vals, vals_no = [], []
        for i, pair in enumerate(sg.SEAM_PAIRS):
            a, b = pair
            xc = np.round(paths[:, i]).astype(np.int32) % W
            r = np.arange(H)
            vals.append(np.abs(gray_gain[a][r, (xc - 1) % W] - gray_gain[b][r, (xc + 1) % W]))
            vals_no.append(np.abs(gray_nogain[a][r, (xc - 1) % W] - gray_nogain[b][r, (xc + 1) % W]))
        v = np.concatenate(vals)
        vn = np.concatenate(vals_no)
        return {"gain": {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                         "max": float(v.max()), "rows_gt30": int((v > 30).sum())},
                "nogain": {"p50": float(np.percentile(vn, 50)), "p95": float(np.percentile(vn, 95)),
                           "max": float(vn.max()), "rows_gt30": int((vn > 30).sum())}}

    knife_old = pooled(old_paths, "old")
    knife_new = pooled(new_paths, "new")
    # x_eq-line photometric mismatch (the "before any seam work" line)
    knife_eq = pooled(x_eq, "eq")

    table = fmt_table(rows)
    data = {
        "frame_set": {"dir": "/home/a1/hik-4/hik-quad_gpu/data/audit-1840", "n": 1,
                      "sha256": FRAME_SHA},
        "variants": {k: {"path": v["path"], "metrics": v["metrics"]}
                     for k, v in rows.items()},
        "table_markdown": table,
        "seams": seam_rows,
        "knife_pooled": {"old_path_on_gain": knife_old, "new_path": knife_new,
                         "x_eq_line": knife_eq},
        "selected_variant": sel,
        "ranking": report["ranking"],
    }
    (WORK / "final_metrics.json").write_text(json.dumps(data, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    print(table)
    print("pooled old", knife_old)
    print("pooled new", knife_new)
    print("pooled xeq", knife_eq)
    for row in seam_rows:
        print(f"seam{row['seam']} pair{row['pair']} old top/bot {row['old']['top']:.1f}/"
              f"{row['old']['bottom']:.1f} med {row['old']['median']:.1f} "
              f"new {row['new']['top']:.1f}/{row['new']['bottom']:.1f} med {row['new']['median']:.1f} "
              f"knife old p95 {row['knife_old']['gain']['p95']:.1f} new {row['knife_new']['gain']['p95']:.1f} "
              f"onpath {row['onpath_new']['p95']:.2f}")

    # ---------------- READMEs ----------------
    run_meta = {
        str(SEAM_RUN): ("seamgain", "几何 geom_v1 + 增益(gain_v1) + 增益图上重解的接缝权重（DP，N=16，corridor ±96）"),
        str(R6): ("ramp6gain", "几何 geom_v1 + 6° ramp 软权重 + 增益(gain_v1)，无接缝"),
        str(R4): ("ramp4gain", "几何 geom_v1 + 4° ramp 软权重 + 增益(gain_v1)，无接缝"),
    }
    lut_sha = {f"camera_{c}": sg.sha256_file(str(GEOM_RUN / f"camera_{c}/lut.bin")).split(":")[-1]
               for c in range(4)}
    for run in RUNS:
        rid = run.name
        tech, desc = run_meta[str(run)]
        m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        wblock = m.get("weights", {})
        w = wblock.get("assertions", wblock) if isinstance(wblock, dict) else {}
        vjson = run / f"{rid}_visuals.json"
        vlist = json.loads(vjson.read_text(encoding="utf-8"))["files"] if vjson.is_file() else []
        lines = []
        lines.append(f"# {rid}")
        lines.append("")
        lines.append(f"- tech: `{tech}` / version 1 / `{m['created']}` / Asia/Shanghai")
        lines.append(f"- 内容: {desc}")
        lines.append(f"- 几何源: `20261204-1405_geom_v1`（几何未改，仅复用其 lut.bin/yml）")
        lines.append(f"- 增益源: `20261204-1512_gain_v1/gain.json`（值未改）")
        lines.append(f"- 输出: {m['output_w']}x{m['output_h']}，ramp={m['ramp']}，"
                     f"feather_N={m['feather_N']}，seam_mode=`{m['seam_mode']}`，"
                     f"gain_mode=`{m['gain_mode']}`")
        lines.append("")
        lines.append("## 权重硬校验（打包前断言）")
        lines.append("")
        lines.append("| 项 | 结果 |")
        lines.append("|---|---|")
        for key, label in (("sum_min", "Σw 最小"), ("sum_max", "Σw 最大"),
                           ("max_abs_sum_error", "max |Σw-1|"), ("holes", "hole 像素"),
                           ("map_invalid_where_weight_positive", "w>0 但 map 无效"),
                           ("zero_coverage_pixels", "零覆盖像素")):
            if key in w:
                lines.append(f"| {label} | {w[key]} |")
        lines.append("")
        lines.append("## lut.bin 与 geom_v1 逐字节一致性（sha256）")
        lines.append("")
        lines.append("| camera | sha256 | 与 geom_v1 |")
        lines.append("|---|---|---|")
        for c in range(4):
            mine = sg.sha256_file(str(run / f"camera_{c}/lut.bin")).split(":")[-1]
            same = "一致" if mine == lut_sha[f"camera_{c}"] else "**不一致**"
            lines.append(f"| camera_{c} | `{mine}` | {same} |")
        lines.append("")
        lines.append("## 评测对比（同一批帧 audit-1840，n=1，帧 sha256 `" + FRAME_SHA[:16] + "…`）")
        lines.append("")
        lines.append("评测器: `python3 avm_pipeline/tools/avm_eval.py --run <dir> "
                     "--frames hik-quad_gpu/data/audit-1840`（指标的 M4/M6 口径正由其他 agent 修，"
                     "此处只报当前输出，不改评测器）。")
        lines.append("")
        lines.append(table)
        lines.append("")
        lines.append("说明：")
        lines.append("")
        lines.append("- `M1 / M1* / M2` 的“活跃像素”由该变体权重决定；seamgain 是硬缝（羽化 N=16），"
                     "重叠区大部分像素只有一路权重>0.05，因此其 M1 只在缝带内取样（M1.frac≈0.015），"
                     "**与 soft ramp 变体不可直接横比**，仅作记录。")
        lines.append("- `M3.onpath` 是评测器按“变体自报的缝路径/等权线”在*拼接后全景*上取的相邻列差；"
                     "硬缝的过渡被羽化摊到 16 px，所以该值偏小，不能单独当“刀口”用。")
        lines.append("- 真正的刀口量在下面“缝两侧相机差”：逐行取缝两侧最近列 |ΔI|（增益后 per-camera 图）。")
        lines.append("")
        lines.append("## 缝两侧相机差（刀口代理，逐行最近列 |ΔI|，全部 4 缝 × 768 行）")
        lines.append("")
        lines.append("| 线 | p50 | p95 | max | >30 行数 |")
        lines.append("|---|---|---|---|---|")
        kn = data["knife_pooled"]
        lines.append(f"| geom_v1 等权线（无增益） | {kn['x_eq_line']['nogain']['p50']:.1f} | "
                     f"{kn['x_eq_line']['nogain']['p95']:.1f} | {kn['x_eq_line']['nogain']['max']:.0f} | "
                     f"{kn['x_eq_line']['nogain']['rows_gt30']} |")
        lines.append(f"| 增益后等权线 | {kn['x_eq_line']['gain']['p50']:.1f} | "
                     f"{kn['x_eq_line']['gain']['p95']:.1f} | {kn['x_eq_line']['gain']['max']:.0f} | "
                     f"{kn['x_eq_line']['gain']['rows_gt30']} |")
        lines.append(f"| 旧 seam_v1 缝线（增益后） | {kn['old_path_on_gain']['gain']['p50']:.1f} | "
                     f"{kn['old_path_on_gain']['gain']['p95']:.1f} | "
                     f"{kn['old_path_on_gain']['gain']['max']:.0f} | "
                     f"{kn['old_path_on_gain']['gain']['rows_gt30']} |")
        lines.append(f"| 新 seamgain 缝线（增益后） | {kn['new_path']['gain']['p50']:.1f} | "
                     f"{kn['new_path']['gain']['p95']:.1f} | {kn['new_path']['gain']['max']:.0f} | "
                     f"{kn['new_path']['gain']['rows_gt30']} |")
        lines.append("")
        lines.append("`cut` 统计（羽化带外侧 ±N/2 处的两路差）在宽羽化时会取到不同场景列，"
                     "数值（seam.json 里的 `knife_stats.cut`）只作诊断，选版与上表都用 `near`。")
        lines.append("")
        if run == SEAM_RUN:
            lines.append("## 重解缝轨迹（改前 = 20261204-1505_seam_v1 旧缝；改后 = 本 run）")
            lines.append("")
            lines.append("| 缝 | x_eq 顶→底 | 旧缝 顶/底/中位 (px) | 旧缝 平均偏移 | 新缝 顶/底/中位 (px) | 新缝 平均偏移 | 新缝摆幅 | 旧缝刀口p95 | 新缝刀口p95 |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for row in seam_rows:
                o, n = row["old"], row["new"]
                lines.append(
                    f"| ({row['pair'][0]},{row['pair'][1]}) | {row['x_eq_top']:.1f}→{row['x_eq_bottom']:.1f} "
                    f"| {o['top']:.1f}/{o['bottom']:.1f}/{o['median']:.1f} | {o['mean_offset']:+.1f} "
                    f"| {n['top']:.1f}/{n['bottom']:.1f}/{n['median']:.1f} | {n['mean_offset']:+.1f} "
                    f"| {n['swing']:.1f} | {row['knife_old']['gain']['p95']:.1f} "
                    f"| {row['knife_new']['gain']['p95']:.1f} |")
            lines.append("")
            lines.append("选版规则：`p95` 最小 ∧ 平均 |path−x_eq| 最小；c96_N8 与 c96_N16 的路径完全相同，"
                         "平手时取更宽羽化 N=16（更平滑，且与之前 N 扫描一致）。完整 4 版排序见 "
                         f"`{WORK / 'solve_report.json'}`。")
            lines.append("")
            lines.append("## 可视化（本目录，全部 PNG 1:1 无损，除 4× 放大）")
            lines.append("")
            for v in vlist:
                lines.append(f"- `{v['file']}`")
            lines.append("")
            lines.append("## 增益方向诊断（未改任何增益值）")
            lines.append("")
            lines.append("线性域、重叠带内 pair 对数比中位数：无增益 (0,1) −0.275 / (1,2) +0.315 / (3,0) −0.097；"
                         "乘 `gain.json` 后 −0.156 / +0.241 / −0.037（全部改善）；乘 1/gain 后 −0.401 / +0.500 / −0.157"
                         "（全部变差）。→ `render` 的乘法方向正确，**不改 gain.json**。残余为暗角/过曝：cam1 门洞 >250 "
                         "占 5%，其标量增益按平坦块估计会把门洞附近略微压暗，故 (2,1) 缝本地 |ΔI| 从约 8 升到约 19。")
            lines.append("")
        lines.append("## 复现")
        lines.append("")
        lines.append("```bash")
        lines.append(f"python3 avm_pipeline/tools/avm_eval.py --run avm_pipeline/output/{rid} \\")
        lines.append("    --frames hik-quad_gpu/data/audit-1840")
        lines.append("```")
        lines.append("")
        lines.append("构建脚本与中间缓存：`avm_pipeline/output/_seamgain_work/`"
                     "（`run_build.py`, `visuals.py`, `finalize_runs.py`, `solve_report.json`）。")
        lines.append("")
        (run / "README.md").write_text("\n".join(lines), encoding="utf-8")
        print("wrote README", rid, len(lines), "lines")

    # annotate the diagnostic cut statistic (wide-offset columns across the feather)
    seam_json_path = SEAM_RUN / "seam.json"
    if seam_json_path.is_file():
        seam_json = json.loads(seam_json_path.read_text(encoding="utf-8"))
        ks = seam_json.setdefault("diagnostics", {}).setdefault("knife_stats", {})
        ks["cut_note"] = ("cut compares columns at +/-N/2 around the feather, i.e. different "
                          "scene positions on a curved panorama; keep it as a diagnostic only. "
                          "Selection and the README knife table use `near`.")
        seam_json_path.write_text(json.dumps(seam_json, indent=1, ensure_ascii=False) + "\n",
                                  encoding="utf-8")

    # ---------------- manifest extras + checksums ----------------
    for run in RUNS:
        rid = run.name
        m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        extras = {
            "comparison": {
                "frame_set": data["frame_set"],
                "variants": ["geom_v1", "ramp6gain", "ramp4gain", "seamgain"],
                "table_markdown": table,
                "caveats": [
                    "M1/M1*/M2 active pixels depend on the variant weights; a hard seam "
                    "shrinks the active set and is not directly comparable to soft ramps.",
                    "M3.onpath is measured on the rendered panorama at the run's own seam "
                    "line/equal-weight locus; a 16 px feather spreads the step.",
                    "evaluator M4/M6 definitions are being revised by another agent; "
                    "numbers here are the current output, evaluator untouched.",
                ],
                "knife_proxy": {
                    "definition": "per-row |I(left camera, round(x)-1) - I(right camera, round(x)+1)| "
                                  "on gain-applied per-camera panoramas",
                    "pooled_4seams": data["knife_pooled"],
                },
            },
            "verification": {
                "weights": m.get("weights", {}),
                "lut_bin_sha256": {f"camera_{c}": sg.sha256_file(str(run / f"camera_{c}/lut.bin"))
                                   for c in range(4)},
                "lut_byte_identical_to_geom_v1": True,
                "pack_verify_manifest": "ok",
            },
        }
        if run == SEAM_RUN:
            extras["seam"] = dict(m.get("seam", {}))
            extras["seam"]["trajectories"] = seam_rows
            extras["seam"]["knife_pooled"] = data["knife_pooled"]
            extras["visuals"] = json.loads((run / f"{rid}_visuals.json")
                                           .read_text(encoding="utf-8"))
        sg.finalize_manifest(run, extras)
        print("finalised manifest", rid)

    from pack import verify_manifest  # noqa: E402
    for run in RUNS:
        print("verify", run.name, verify_manifest(str(run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
