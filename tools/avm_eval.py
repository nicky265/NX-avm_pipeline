#!/usr/bin/env python3
"""avm_eval.py - offline evaluator CLI for the 4-camera surround-view stitcher.

Usage:
  python3 avm_pipeline/tools/avm_eval.py --run <run_dir> \
      [--baseline <run_dir>] [--frames <dir>] [--out <output base dir>]

Products (naming rule of avm_pipeline/README.md):
  <out>/<run_id>/<run_id>_metrics.json
  <out>/<run_id>/<run_id>_README.md
and, because metrics.evaluate() is specified to do so, <run_dir>/metrics.json.

Pure numpy/cv2; no torch.  The heavy lifting lives in ../src/metrics.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import metrics  # noqa: E402


# ---------------------------------------------------------------------------
def _fmt(v, nd=4):
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if abs(f) >= 1000:
        return f"{f:.1f}"
    return f"{f:.{nd}f}"


def _get(d, path, default=None):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _default_frames(run_dir: str) -> Optional[str]:
    candidates = [
        os.path.join(run_dir, "frames"),
        os.path.join(os.path.dirname(os.path.abspath(run_dir)), "frames"),
        "/home/a1/hik-4/hik-quad_gpu/data/replay/fullres_frames",
        "/home/a1/hik-4/hik-quad_gpu/data/replay/fullres",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def _rows(result: dict, base: Optional[dict]):
    specs = [
        ("M1.mean  (gray, lower=better)", "M1.mean"),
        ("M1.p90", "M1.p90"),
        ("M1*.pano", "M1_star.pano"),
        ("M1*.band (fixed ref band)", "M1_star.band"),
        ("M2.frac  (frac of panorama)", "M2.frac"),
        ("M2*.frac (weight-invariant)", "M2_star.frac"),
        ("M3a.step p50 (%)", "M3.a_step_p50"),
        ("M3a.dE2000 p50", "M3.a_dE_p50"),
        ("M3b.step p50 (%) [gate REMOVED]", "M3.b_step_p50"),
        ("M3b.dE2000 p50 [gate REMOVED]", "M3.b_dE_p50"),
        ("M3c.shift p50 (px, geom)", "M3c.shift_p50"),
        ("M3c.shift p90 (px)", "M3c.shift_p90"),
        ("M3c.dx p50 (px, signed)", "M3c.dx_p50"),
        ("M3c.dy p50 (px, signed)", "M3c.dy_p50"),
        ("M3c.resid zero p50 (gray)", "M3c.resid_zero_p50"),
        ("M3c.resid best p50 (gray)", "M3c.resid_best_p50"),
        ("M3c.explained frac (geom share)", "M3c.explained_frac"),
        ("M3c.near shift p50", "M3c.near_shift_p50"),
        ("M3c.near dy p50", "M3c.near_dy_p50"),
        ("M3c.near explained frac", "M3c.near_explained_frac"),
        ("M3c.far shift p50", "M3c.far_shift_p50"),
        ("M3c.far dy p50", "M3c.far_dy_p50"),
        ("M3c.far explained frac", "M3c.far_explained_frac"),
        ("M3c.low_resp / flat rows", "M3c.low_resp_rows"),
        ("B.gap_frac (missing, lower=best)", "B.gap_frac"),
        ("B.inband_M1 (ghost, lower=best)", "B.inband_M1"),
        ("B.split_px (geometry, lower=best)", "B.split_px"),
        ("M3.onpath.step p50", "M3.onpath.step_p50"),
        ("M3.onpath.step p95", "M3.onpath.step_p95"),
        ("M3.onpath.frac>30", "M3.onpath.frac_rows_gt30"),
        ("M3.onpath.grad_ratio p95", "M3.onpath.grad_ratio_p95"),
        ("M3.onpath.abrupt frac", "M3.onpath.abrupt_frac"),
        ("M4.med (px)", "M4.med"),
        ("M4.med_far (px)", "M4.med_far"),
        ("M4.p90_far (px)", "M4.p90_far"),
        ("M4.n_blocks", "M4.n_blocks"),
        ("M5.holes", "M5.holes"),
        ("M5.band25", "M5.band25"),
        ("M5.band05", "M5.band05"),
        ("M5.support (overlap)", "M5.support"),
        ("M6.psnr (dB, higher=better)", "M6.psnr"),
        ("M6.ssim", "M6.ssim"),
        ("M6.psnr_far (dB)", "M6.psnr_far"),
        ("M7.residual p95", "M7.residual_p95"),
        ("M7.residual mean", "M7.residual_mean"),
        ("M7.ghost ratio (x)", "M7.ghost_ratio"),
    ]
    rows = []
    for label, path in specs:
        nv = _get(result.get("metrics", {}), path)
        bv = _get(base.get("metrics", {}), path) if base else None
        delta = None
        if isinstance(nv, (int, float)) and isinstance(bv, (int, float)):
            if math.isfinite(float(nv)) and math.isfinite(float(bv)):
                delta = float(nv) - float(bv)
        rows.append((label, nv, bv, delta))
    return rows


def _print_table(result, base):
    print("\n=== AVM evaluation: %s ===" % result.get("run_id"))
    print("frames: %s  (n=%s, mode=%s)" % (
        _get(result, "frames.dir"), _get(result, "frames.n"), _get(result, "frames.mode")))
    print("out: %sx%s  focal=%s px | band %.2f%% (%d px)" % (
        _get(result, "out.w"), _get(result, "out.h"), _get(result, "out.focal"),
        100.0 * float(_get(result, "band.frac", 0.0)), int(_get(result, "band.px", 0))))
    print("M6 truth: %s   (fixed=%s)" % (
        _get(result, "truth.basis", "current_weights"), _get(result, "truth.fixed")))
    head = "%-32s %14s %14s %14s" % ("metric", "run", "baseline", "delta")
    print(head)
    print("-" * len(head))
    for label, nv, bv, delta in _rows(result, base):
        print("%-32s %14s %14s %14s" % (label, _fmt(nv), _fmt(bv), _fmt(delta)))
    if result.get("flags"):
        print("flags:", ", ".join(result["flags"]))
    verdicts = result.get("verdicts")
    if verdicts:
        print("\n--- acceptance (§4, %s) ---" % verdicts.get("level"))
        print("L1 pass:", verdicts["L1"]["pass"], " L2 pass:", verdicts["L2"]["pass"],
              " overall:", verdicts.get("pass"))
        for kind in ("must_improve", "must_not_regress"):
            for e in verdicts["L1"][kind]:
                if not e["pass"]:
                    print("  FAIL %-16s %-20s value=%s base=%s  (%s)" % (
                        kind, e["metric"], _fmt(e.get("value")), _fmt(e.get("baseline")),
                        e.get("reason")))
        for e in verdicts.get("diagnostics", []):
            print("  DIAG %-16s %-20s value=%s base=%s" % (
                "diagnostic", e["metric"], _fmt(e.get("value")), _fmt(e.get("baseline"))))
        if verdicts.get("deprecated_as_gates"):
            print("  deprecated as gate: " + ", ".join(verdicts["deprecated_as_gates"]))
        bp = verdicts.get("B_pair")
        if bp:
            print("  B pair: %s (gap_frac %s, inband_M1 %s, split_px %s)" % (
                bp.get("joint"), bp.get("gap_frac"), bp.get("inband_M1"),
                bp.get("split_px")))
    else:
        v = result.get("verdict", {})
        print("\nstructural verdict: pass=%s failed=%s" % (v.get("pass"), v.get("failed")))


def _write_readme(path, result, base, metrics_path):
    rid = result.get("run_id")
    lines = []
    lines.append("# %s — 四路环视离线评测报告\n" % rid)
    lines.append("## 1. 配置\n")
    lines.append("| 项 | 值 |\n|---|---|\n")
    lines.append("| run_id | `%s` |\n" % rid)
    if result.get("baseline_run_id"):
        lines.append("| baseline | `%s` |\n" % result["baseline_run_id"])
    lines.append("| 帧目录 | `%s` |\n" % _get(result, "frames.dir"))
    lines.append("| 帧数 / 模式 | %s / %s |\n" % (_get(result, "frames.n"), _get(result, "frames.mode")))
    lines.append("| 输出尺寸 | %s × %s，focal=%s px |\n" % (
        _get(result, "out.w"), _get(result, "out.h"), _get(result, "out.focal")))
    lines.append("| ROI 来源 | %s |\n" % _get(result, "checks.roi_source"))
    lines.append("| M6 真值基准 | `%s` (fixed=%s) |\n" % (
        _get(result, "truth.basis", "current_weights"), _get(result, "truth.fixed")))
    lines.append("| 参考带 | %.2f%% (%d px), ramp=%s°, w_min=%s |\n" % (
        100.0 * float(_get(result, "band.frac", 0.0)), int(_get(result, "band.px", 0)),
        _get(result, "band.ramp_ref_deg"), _get(result, "band.w_min")))
    lines.append("\n## 2. 指标\n\n")
    lines.append("| 指标 | run | baseline | delta |\n|---|---|---|---|\n")
    for label, nv, bv, delta in _rows(result, base):
        lines.append("| %s | %s | %s | %s |\n" % (label, _fmt(nv), _fmt(bv), _fmt(delta)))
    if result.get("flags"):
        lines.append("\nflags: `%s`\n" % "`, `".join(result["flags"]))
    lines.append("\n## 3. 结论 / 验收\n\n")
    verdicts = result.get("verdicts")
    if verdicts:
        lines.append("验收级别：**%s**；L1 pass=**%s**，L2 pass=**%s**，overall=**%s**。\n\n" % (
            verdicts.get("level"), verdicts["L1"]["pass"], verdicts["L2"]["pass"],
            verdicts.get("pass")))
        for kind, title in (("must_improve", "必须改善"), ("must_not_regress", "不得回退")):
            lines.append("### %s\n\n| 指标 | 值 | 基线 | 阈值 | 判定 | 理由 |\n|---|---|---|---|---|---|\n" % title)
            for e in verdicts["L1"][kind]:
                lines.append("| `%s` | %s | %s | %s | %s | %s |\n" % (
                    e["metric"], _fmt(e.get("value")), _fmt(e.get("baseline")),
                    e.get("threshold"), "PASS" if e["pass"] else "FAIL", e.get("reason")))
            lines.append("\n")
        if verdicts.get("deprecated_as_gates"):
            lines.append("\n### 已弃用为门槛的诊断项\n\n%s 仍会输出数值，但**不再参与验收**："
                         "±16 px 窗口在两台相机上对应不同的物理点，量的是视差+光度混合，"
                         "无法区分“缝做坏了”与“两台相机本来就看不同位置”。\n" %
                         "、".join("`%s`" % m for m in verdicts["deprecated_as_gates"]))
        if verdicts.get("diagnostics"):
            lines.append("\n| 诊断项 | 值 | 基线 |\n|---|---|---|\n")
            for e in verdicts["diagnostics"]:
                lines.append("| `%s` | %s | %s |\n" % (
                    e["metric"], _fmt(e.get("value")), _fmt(e.get("baseline"))))
        bp = verdicts.get("B_pair")
        if bp:
            lines.append("\n### B 类（动目标穿缝）成对判定\n\n"
                         "`joint=%s`；`gap_frac` %s，`inband_M1` %s，`split_px` %s。"
                         "任一单项变好不算改善。\n" % (
                             bp.get("joint"), bp.get("gap_frac"),
                             bp.get("inband_M1"), bp.get("split_px")))
        failed = [e for e in verdicts["L1"]["must_improve"] + verdicts["L1"]["must_not_regress"]
                  if not e["pass"]]
        if failed:
            lines.append("**失败项（L1）**：%s\n" % "；".join(
                "`%s`=%s（基线 %s，要求 %s）" % (e["metric"], _fmt(e.get("value")),
                                                _fmt(e.get("baseline")), e.get("threshold"))
                for e in failed))
        else:
            lines.append("L1 全部门槛通过。\n")
    else:
        v = result.get("verdict", {})
        lines.append("未提供 baseline，仅做结构性自检：pass=**%s**，failed=%s。\n" % (
            v.get("pass"), v.get("failed")))
    lines.append("\n## 4. 口径说明 / 已知歧义\n\n")
    lines.append("- **M3 的 P**：真实 run 使用融合图 P=ΣwR；M0 用例 #2 为复现文档 22.2 采用硬接缝 composite（详见 metrics.py 自检）。\n")
    lines.append("- **参考带**：用标定解析几何 θ 场 + 8° softmax 得到 31.15%（3072×768）；文档 29.9% 来自旧畸变 LUT 反解，见 `band.note`。\n")
    lines.append("- **M6 真值**：固定为参考权重（`--ref-weights`，缺省 baseline/geom_v1）选出的 max-weight 相机全景；候选与基线共用，硬缝版不再“自己等于真值”。\n")
    lines.append("- **M4 / M2* / M6.psnr_far 支撑**：用两相机严格 map valid 判定（拒绝 fold-back），不要求第二权重 >0；硬缝下仍有效。\n")
    lines.append("- **M3.onpath / M7**：沿 `seam_paths.npy`（缺省闭式 x_eq）量刀口台阶与局部梯度对比；M7 在 w_min=0.02 参考带内做启发式双影残留，非精确鬼影检测。\n")
    lines.append("- **M3c（缝上几何对应点残差）**：沿每条缝逐行取 ±24 px 核心窗，用 SSD 搜索（±96 px）找到使 a/b 两层**同一物理面片**最相似的位移 s*，再报零位移残差与 s* 残差。`explained_frac=1-resid_best/resid_zero` 高=主因是几何错位，低=主因是光度。**M3a/M3b 的 ±16 px 同 x 窗口看的是两个不同物理点（本场景门/墙处两路相距 ~70 px），故 M3b 已退出验收门槛，只作诊断。**\n")
    lines.append("- **B 类**：`B.gap_frac` 是名义足迹的**缺失率**（=1-覆盖率，越低越好，与历史 `object_crossing.csv` 的 `gap_frac_at_nominal` 同义），`B.inband_M1` 是缝带内双影能量；两者必须同向变好才算改善，`B.split_px` 由 3 m 视差模型给出、与融合策略无关。\n")
    lines.append("- **M4**：med 为全块中位，med_far 为 |d|≤1 px 的远场块中位；本场景近距物体视差大，med 会显著大于 report 的远场数值。\n")
    lines.append("- **M5.support**：采用“第二权重 >1e-3”的重叠支撑率（ramp8 期望 71.9%），而非“任一权重”恒为 100% 的平凡口径。\n")
    lines.append("\n指标 JSON：`%s`\n" % metrics_path)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline evaluator for the 4-camera AVM stitcher")
    ap.add_argument("--run", required=True, help="run directory (camera_k/lut.bin, weight.bin, yml...)")
    ap.add_argument("--baseline", default=None, help="baseline run directory")
    ap.add_argument("--ref-weights", default=None,
                    help="run whose weights define the fixed M6 truth "
                         "(default: baseline if same LUT geometry, else geom_v1, else run)")
    ap.add_argument("--frames", default=None, help="frame directory / mp4; default: auto-search")
    ap.add_argument("--out", default=os.path.abspath(os.path.join(_HERE, "..", "output")),
                    help="output base directory (default: avm_pipeline/output)")
    ap.add_argument("--dynamic-frames", default=None, help="optional dynamic clip for D1/D2")
    ap.add_argument("--no-run-json", action="store_true",
                    help="do not write <run_dir>/metrics.json")
    args = ap.parse_args(argv)

    frames = args.frames or _default_frames(args.run)
    if not frames:
        print("error: no --frames given and no default frame dir found", file=sys.stderr)
        return 2
    if not os.path.isdir(frames):
        print("error: frames dir not found: %s" % frames, file=sys.stderr)
        return 2

    print("run      :", args.run)
    print("frames   :", frames)
    if args.baseline:
        print("baseline :", args.baseline)
    result = metrics.evaluate(frames, args.run, baseline_dir=args.baseline,
                              dynamic_frames_dir=args.dynamic_frames,
                              write_json=not args.no_run_json,
                              ref_weights_dir=args.ref_weights)

    rid = str(result.get("run_id") or os.path.basename(os.path.abspath(args.run)))
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in rid)
    outdir = os.path.join(os.path.abspath(args.out), safe)
    os.makedirs(outdir, exist_ok=True)
    jpath = os.path.join(outdir, "%s_metrics.json" % safe)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(metrics._jsanitize(result), f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    base = None
    if args.baseline:
        bm = os.path.join(args.baseline, "metrics.json")
        if os.path.isfile(bm):
            try:
                with open(bm, "r", encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                base = None
    _print_table(result, base)
    rpath = os.path.join(outdir, "%s_README.md" % safe)
    _write_readme(rpath, result, base, os.path.relpath(jpath, os.path.dirname(outdir)))
    print("\nwrote:", jpath)
    print("wrote:", rpath)
    if not args.no_run_json:
        print("wrote:", os.path.join(args.run, "metrics.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
