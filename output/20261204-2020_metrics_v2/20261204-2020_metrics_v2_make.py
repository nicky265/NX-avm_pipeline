#!/usr/bin/env python3
"""Turn the raw JSON into the three deliverable tables and print a digest."""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
raw = json.load(open(os.path.join(HERE, "20261204-2020_metrics_v2_raw.json")))
runs = raw["runs"]
P = "20261204-2020_metrics_v2"

def fnum(v, nd=4):
    if v is None:
        return ""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "nan"
    return ("%." + str(nd) + "f") % x

# ---- table_m3c -----------------------------------------------------------
cols = ["run", "scope", "seam", "pair", "mid_deg", "rows", "shift_p50",
        "shift_p90", "dx_p50", "dy_p50", "dy_p90_abs", "resid_zero_p50",
        "resid_best_p50", "explained_frac",
        "flat_rows", "low_resp_rows", "boundary_rows"]
rows = []
for name, d in runs.items():
    mc = d["metrics"]["M3c"]
    rows.append([name, "full"] + [""] * 0 + [fnum(mc.get(k)) if k in
                ("shift_p50", "shift_p90", "dx_p50", "dy_p50", "dy_p90_abs",
                 "resid_zero_p50", "resid_best_p50", "explained_frac",
                 "explained_frac_p10") else int(mc.get(k, 0))
                for k in ("shift_p50", "shift_p90", "dx_p50", "dy_p50",
                          "dy_p90_abs", "resid_zero_p50", "resid_best_p50",
                          "explained_frac", "explained_frac_p10", "flat_rows",
                          "low_resp_rows", "boundary_rows")])
    for s in mc["per_seam"]:
        rows.append([name, "seam"] + [""] * 0 + [fnum(s.get(k)) if k in
                    ("shift_p50", "shift_p90", "dx_p50", "dy_p50", "dy_p90_abs",
                     "resid_zero_p50", "resid_best_p50", "explained_frac",
                     "explained_frac_p10") else int(s.get(k, 0))
                    for k in ("shift_p50", "shift_p90", "dx_p50", "dy_p50",
                              "dy_p90_abs", "resid_zero_p50", "resid_best_p50",
                              "explained_frac", "explained_frac_p10", "flat_rows",
                              "low_resp_rows", "boundary_rows")])
    for scope in ("near", "far"):
        rows.append([name, scope] + [""] * 0 + [fnum(mc.get(scope + "_" + k)) if k in
                    ("shift_p50", "shift_p90", "dx_p50", "dy_p50", "dy_p90_abs",
                     "resid_zero_p50", "resid_best_p50", "explained_frac")
                    else int(mc.get(scope + "_" + k, 0))
                    for k in ("shift_p50", "shift_p90", "dx_p50", "dy_p50",
                              "dy_p90_abs", "resid_zero_p50", "resid_best_p50",
                              "explained_frac", "flat_rows", "low_resp_rows",
                              "boundary_rows")])
# fix column alignment: insert seam/pair/mid_deg placeholders for seam rows
out = []
for r in rows:
    name, scope = r[0], r[1]
    vals = r[2:]
    out.append([name, scope] + vals[:2] + [""] * 0)
# simpler: rebuild explicitly
rows = []
for name, d in runs.items():
    mc = d["metrics"]["M3c"]
    def line(scope, src, seam="", pair="", mid=""):
        return [name, scope, seam, pair, mid,
                int(src.get("rows", 0)), fnum(src.get("shift_p50")),
                fnum(src.get("shift_p90")), fnum(src.get("dx_p50")),
                fnum(src.get("dy_p50")), fnum(src.get("dy_p90_abs")),
                fnum(src.get("resid_zero_p50")), fnum(src.get("resid_best_p50")),
                fnum(src.get("explained_frac")),
                int(src.get("flat_rows", 0)), int(src.get("low_resp_rows", 0)),
                int(src.get("boundary_rows", 0))]
    rows.append(line("full", mc))
    for s in mc["per_seam"]:
        rows.append(line("seam", s, s.get("seam", ""), "%s-%s" % tuple(s["pair"]),
                         fnum(s.get("mid_deg"), 2)))
    for scope in ("near", "far"):
        sub = {k[len(scope) + 1:]: v for k, v in mc.items()
               if k.startswith(scope + "_") and not k.startswith(scope + "_rows")}
        sub["rows"] = mc.get(scope + "_rows", 0)
        sub["flat_rows"] = mc.get(scope + "_flat_rows", 0)
        sub["low_resp_rows"] = mc.get(scope + "_low_resp_rows", 0)
        sub["boundary_rows"] = mc.get(scope + "_boundary_rows", 0)
        rows.append(line(scope, sub))
with open(os.path.join(HERE, P + "_table_m3c.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(rows)

# ---- table_b -------------------------------------------------------------
bcols = ["run", "seam_pair", "seam_x_p50", "gap_frac", "gap_frac_median",
         "gap_frac_frame_min", "coverage_median", "inband_M1", "inband_M1_median",
         "split_px", "split_px_measured", "cover_frac", "depth_mm", "frames",
         "vs_geom_v1", "gap_verdict", "ghost_verdict", "flag"]
sys.path.insert(0, "/home/a1/hik-4/avm_pipeline/src")
import motion_b as mb
base_b = runs["geom_v1_ramp8"]["metrics"]["B"]
brows = []
for name, d in runs.items():
    b = d["metrics"]["B"]
    pv = mb.paired_verdict(b, base_b) if name != "geom_v1_ramp8" else {}
    brows.append([name, "%s-%s" % tuple(b.get("seam_pair", [])),
                  fnum(b.get("seam_x_p50"), 1), fnum(b.get("gap_frac")),
                  fnum(b.get("gap_frac_median")), fnum(b.get("gap_frac_frame_min")),
                  fnum(b.get("coverage")), fnum(b.get("inband_M1")),
                  fnum(b.get("inband_M1_median")), fnum(b.get("split_px"), 2),
                  fnum(b.get("split_px_measured"), 2), fnum(b.get("cover_frac")),
                  fnum(b.get("depth_mm"), 0), b.get("frames", ""),
                  (pv.get("joint") or ""),
                  (pv.get("gap_frac") or {}).get("verdict", ""),
                  (pv.get("inband_M1") or {}).get("verdict", ""),
                  b.get("flag", "")])
with open(os.path.join(HERE, P + "_table_b.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(bcols); w.writerows(brows)

# ---- seam_dy -------------------------------------------------------------
dcols = ["run", "scope", "seam", "pair", "mid_deg", "dy_p50", "dy_p90_abs",
         "shift_p50", "explained_frac", "rows"]
drows = []
for name, d in runs.items():
    mc = d["metrics"]["M3c"]
    for scope in ("near", "far", "full"):
        pre = "" if scope == "full" else scope + "_"
        drows.append([name, scope, "", "", "", fnum(mc.get(pre + "dy_p50")),
                      fnum(mc.get(pre + "dy_p90_abs")),
                      fnum(mc.get(pre + "shift_p50")),
                      fnum(mc.get(pre + "explained_frac")), mc.get(pre + "rows", "")])
    for s in mc["per_seam"]:
        drows.append([name, "seam", s["seam"], "%s-%s" % tuple(s["pair"]),
                      fnum(s.get("mid_deg"), 2), fnum(s.get("dy_p50")),
                      fnum(s.get("dy_p90_abs")),
                      fnum(s.get("shift_p50")), fnum(s.get("explained_frac")),
                      s.get("rows", "")])
with open(os.path.join(HERE, P + "_seam_dy.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(dcols); w.writerows(drows)

# ---- digest --------------------------------------------------------------
print("== M3a/M3b/M3c same-seam (delivered N=32 seam lines) ==")
ss = raw["same_seam"]
for k, v in ss.items():
    print(k, "M3a.step_p50=%.4f M3b.step_p50=%.4f resid_zero=%.3f resid_best=%.3f "
          "expl=%.4f shift_p50=%.2f dy=%.3f"
          % (v["M3a"]["a_step_p50"], v["M3a"]["b_step_p50"],
             v["M3c"]["resid_zero_p50"], v["M3c"]["resid_best_p50"],
             v["M3c"]["explained_frac"], v["M3c"]["shift_p50"],
             v["M3c"]["dy_p50"]))
print("\n== per-run digest ==")
for name, d in runs.items():
    m = d["metrics"]; mc = m["M3c"]; b = m["B"]; m3 = m["M3"]
    print("%-16s M3a=%.3f M3b=%.3f onpath95=%.2f | M3c shift=%.2f dy=%.2f "
          "rz=%.2f rb=%.2f expl=%.3f | B gap=%.3f M1=%.2f split=%.1f"
          % (name, m3["a_step_p50"], m3["b_step_p50"], m3["onpath"]["step_p95"],
             mc["shift_p50"], mc["dy_p50"], mc["resid_zero_p50"],
             mc["resid_best_p50"], mc["explained_frac"], b["gap_frac"],
             b["inband_M1"], b["split_px"]))
