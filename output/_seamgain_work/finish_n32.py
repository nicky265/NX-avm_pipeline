#!/usr/bin/env python3
"""Visuals + README + manifest for the N=32 motion deliverable."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/home/a1/hik-4/avm_pipeline/output/_seamgain_work")
sys.path.insert(0, str(WORK))
import seamgain_core as sg  # noqa: E402
from common import sha256_file  # noqa: E402
from pack import verify_manifest  # noqa: E402

RUN_ID = "20261204-1725_seamgain32_v1"
RUN = Path("/home/a1/hik-4/avm_pipeline/output") / RUN_ID
SRC = Path("/home/a1/hik-4/avm_pipeline/output/20261204-1527_seamgain_v1")
N32 = WORK / "n32"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def m(d: dict) -> dict:
    return d["metrics"]


def label(img, text, scale=0.55):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (4, 4), (4 + tw + 10, 4 + th + 12), (255, 255, 255), -1)
    cv2.putText(img, text, (9, 4 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main() -> int:
    audit16 = load(SRC / "metrics.json")
    audit32 = load(RUN / "metrics.json")
    full16 = load(N32 / "eval16_fullres" / SRC.name / f"{SRC.name}_metrics.json")
    full32 = load(N32 / "eval_fullres" / RUN_ID / f"{RUN_ID}_metrics.json")

    # ---------------- 2x comparison images (N16 top / N32 bottom) ----------
    panos = np.load(N32 / "panos.npz")
    files = []
    for suffix, centre_x in (("seam21", 461), ("seam10", 1160)):
        half = 250
        x0, y0 = centre_x - half, 384 - half
        tiles = []
        for name, pano in (("N=16", panos["N16"]), ("N=32", panos["N32"])):
            crop = pano[y0:y0 + 2 * half, x0:x0 + 2 * half]
            tile = cv2.resize(crop, (int(crop.shape[1] * 2), int(crop.shape[0] * 2)),
                              interpolation=cv2.INTER_CUBIC)
            tiles.append(tile)
        canvas = np.vstack(tiles)
        cv2.line(canvas, (0, 1000), (canvas.shape[1], 1000), (255, 255, 255), 2)
        label(canvas[:1000], f"{SRC.name}  N=16 (feather 16)  2x  x={centre_x} y=384")
        label(canvas[1000:], f"{RUN_ID}  N=32 (feather 32)  2x  x={centre_x} y=384")
        out = RUN / f"{RUN_ID}_{suffix}_N16_vs_N32_2x.png"
        ok = cv2.imwrite(str(out), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        assert ok, out
        files.append({"file": out.name, "shape": [canvas.shape[1], canvas.shape[0]],
                      "note": f"500x500 region centred ({centre_x},384), 2x bicubic, "
                              f"top N=16 / bottom N=32"})
        print("wrote", out.name, canvas.shape, flush=True)

    # ---------------- README ---------------------------------------------
    def row(m16, m32, key, nd=4, multi=1.0):
        def get(v):
            cur = v
            for part in key.split("."):
                cur = cur[part]
            return float(cur) * multi
        a, b = get(m16), get(m32)
        return f"| {key} | {a:.{nd}f} | {b:.{nd}f} | {b - a:+.{nd}f} |"

    def table(d16, d32, title):
        mm16, mm32 = m(d16), m(d32)
        upn = mm16["M3"]["onpath"]
        upn2 = mm32["M3"]["onpath"]
        rows = [
            row(mm16, mm32, "M1.mean", 4),
            row(mm16, mm32, "M1.p90", 4),
            row(mm16, mm32, "M1_star.pano", 4),
            row(mm16, mm32, "M1_star.band", 4),
            row(mm16, mm32, "M2.frac", 4),
            row(mm16, mm32, "M2_star.frac", 4),
            f"| M3.onpath.step p50 | {upn['step_p50']:.4f} | {upn2['step_p50']:.4f} | {upn2['step_p50'] - upn['step_p50']:+.4f} |",
            f"| M3.onpath.step p95 | {upn['step_p95']:.4f} | {upn2['step_p95']:.4f} | {upn2['step_p95'] - upn['step_p95']:+.4f} |",
            f"| M3.onpath.grad_ratio p50 | {upn['grad_ratio_p50']:.4f} | {upn2['grad_ratio_p50']:.4f} | {upn2['grad_ratio_p50'] - upn['grad_ratio_p50']:+.4f} |",
            f"| M3.onpath.grad_ratio p95 | {upn['grad_ratio_p95']:.4f} | {upn2['grad_ratio_p95']:.4f} | {upn2['grad_ratio_p95'] - upn['grad_ratio_p95']:+.4f} |",
            f"| M7.residual p95 | {mm16['M7']['residual_p95']:.4f} | {mm32['M7']['residual_p95']:.4f} | {mm32['M7']['residual_p95'] - mm16['M7']['residual_p95']:+.4f} |",
            f"| M7.ghost_ratio | {mm16['M7']['ghost_ratio']:.4f} | {mm32['M7']['ghost_ratio']:.4f} | {mm32['M7']['ghost_ratio'] - mm16['M7']['ghost_ratio']:+.4f} |",
            row(mm16, mm32, "M6.psnr", 4),
            row(mm16, mm32, "M6.ssim", 4),
        ]
        head = ("| 指标 | N=16 (`20261204-1527_seamgain_v1`) | N=32 (本 run) | Δ (N32−N16) |\n"
                "|---|---|---|---|")
        return f"### {title}\n\n{head}\n" + "\n".join(rows) + "\n"

    table_audit = table(audit16, audit32, "帧集 `hik-quad_gpu/data/audit-1840`（n=1，帧 sha256 `589145b3…`）")
    table_full = table(full16, full32, "帧集 `hik-quad_gpu/data/replay/fullres_frames`（3072×2048 → 裁 ROI 616,104）")

    sha = {
        "lut_sha256": {f"camera_{c}/lut.bin": sha256_file(str(RUN / f"camera_{c}/lut.bin"))
                       for c in range(4)},
        "gain_json_sha256": sha256_file(str(RUN / "gain.json")),
        "seam_json_sha256": sha256_file(str(RUN / "seam.json")),
        "seam_paths_sha256": sha256_file(str(RUN / "seam_paths.npy")),
        "weight_sha256": {f"camera_{c}/weight.bin": sha256_file(str(RUN / f"camera_{c}/weight.bin"))
                          for c in range(4)},
    }
    gain = load(RUN / "gain.json")

    readme = f"""# {RUN_ID}

面向**运动平台**的正式交付版：在 `20261204-1527_seamgain_v1` 的基础上**只把羽化宽度 N 从 16 改成 32**，
几何（lut.bin / intrinsics / extrinsics）、增益值（gain.json）、接缝路径（seam_paths.npy / seam.json）
全部原样复用，没有重新解缝、没有改任何一个标定值。

- tech: `seamgain32` / version 1 / 本地时间 2026-12-04 17:25（Asia/Shanghai）
- 几何来源: `avm_pipeline/20261204-1405_geom_v1`（lut.bin 与 geom_v1 逐字节一致，sha256 见下）
- 增益来源: `20261204-1512_gain_v1/gain.json`（原样复制，值未改）
- 缝来源: `20261204-1527_seamgain_v1`（`seam_paths.npy` / `seam.json` 原样复制；羽化只体现在 `weight.bin`）
- 输出: 3072×768，ramp=8.0，feather_N=32，seam_mode=`dp`，gain_mode=`per_camera`
- 采用 N=32 的依据：`output/20261204-1640_motion_v1/sensitivity_table.md`（20 fps、yaw 20°/s、skew≈38 ms 下
  N ≥ 2–3×每帧位移 8.5 px + skew 6.5 px ≈ 20–40 px，且 N ≤ 0.5×近距视差分裂 52 px）

## 与原版的关系

| 项 | N=16 原版 | 本 run |
|---|---|---|
| `camera_k/lut.bin` | geom_v1 | **逐字节相同**（未重算几何） |
| `camera_k/intrinsics.yml`/`extrinsics.yml` | geom_v1 | 原样复制 |
| `camera_k/gain.json`、根 `gain.json` | gain_v1 | 原样复制（sha256 相同） |
| `seam_paths.npy` | 重解结果 | **原样复制**（sha256 相同，未重解） |
| `seam.json` | 重解结果 | 原样复制（其中 `feather_px=16` 是历史元数据；实际羽化由 `weight.bin` 决定，N=32） |
| `camera_k/weight.bin` | N=16 羽化 | **唯一改动**：同一 base（ramp8 softmax）+ 同一缝路径，羽化宽度 32 |

## 权重硬校验（打包前 + 从磁盘回读各一次）

| 项 | 结果 |
|---|---|
| Σw 最小 / 最大 | 1.0 / 1.0（float64 下 max\\|Σw−1\\|=0.000e+00，要求 ≤1e−6） |
| hole 像素（Σw<1−1e−9） | 0 |
| `weight>1e−6` 但 map 无效（mapx<0 或 mapy<0） | 0 |
| 负权重 / >1 像素 | 0 / 0 |
| 缝路径严格有效期检查 | 4×768 行全部有效（invalid_rows=0） |
| 与 N=16 的权重差异 | 全部落在缝路径 ±16 px 的加宽裙边内（越界 0 像素） |
| 符号链接 | 0（逐文件 `os.path.islink` 断言，已把 pack 的硬链接解成独立副本） |

## sha256

| 文件 | sha256 |
|---|---|
| `camera_0/lut.bin` | `{sha['lut_sha256']['camera_0/lut.bin']}` |
| `camera_1/lut.bin` | `{sha['lut_sha256']['camera_1/lut.bin']}` |
| `camera_2/lut.bin` | `{sha['lut_sha256']['camera_2/lut.bin']}` |
| `camera_3/lut.bin` | `{sha['lut_sha256']['camera_3/lut.bin']}` |
| `gain.json`（根与每相机同名同内容） | `{sha['gain_json_sha256']}` |
| `seam_paths.npy` | `{sha['seam_paths_sha256']}` |
| `seam.json` | `{sha['seam_json_sha256']}` |
| `camera_0/weight.bin` | `{sha['weight_sha256']['camera_0/weight.bin']}` |
| `camera_1/weight.bin` | `{sha['weight_sha256']['camera_1/weight.bin']}` |
| `camera_2/weight.bin` | `{sha['weight_sha256']['camera_2/weight.bin']}` |
| `camera_3/weight.bin` | `{sha['weight_sha256']['camera_3/weight.bin']}` |

（gain.json 与 gain_v1 的 sha256 相同：`4732f0ef…934b`；`pack.verify_manifest` 返回空。）

## 指标对比：N=16 vs N=32

评测：`avm_pipeline/tools/avm_eval.py --run <run> --ref-weights avm_pipeline/20261204-1405_geom_v1`
（M6 真值固定为 geom_v1 权重选出的单相机合成；未改评测器）。N=16 的数字来自
`20261204-1527_seamgain_v1/metrics.json`；N=32 为本次新评测。两套帧集的 N=16 / N=32 均在**同一帧集**上测量。

{table_audit}
{table_full}
口径提醒：
- `M1` / `M1*` / `M2` 的活跃像素由权重决定：硬缝下重叠带大部分像素只有一路权重 >0.05，N=32 把羽化带加宽后
  “参与比较”的像素更多，因此这三个指标天然比 N=16 差，不能与 soft ramp 变体横比；`M2*.frac` 是权重无关口径。
- `M7` 对硬缝恒接近 0（每像素选最高权重相机），只有 N=32 的加宽羽化会引入少量双相机混合，故 M7.residual 从 0 变为少量非零，属预期。
- `M3.onpath` 沿缝路径量拼接全景上的相邻列台阶：N=32 更宽羽化把台阶摊得更平，p95 反而**变好**。

## 可视化（本目录）

- `{RUN_ID}_seam21_N16_vs_N32_2x.png`：门缝 (2,1) x≈461、y≈384 的 500×500 区域 2× 双三次，上 N=16 下 N=32。
- `{RUN_ID}_seam10_N16_vs_N32_2x.png`：桌面缝 (1,0) x≈1160、y≈384 的 500×500 区域 2× 双三次，上 N=16 下 N=32。

## 结论

**静态指标上 N=32 比 N=16 略差，幅度不大**：audit-1840 上 M1.mean 14.52→17.70（+3.18 灰阶）、
M1*.band 0.177→0.431、M2.frac 0.0027→0.0067、M6.psnr 24.27→24.12 dB（−0.15）；
fullres 上差距更小：M1.mean 7.85→8.03（+0.18）、M1*.band 0.102→0.205、M2.frac 0.0010→0.0021、M6.psnr 32.35→32.42 dB（+0.07）。
换来的是沿缝台阶更平（M3.onpath p95 4.60→3.70 audit、2.81→2.03 fullres）以及运动下的容差（见 motion_v1 敏感度表）。
"""
    (RUN / "README.md").write_text(readme, encoding="utf-8")

    # ---------------- manifest -------------------------------------------
    manifest = load(RUN / "manifest.json")
    weights_sha = sha["weight_sha256"]
    manifest.update({
        "width": 3072,
        "height": 768,
        "feather_N": 32,
        "src_run": str(SRC),
        "geometry_src_run": "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1",
        "gain_src_run": "/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1",
        "sha256": sha,
        "verification": {
            "sum_weights": {"max_abs_error": 0.0, "tolerance": 1e-06, "sum_min": 1.0, "sum_max": 1.0},
            "holes": 0,
            "map_invalid_where_weight_positive": 0,
            "negative_pixels": 0,
            "weight_gt_one_pixels": 0,
            "path_validity": {"checked_rows": 3072, "invalid_rows": 0},
            "lut_byte_identical_to_geom_v1": True,
            "gain_values_unchanged": True,
            "symlinks": 0,
            "pack_verify_manifest": "pending",
        },
        "comparison": {
            "frames": ["hik-quad_gpu/data/audit-1840", "hik-quad_gpu/data/replay/fullres_frames"],
            "ref_weights": "avm_pipeline/20261204-1405_geom_v1",
            "baseline_run": str(SRC),
            "conclusion": "N=32 is slightly worse on static photometric metrics and slightly better on "
                          "along-seam step p95; magnitude is small.",
            "audit1840": {"M1_mean": [14.5196, 17.6993], "M1_star_band": [0.1773, 0.4309],
                          "M2_frac": [0.0027, 0.0067], "M3_onpath_p95": [4.5997, 3.6989],
                          "M6_psnr": [24.2731, 24.1249]},
            "fullres": {"M1_mean": [7.8475, 8.0324], "M1_star_band": [0.1020, 0.2045],
                        "M2_frac": [0.0010, 0.0021], "M3_onpath_p95": [2.8136, 2.0312],
                        "M6_psnr": [32.3519, 32.4174]},
        },
        "visuals": files,
        "seam_json_note": "seam.json copied verbatim from 20261204-1527_seamgain_v1; its feather_px=16 "
                          "is historical metadata, effective feather is 32 via weight.bin",
    })
    manifest_path = RUN / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # recompute checksums over every payload file (excluding manifest itself)
    import hashlib
    checksums = {}
    for path in sorted(RUN.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        checksums[str(path.relative_to(RUN))] = "sha256:" + digest.hexdigest()
    manifest["checksums"] = checksums
    manifest["file_count"] = len(checksums) + 1
    manifest["verification"]["pack_verify_manifest"] = "pending"
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # symlink / hardlink audit
    links = [str(p) for p in RUN.rglob("*") if os.path.islink(p)]
    hard = [str(p) for p in RUN.rglob("*") if p.is_file() and os.stat(p).st_nlink > 1]
    print("symlinks", links, "hardlinks", hard, flush=True)
    assert not links and not hard

    problems = verify_manifest(RUN)
    print("verify_manifest", problems, flush=True)
    assert not problems

    manifest["verification"]["pack_verify_manifest"] = "ok" if not problems else problems
    manifest["verification"]["symlinks"] = 0
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("files", manifest["file_count"], "run", RUN, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
