"""Seam visual QA: strips, 4x paired zooms, red-line panorama."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2
import numpy as np

SRC = Path("/home/a1/hik-4/avm_pipeline/src")
sys.path.insert(0, str(SRC))
from common import SEAM_PAIRS  # noqa: E402
from geom import load_calib, seam_eq_locus_all  # noqa: E402
from lutio import read_lut, read_weight  # noqa: E402
from render import render  # noqa: E402

GEOM = Path("/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1")
AUDIT = Path("/home/a1/hik-4/hik-quad_gpu/data/audit-1840")
OUT = Path("/home/a1/hik-4/avm_pipeline/output")
ORDER = [(0, 3), (3, 2), (2, 1), (1, 0)]   # seam_paths column order
W, H = 3072, 768


def load_run(run: Path):
    maps, weights = [], []
    for c in range(4):
        mx, my, _h, _d = read_lut(str(run / f"camera_{c}/lut.bin"))
        maps.append((mx, my))
        weights.append(read_weight(str(run / f"camera_{c}/weight.bin")))
    return maps, weights


def load_frames():
    return [cv2.imread(str(AUDIT / f"cam{c}.png"), cv2.IMREAD_COLOR) for c in range(4)]


def gray_layers(frames, maps):
    out = []
    for c in range(4):
        gray = cv2.cvtColor(frames[c], cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(cv2.remap(gray, maps[c][0], maps[c][1], cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan))
    return out


def label(img, text, x=6, y=22, scale=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def strips(panos, grays, paths, weights, n, run_id):
    files = []
    for i, pair in enumerate(ORDER):
        a, b = pair
        path = paths[:, i]
        xc = int(round(np.nanmedian(path)))
        x0 = max(0, min(W - 450, xc - 225))
        crop_l = panos["base"][:, x0:x0+450]
        crop_m = panos["seam"][:, x0:x0+450]
        diff = np.abs(grays[a] - grays[b])
        diff = np.nan_to_num(diff, nan=0.0)
        right = cv2.applyColorMap(np.clip(diff * 3.0, 0, 255).astype(np.uint8),
                                  cv2.COLORMAP_INFERNO)[:, x0:x0+450]
        for col, color in ((xc - n // 2, (255, 255, 255)), (xc + n // 2, (255, 255, 255))):
            if x0 <= col < x0 + 450:
                right[:, col - x0] = color
        for row in range(768):
            sx = path[row]
            if np.isfinite(sx):
                col = int(round(sx)) - x0
                if 0 <= col < 450:
                    right[row, col] = (0, 255, 0)
            xe = x_eq_eval[row, i]
            if np.isfinite(xe):
                col = int(round(xe)) - x0
                if 0 <= col < 450:
                    right[row, col] = (0, 200, 255)
        panel = np.hstack([crop_l, crop_m, right])
        cv2.line(panel, (450, 0), (450, 767), (90, 90, 90), 1)
        cv2.line(panel, (900, 0), (900, 767), (90, 90, 90), 1)
        label(panel, f"geom_v1 ramp8 | seam N={n} x~{xc}", 6)
        label(panel, f"cam{a}-cam{b}", 456)
        label(panel, "|Ia-Ib|x3  green=path  orange=x_eq  white=+-N/2", 906, 22, 0.42)
        name = OUT / run_id / f"{run_id}_strip_{i}_{a}-{b}.png"
        cv2.imwrite(str(name), panel)
        files.append(name)
    return files


def zooms(panos, paths, n, run_id):
    files = []
    cw, ch, zoom = 200, 300, 4
    for i, pair in enumerate(ORDER):
        a, b = pair
        path = paths[:, i]
        xc = int(round(np.nanmedian(path)))
        x0 = max(0, min(W - cw, xc - cw // 2))
        y0 = 384 - ch // 2
        left = cv2.resize(panos["base"][y0:y0+ch, x0:x0+cw], (cw*zoom, ch*zoom),
                          interpolation=cv2.INTER_CUBIC)
        right = cv2.resize(panos["seam"][y0:y0+ch, x0:x0+cw], (cw*zoom, ch*zoom),
                           interpolation=cv2.INTER_CUBIC)
        for row in range(ch*zoom):
            sy = path[y0 + row // zoom]
            if np.isfinite(sy):
                col = int(round(sy)) - x0
                if 0 <= col < cw:
                    right[row, col*zoom:col*zoom + zoom] = (0, 0, 255)
        label(left, f"geom_v1  cam{a}-{b}", 6, 24, 0.6)
        label(right, f"seam N={n}", 6, 24, 0.6)
        pair_img = np.hstack([left, right])
        cv2.line(pair_img, (cw*zoom, 0), (cw*zoom, ch*zoom-1), (255, 255, 255), 2)
        name = OUT / run_id / f"{run_id}_zoom4x_{i}_{a}-{b}.png"
        cv2.imwrite(str(name), pair_img)
        files.append(name)
    return files


def panorama(panos, paths, run_id):
    img = panos["seam"].copy()
    for i in range(4):
        path = paths[:, i]
        pts = np.array([[int(round(x)), y] for y, x in enumerate(path) if np.isfinite(x)],
                       dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, (0, 0, 255), 2, cv2.LINE_AA)
    for i, pair in enumerate(ORDER):
        xc = int(round(np.nanmedian(paths[:, i])))
        cv2.putText(img, f"cam{pair[0]}-cam{pair[1]} x~{xc}",
                    (min(xc + 6, W - 250), 758), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1, cv2.LINE_AA)
    name = OUT / run_id / f"{run_id}_panorama_seamlines.png"
    cv2.imwrite(str(name), img)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    run_id = run.name
    (OUT / run_id).mkdir(parents=True, exist_ok=True)
    maps, weights = load_run(run)
    base_maps, base_weights = load_run(GEOM)
    frames = load_frames()
    panos = {"base": render(frames, base_maps, base_weights),
             "seam": render(frames, maps, weights)}
    grays = gray_layers(frames, maps)
    paths = np.load(run / "seam_paths.npy")
    n = int(__import__("json").load(open(run / "seam.json"))["feather_px"])
    from geom import load_calib, seam_eq_locus_all
    recs = load_calib("/home/a1/hik-4/Calibration/2027-12-4_1_1840")
    xe, _t = seam_eq_locus_all([r["intr"] for r in recs], [r["extr"] for r in recs], W, H, 360.0)
    global x_eq_eval
    x_eq_eval = np.stack([xe[:, list(SEAM_PAIRS).index(p)] for p in ORDER], axis=1)
    files = strips(panos, grays, paths, weights, n, run_id)
    files += zooms(panos, paths, n, run_id)
    files.append(panorama(panos, paths, run_id))
    print("\n".join(map(str, files)))


x_eq_eval = None

if __name__ == "__main__":
    main()
