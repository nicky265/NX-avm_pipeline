#!/usr/bin/env python3
"""Build the geom_v1 calibration set (3072x768 cylindrical LUT + ramp8 weights).

Reproduces:
  * lut.bin from the 2027-12-4_1_1840 yml via hikquad::buildCylindricalLut
    (equivalent C++ binary: hik-quad_gpu/build-09-a/tools/lut_gen);
  * weight.bin = softmax_k(-theta_k / 8 deg), 1e-3 cutoff, per-pixel
    renormalisation and lone-pixel coverage restore (same contract as
    hik-quad_gpu/tools/lut_weight_ramp.py, but writes real files, no symlinks);
  * manifest.json with provenance, coverage, per-row density and old-LUT diff.

Usage (from avm_pipeline):
  python3 20261204-1405_geom_v1/src/build_geom_v1.py \
      --calib ../Calibration/2027-12-4_1_1840 \
      --old-lut ../Calibration/2027-12-4_1_1840 \
      --out 20261204-1405_geom_v1 \
      --outdir output/20261204-1405_geom_v1
"""
import argparse, hashlib, json, os, struct, datetime
import numpy as np
import cv2

MAGIC_LUT = b'PLUT'
MAGIC_WGT = b'PWGT'


def read_bin(path):
    with open(path, 'rb') as f:
        magic, ver, dt, w, h, cam, res = struct.unpack('<4sHHiiii', f.read(24))
        data = np.fromfile(f, dtype=np.float32)
    n = w * h
    a = data[:n].reshape(h, w)
    b = data[n:].reshape(h, w) if data.size >= 2 * n else None
    return w, h, a, b


def write_weight(path, w2, camera):
    h, w = w2.shape
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sHHiiii', MAGIC_WGT, 1, 0, w, h, camera, 0))
        f.write(np.ascontiguousarray(w2, dtype=np.float32).tobytes())


def td_of_theta(theta, d):
    t2 = theta * theta
    return theta * (1 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4)


def field_angle(mapx, mapy, k, d):
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    td = np.hypot((mapx - cx) / fx, (mapy - cy) / fy).astype(np.float64)
    grid = np.linspace(0.0, 1.95, 4000)
    td_grid = td_of_theta(grid, d)
    theta = np.interp(np.clip(td, 0.0, td_grid.max()), td_grid, grid)
    theta[mapx < 0] = np.nan
    return theta


def read_yaml(path):
    import cv2
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    k = fs.getNode('K').mat()
    d = fs.getNode('D').mat().ravel()
    fs.release()
    return k, d


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jacobian(mx, my):
    du = np.gradient(mx, axis=1)
    dv = np.gradient(mx, axis=0)
    du2 = np.gradient(my, axis=1)
    dv2 = np.gradient(my, axis=0)
    return np.abs(du * dv2 - dv * du2)


def row_density(mx, my, w, weight):
    J = jacobian(mx, my)
    out = np.full(mx.shape[0], np.nan)
    for r in range(mx.shape[0]):
        m = (mx[r] >= 0) & (weight[r] > 0.05) & (J[r] > 0)
        if m.any():
            out[r] = np.median(J[r][m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True)
    ap.add_argument('--old-lut', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--ramp', type=float, default=8.0)
    ap.add_argument('--cutoff', type=float, default=1e-3)
    ap.add_argument('--cameras', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    created = datetime.datetime.now().astimezone().isoformat(timespec='seconds')

    raw, valid = [], []
    for cam in range(a.cameras):
        d = os.path.join(a.out, f'camera_{cam}')
        w, h, mx, my = read_bin(os.path.join(d, 'lut.bin'))
        raw.append((mx, my))
        valid.append(mx >= 0)
    valid = np.stack(valid)
    # Geometric field angle of each panorama direction w.r.t. each camera axis.
    # NOTE: the field_angle() inversion used by tools/lut_weight_ramp.py is not
    # used here: buildCylindricalLut's fold check compares the *distorted* radius
    # to fold_radius, so rays 90..150 deg behind a camera can fold back to a
    # small theta_d and still land inside the image (588k such pixels per
    # camera in this set).  Inverting those maps yields a small angle and would
    # make the wrong camera dominate.  The geometric angle is exactly the
    # quantity the LUT builder itself uses for its sigma weight.
    fwd = []
    for cam in range(a.cameras):
        fs = cv2.FileStorage(os.path.join(a.out, f'camera_{cam}', 'extrinsics.yml'),
                             cv2.FILE_STORAGE_READ)
        R = fs.getNode('R_cw').mat(); fs.release()
        fwd.append((R @ np.array([0.0, 0.0, 1.0])).ravel())
    H, W = raw[0][0].shape
    th = (np.arange(W) + 0.5 - 0.5 * W) / (W / (2 * np.pi))
    yv = (np.arange(H) + 0.5 - 0.5 * H) / (W / (2 * np.pi))
    dirs = np.stack([np.sin(th)[None, :].repeat(H, 0),
                     yv[:, None].repeat(W, 1),
                     np.cos(th)[None, :].repeat(H, 0)], -1)
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.einsum('hwc,kc->khw', dirs,
                                                   np.stack(fwd)), -1, 1)))
    weight = np.exp(-angle / a.ramp)
    weight[~valid] = 0.0
    weight /= np.maximum(weight.sum(axis=0, keepdims=True), 1e-12)
    weight[weight < a.cutoff] = 0.0
    lonely = weight.sum(axis=0) <= 0
    restored = int(lonely.sum())
    if lonely.any():
        best = np.argmin(angle, axis=0)
        ly, lx = np.nonzero(lonely)
        weight[best[ly, lx], ly, lx] = 1.0
    weight /= np.maximum(weight.sum(axis=0, keepdims=True), 1e-12)

    for cam in range(a.cameras):
        write_weight(os.path.join(a.out, f'camera_{cam}', 'weight.bin'), weight[cam], cam)

    # ---- statistics ----
    W, H = raw[0][0].shape[1], raw[0][0].shape[0]
    cov = (weight > 0).sum(0)
    wsum = weight.sum(0)
    stats = dict(
        run_id='20261204-1405_geom_v1',
        created=created,
        source_calib=os.path.abspath(a.calib),
        width=W, height=H,
        focal_px=round(W / (2 * np.pi), 6),
        fov_deg=360.0,
        sigma_deg_geometry=None,
        weight_scheme=f'softmax(-theta/{a.ramp}deg), cutoff {a.cutoff}, coverage restore',
        restored_lonely_pixels=restored,
        coverage=dict(none=round(100 * float((cov == 0).mean()), 3),
                      one=round(100 * float((cov == 1).mean()), 3),
                      two=round(100 * float((cov == 2).mean()), 3),
                      more=round(100 * float((cov > 2).mean()), 3)),
        weight_sum_min=round(float(wsum.min()), 6),
        weight_sum_max=round(float(wsum.max()), 6),
        yml_sha256={},
    )
    for cam in range(a.cameras):
        for name in ('intrinsics.yml', 'extrinsics.yml'):
            stats['yml_sha256'][f'camera_{cam}/{name}'] = sha256(
                os.path.join(a.out, f'camera_{cam}', name))

    # per-row density + smoothness (dominant camera, weight > 0.05)
    Js = np.stack([jacobian(mx, my) for mx, my in raw])
    dom = np.argmax(weight, 0)
    Jdom = np.take_along_axis(Js, dom[None, :, :], axis=0)[0]
    wmax = weight.max(0)
    jrow = np.full(H, np.nan)
    for r in range(H):
        m = (wmax[r] > 0.05) & (Jdom[r] > 0)
        if m.any():
            jrow[r] = np.median(Jdom[r][m])
    step = np.abs(np.diff(jrow))
    stats['density'] = dict(
        jacobian_p5=round(float(np.nanpercentile(jrow, 5)), 4),
        jacobian_p50=round(float(np.nanpercentile(jrow, 50)), 4),
        jacobian_p95=round(float(np.nanpercentile(jrow, 95)), 4),
        row_step_max=round(float(np.nanmax(step)), 5),
        row_step_max_at=int(np.nanargmax(step)),
        row_step_rms=round(float(np.sqrt(np.nanmean(step**2))), 5),
    )

    # old-LUT diff
    old = []
    for cam in range(a.cameras):
        w2, h2, omx, omy = read_bin(os.path.join(a.old_lut, f'camera_{cam}', 'lut.bin'))
        nmx, nmy = raw[cam]
        v = (omx >= 0) & (nmx >= 0)
        dx = np.abs(omx - nmx)[v]
        dy = np.abs(omy - nmy)[v]
        bot = np.zeros_like(v); bot[H // 2 + 8:] = True
        fb = ((omx == nmx) & (omy == nmy) & v).sum() / max(v.sum(), 1)
        vb = v & bot
        dxb = np.abs(omx - nmx)[vb]; dyb = np.abs(omy - nmy)[vb]
        old.append(dict(
            camera=cam,
            identical_pixels_pct=round(100 * float(fb), 3),
            mapx_p50=round(float(np.percentile(dx, 50)), 3),
            mapx_p99=round(float(np.percentile(dx, 99)), 3),
            mapx_max=round(float(dx.max()), 3),
            mapy_p50=round(float(np.percentile(dy, 50)), 3),
            mapy_p99=round(float(np.percentile(dy, 99)), 3),
            mapy_max=round(float(dy.max()), 3),
            bottom_mapx_p50=round(float(np.percentile(dxb, 50)), 3),
            bottom_mapx_p99=round(float(np.percentile(dxb, 99)), 3),
            bottom_mapy_p50=round(float(np.percentile(dyb, 50)), 3),
            bottom_mapy_p99=round(float(np.percentile(dyb, 99)), 3),
        ))
    stats['old_lut_diff'] = old

    # file hashes
    stats['output_sha256'] = {}
    for cam in range(a.cameras):
        for name in ('lut.bin', 'weight.bin'):
            stats['output_sha256'][f'camera_{cam}/{name}'] = sha256(
                os.path.join(a.out, f'camera_{cam}', name))

    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    # ---- figures ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    focal = W / (2 * np.pi)
    elev = np.degrees(np.arctan((np.arange(H) + 0.5 - 0.5 * H) / focal))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(elev, jrow, lw=1)
    ax[0].axvline(0, color='k', lw=0.5, ls='--')
    ax[0].set_xlabel('panorama elevation (deg)'); ax[0].set_ylabel('median |J| (src px per pano px)')
    ax[0].set_title('geom_v1 per-row sampling density'); ax[0].grid(alpha=.3)
    ax[1].plot(elev[1:], step, lw=1)
    ax[1].set_xlabel('panorama elevation (deg)'); ax[1].set_ylabel('|dJ/drow|')
    ax[1].set_title('row-to-row density smoothness'); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, 'geom_v1_density.png'), dpi=130)
    plt.close(fig)
    print(json.dumps(stats['density'], indent=1))
    print('coverage', stats['coverage'], 'restored', restored)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
