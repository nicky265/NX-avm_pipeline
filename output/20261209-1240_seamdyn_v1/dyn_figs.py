"""Figures for the dynamic-seam prototype."""
import json, sys, numpy as np, cv2, csv
sys.path.insert(0, "src")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'output/20261209-1240_seamdyn_v1'
PREFIX = '20261209-1240_seamdyn_v1_'
d = np.load(f'{OUT}/_stage1.npz')
omega = d['omega']; shift1 = np.median(d['paths1'].astype(np.float32) - d['static_paths'], axis=1)
hit_s = d['obj_hit_static'].max(1); hit_d = d['obj_hit_dyn1'].max(1)
recs = json.load(open(f'{OUT}/_records.json'))

# fig1: per-frame seam motion vs static
fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
ax[0].plot(shift1, lw=0.8, color='tab:red', label='median |dyn-static| (px)')
ax[0].set_ylabel('seam shift (px)'); ax[0].legend(loc='upper right'); ax[0].grid(alpha=.3)
ax[1].plot(omega, lw=0.8, color='tab:blue'); ax[1].set_ylabel('yaw (deg/s)'); ax[1].grid(alpha=.3)
ax[2].plot(hit_s, lw=0.8, label='static seam', color='tab:gray')
ax[2].plot(hit_d, lw=0.8, label='dyn seam (w_obj=1)', color='tab:green')
ax[2].set_ylabel('seam rows inside object mask (frac)'); ax[2].set_xlabel('frame'); ax[2].legend(loc='upper right'); ax[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{OUT}/{PREFIX}fig1_per_frame.png', dpi=110); plt.close(fig)

# fig2: shift distribution, yaw vs quiet
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(shift1[omega > 15], bins=40, alpha=.7, label=f'yaw>15 deg/s (n={int((omega>15).sum())})')
ax[0].hist(shift1[omega < 5], bins=40, alpha=.7, label=f'yaw<5 deg/s (n={int((omega<5).sum())})')
ax[0].set_xlabel('median |dyn-static| (px)'); ax[0].legend(); ax[0].set_title('seam displacement vs rotation')
ax[1].plot(omega, shift1, '.', ms=2); ax[1].set_xlabel('yaw (deg/s)'); ax[1].set_ylabel('median |dyn-static| (px)')
ax[1].set_title('correlation'); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{OUT}/{PREFIX}fig2_shift_vs_yaw.png', dpi=110); plt.close(fig)

# fig3: M3.onpath + object rows by kind/variant
kinds = ['static', 'yaw', 'ped']; variants = ['static', 'dyn0', 'dyn1', 'free05', 'free1', 'free2']
M3 = {k: {v: [] for v in variants} for k in kinds}
OBJ = {k: {v: [] for v in variants} for k in kinds}
JUMP = {k: {v: [] for v in variants} for k in kinds}
for r in recs:
    if r['variant'] not in variants:
        continue
    k, v = r['kind'], r['variant']
    M3[k][v].append(r['M3onpath.step_p95'])
    OBJ[k][v].append(r['OBJ.hit_dyn'])
    JUMP[k][v].append(r['SC.in.jump_p95'])
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, data, title, ylab in ((axs[0], M3, 'M3.onpath.step_p95', 'step p95 (gray levels)'),
                              (axs[1], OBJ, 'seam rows inside object mask', 'frac'),
                              (axs[2], JUMP, 'SC.jump_p95 (rows in object mask)', 'jump p95')):
    x = np.arange(len(kinds)); w = 0.16
    for i, v in enumerate(variants):
        vals = [np.nanmean(data[k][v]) if data[k][v] else np.nan for k in kinds]
        ax.bar(x + (i - 2.5) * w, vals, w, label=v)
    ax.set_xticks(x); ax.set_xticklabels(kinds); ax.set_title(title); ax.set_ylabel(ylab); ax.grid(alpha=.3, axis='y')
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/{PREFIX}fig3_metrics_by_kind.png', dpi=110); plt.close(fig)

# fig4/5: 4x crops static vs dyn1 around each seam
static_paths = np.load('20261204-2200_alt1n16_v1/seam_paths.npy')
for kind in ('ped', 'yaw'):
    fr = [r for r in recs if r['kind'] == kind]
    if not fr:
        continue
    fi = fr[0]['frame']
    a = cv2.imread(f'{OUT}/{PREFIX}pano_{kind}_f{fi:04d}_static.png')
    b = cv2.imread(f'{OUT}/{PREFIX}pano_{kind}_f{fi:04d}_dyn1.png')
    if a is None or b is None:
        continue
    tiles = []
    for p in range(4):
        xc = int(round(float(np.median(static_paths[:, p]))))
        y0, y1 = 330, 470
        x0, x1 = xc - 60, xc + 60
        ca = cv2.resize(a[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cb = cv2.resize(b[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        tile = np.zeros((ca.shape[0], ca.shape[1] * 2 + 6, 3), np.uint8)
        tile[:, :ca.shape[1]] = ca; tile[:, ca.shape[1] + 6:] = cb
        cv2.putText(tile, f'seam{p} static', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
        cv2.putText(tile, 'dyn1', (ca.shape[1] + 10, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
        tiles.append(tile)
    h = max(t.shape[0] for t in tiles)
    wsum = sum(t.shape[1] for t in tiles) + 6 * (len(tiles) - 1)
    canvas = np.zeros((h, wsum, 3), np.uint8)
    x = 0
    for t in tiles:
        canvas[:t.shape[0], x:x + t.shape[1]] = t; x += t.shape[1] + 6
    cv2.imwrite(f'{OUT}/{PREFIX}fig_{kind}_crops4x.png', canvas)
    print('crops', kind, fi)
print('figs done')
