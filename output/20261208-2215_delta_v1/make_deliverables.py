#!/usr/bin/env python3
"""Post-process the per-frame + per-patch measurements into csv/figures/report numbers."""
import csv, json, numpy as np, cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE='/home/a1/hik-4/avm_pipeline/output/20261208-2215_delta_v1'
P='20261208-2215_delta_v1_'
F_PANO=3072/(2*np.pi); F_SRC=315.6103; FPS=5.0
SEAM=[(1,0),(0,3),(3,2),(2,1)]
GRID_PS, STRIDE = 56, 76
GRID=[(x,y) for y in range(0,768-GRID_PS+1,STRIDE) for x in range(0,340-GRID_PS+1,STRIDE)]

rows=list(csv.DictReader(open(f'{HERE}/{P}delta_per_frame.csv')))
per={}
for r in rows:
    per.setdefault(r['pair'],[]).append((int(r['frame']),float(r['dx_px']),float(r['dy_px']),float(r['valid_frac']),int(r['n_patches']),float(r['dx_p10']),float(r['dx_p90'])))
S=np.load(f'{HERE}/_patches.npy',allow_pickle=True)

# ---- omega csv (panorama, user-specified reference clock) -------------------
op=np.load('/tmp/probe/omega_raw.npy')
with open(f'{HERE}/{P}omega.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pano_frame','omega_px_per_frame','omega_px_per_s','yaw_deg_s','phase_resp'])
    for (fr,dx,dy,resp) in op:
        w.writerow([int(fr),round(float(dx),3),round(float(dx)*10,2),round(float(dx)*10/F_PANO*57.2958,3),round(float(resp),3)])

# ---- delta summary per pair -----------------------------------------------
def ts(x,y,maxn=300):
    if len(x)>maxn:
        i=np.linspace(0,len(x)-1,maxn).astype(int); x,y=x[i],y[i]
    i,j=np.triu_indices(len(x),1); d=x[j]-x[i]; m=np.abs(d)>1e-3
    return float(np.median((y[j]-y[i])[m]/d[m]))
omeg={int(r[0]):float(r[1])*10/F_PANO for r in op}   # rad/s at pano frames
summary=[]
for pi,(a,b) in enumerate(SEAM):
    v=per[f'({a}, {b})']
    dx=np.array([x[1] for x in v]); n=np.array([x[4] for x in v])
    ok=(~np.isnan(dx))&(n>=3)
    # per-patch medians (robust spatial estimate)
    pm=[]
    for gi in range(len(GRID)):
        arr=np.array([q[1] for q in S[pi][gi]]); ncc=np.array([q[3] for q in S[pi][gi]])
        if len(arr)>=100 and np.median(ncc)>=0.65: pm.append(np.median(arr))
    pm=np.array(pm)
    # regression vs pano omega
    X=[];Y=[]
    for (f_) in range(503):
        i0=22+2*f_
        wv=[omeg[j] for j in (i0,i0+1,i0+2) if j in omeg]
        if not wv: continue
        k=f'({a}, {b})'
        e=[x for x in v if x[0]==f_]
        if not e or e[0][4]<3 or np.isnan(e[0][1]): continue
        X.append(float(np.mean(wv))); Y.append(e[0][1])
    X=np.array(X);Y=np.array(Y)
    sl=ts(X,Y); ic=float(np.median(Y-sl*X)); r2=float(np.corrcoef(X,Y)[0,1]**2) if len(X)>10 else np.nan
    # bootstrap SE of slope
    rng=np.random.default_rng(1); bs=[]
    for _ in range(200):
        i=rng.integers(0,len(X),len(X)); bs.append(ts(X[i],Y[i]))
    se=float(np.std(bs))
    summary.append(dict(pair=[a,b],n_frames=int(ok.sum()),dx_p50=float(np.median(dx[ok])),
        dx_p5=float(np.percentile(dx[ok],5)),dx_p95=float(np.percentile(dx[ok],95)),dx_max=float(np.nanmax(np.abs(dx[ok]))),
        dy_p50=float(np.median([x[2] for x in v if not np.isnan(x[2])])),
        valid_frac_med=float(np.median([x[3] for x in v])),
        patch_dx_med=pm.tolist(), n_patches=len(pm), patch_dx_p50=float(np.median(pm)) if len(pm) else np.nan,
        patch_dx_p95=float(np.percentile(pm,95)) if len(pm) else np.nan,
        slope_px_per_rad_s=sl, dt_ms=sl/F_PANO*1e3, dt_se_ms=se/F_PANO*1e3, r2=r2,
        omega_sd_rad_s=float(X.std()), n_reg=len(X)))
    print(a,b,summary[-1]['patch_dx_p50'],summary[-1]['dt_ms'],summary[-1]['dt_se_ms'],summary[-1]['r2'])

with open(f'{HERE}/{P}dt_estimate.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['pair_i','pair_j','dt_ji_ms','dt_se_ms','slope_px_per_rad_s','r2','n_frames_used','omega_sd_rad_s','identifiable'])
    for s in summary:
        w.writerow([s['pair'][0],s['pair'][1],round(s['dt_ms'],1),round(s['dt_se_ms'],1),
                    round(s['slope_px_per_rad_s'],2),round(s['r2'],4),s['n_reg'],round(s['omega_sd_rad_s'],3),
                    'NO' if abs(s['dt_ms'])<3*s['dt_se_ms'] else 'YES'])
cyc=sum(s['dt_ms'] for s in summary)
cyc_se=float(np.sqrt(sum(s['dt_se_ms']**2 for s in summary)))
print("cycle sum",cyc,"+/-",cyc_se)

# ---- figure: delta vs omega ------------------------------------------------
fig,axs=plt.subplots(2,2,figsize=(11,8),sharex=True)
cols=['#1f77b4','#d62728','#2ca02c','#9467bd']
for pi,(a,b) in enumerate(SEAM):
    ax=axs.flat[pi]
    v=per[f'({a}, {b})']
    X=[];Y=[]
    for f_ in range(503):
        i0=22+2*f_; wv=[omeg[j] for j in (i0,i0+1,i0+2) if j in omeg]
        e=[x for x in v if x[0]==f_]
        if not wv or not e or e[0][4]<3 or np.isnan(e[0][1]): continue
        X.append(float(np.mean(wv))); Y.append(e[0][1])
    X=np.array(X);Y=np.array(Y); s=summary[pi]
    ax.scatter(X,Y,s=6,alpha=.45,color=cols[pi])
    xx=np.linspace(X.min(),X.max(),50)
    ax.plot(xx,s['slope_px_per_rad_s']*xx+np.median(Y-s['slope_px_per_rad_s']*X),'k-',lw=1.4,
            label=f"dt={s['dt_ms']:+.0f}±{s['dt_se_ms']:.0f} ms  R²={s['r2']:.3f}")
    ax.set_title(f"cam{a}->cam{b}  (patch-median Δx={s['patch_dx_p50']:+.0f} px, n={s['n_patches']})" if s['n_patches'] else f"cam{a}->cam{b}")
    ax.set_ylabel('Δx (pan px)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
for ax in axs[1]: ax.set_xlabel('ω (rad/s, panorama)')
fig.suptitle('Seam Δx vs rig yaw rate — slope·f gives capture time offset',fontsize=11)
fig.tight_layout(); fig.savefig(f'{HERE}/{P}delta_vs_omega.png',dpi=110); plt.close(fig)

json.dump(dict(summary=summary,cycle_sum_ms=cyc,cycle_se_ms=cyc_se),open(f'{HERE}/_summary.json','w'),indent=1)
print("wrote csv+figure")
