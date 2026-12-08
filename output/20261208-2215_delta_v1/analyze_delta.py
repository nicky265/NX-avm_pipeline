#!/usr/bin/env python3
"""Robust regression dx_pair(t) = a + b*omega(t) -> delta_t = b / f_pano.
Also produces the omega csv and the dt estimate csv."""
import sys, csv, json, numpy as np
HERE='/home/a1/hik-4/avm_pipeline/output/20261208-2215_delta_v1'
F_PANO=3072/(2*np.pi); F_SRC=315.6103
FPS_SRC=5.0
SEAM_PAIRS=((1,0),(0,3),(3,2),(2,1))
# --- omega from panorama (already computed) and from each camera's source frames
op=np.load('/tmp/probe/omega_raw.npy')       # pano: frame, dx_px(frame), dy, resp
om=[np.load(f'/tmp/probe/camomega_{k}.npy') for k in range(4)]
def theil_sen(x,y,maxn=400):
    n=len(x)
    if n>maxn:
        idx=np.linspace(0,n-1,maxn).astype(int); x,y=x[idx],y[idx]; n=maxn
    i,j=np.triu_indices(n,1)
    dx=x[j]-x[i]; m=(np.abs(dx)>1e-3)
    slopes=(y[j]-y[i])[m]/dx[m]
    return float(np.median(slopes))
rows=list(csv.DictReader(open(f'{HERE}/20261208-2215_delta_v1_delta_per_frame.csv')))
dxmap={}
for r in rows:
    k=(r['pair'],int(r['frame'])); dxmap[k]=(float(r['dx_px']),float(r['dy_px']),float(r['valid_frac']),int(r['n_patches']),float(r['dx_p10']),float(r['dx_p90']))
nfr=max(int(r['frame']) for r in rows)+1
# omega per camera frame (rad/s) from source phase correlation
omg={}
for k in range(4):
    d=om[k]
    for (i,dx,dy,resp) in d:
        omg[(k,int(i))]=dx*FPS_SRC/F_SRC
out=[]
for pi,(a,b) in enumerate(SEAM_PAIRS):
    xs=[];ys=[];ws=[]
    for f in range(nfr):
        key=(f'({a}, {b})',f)
        if key not in dxmap: continue
        v=dxmap[key]
        if v[3]<3: continue
        # use the A camera's own frame-to-frame rotation rate (its clock)
        if (a,f) not in omg or (a,f+1) not in omg: continue
        w=0.5*(omg[(a,f)]+omg[(a,f+1)])
        xs.append(w); ys.append(v[0])
    xs=np.array(xs); ys=np.array(ys)
    if len(xs)<50: out.append((pi,a,b,len(xs),np.nan,np.nan,np.nan)); continue
    b1=theil_sen(xs,ys)
    resid=ys-(np.median(ys)-b1*np.median(xs))-b1*xs
    mad=1.4826*np.median(np.abs(resid-np.median(resid)))
    out.append((pi,a,b,len(xs),b1/F_PANO*1000.0,mad,xs.std()))
    print(f"pair {a}->{b}: n={len(xs)} slope={b1:.3f}px/(rad/s) dt={b1/F_PANO*1e3:+.1f}ms residMAD={mad:.2f}px omega_sd={np.std(xs):.3f}rad/s ({np.std(xs)*57.3:.1f}deg/s)")
np.save('/tmp/probe/reg.npy',np.array(out,dtype=object),allow_pickle=True)
# closure: cycle sum with signs  (t_b - t_a)
def dt(pi):
    for r in out:
        if r[0]==pi: return r[4]
    return np.nan
s=[dt(0),dt(1),dt(2),dt(3)]  # (1,0),(0,3),(3,2),(2,1)
print("cycle sum ms:", np.nansum(s), " individual:", np.round(s,1))
