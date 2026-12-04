import sys as _s
import sys, os, json, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics, math
from stage import *
import sys as _s; run=metrics.load_run(_s.argv[1])
fs=metrics.load_frames(_s.argv[2])
layers,oks=metrics.render_layers(fs.frames,run)
ctx=metrics.build_context(layers,oks,run.rawW,run.calibs,run.W,run.H,run.W/(2*math.pi))
import math
W,H=ctx.W,ctx.H
Ylay=[np.stack([0.114*l[...,0]+0.587*l[...,1]+0.299*l[...,2] for l in layers])[k] for k in range(4)]
# luma of layers: layers are BGR float
def Y(bgr): return 0.114*bgr[...,0]+0.587*bgr[...,1]+0.299*bgr[...,2]
Yl=[Y(l) for l in layers]
P=ctx.P; Yp=Y(P)
rel=metrics.reliable(P); ok=ctx.ok_any
res={}
for p,(a,b) in enumerate(ctx.seams.pairs):
    xeq=ctx.seams.xeq[:,p]; half=ctx.half_band[:,p]
    rows=[]
    for r in range(H):
        xs=xeq[r]
        if not np.isfinite(xs): continue
        xc=int(round(float(xs)))%W
        hb=half[r]
        if not np.isfinite(hb): continue
        k=max(24,int(math.floor(float(hb)-12.0)))
        Lc=np.arange(xc-k-8,xc-k+8)%W; Rc=np.arange(xc+k-8,xc+k+8)%W
        def wm(Y):
            yl=Y[r,Lc]; yr=Y[r,Rc]; ml=rel[r,Lc]&ok[r,Lc]; mr=rel[r,Rc]&ok[r,Rc]
            if ml.sum()<8 or mr.sum()<8: return None
            return float(yl[ml].mean()), float(yr[mr].mean())
        mp=wm(Yp)
        if mp is None: continue
        ml_=mp[0]; mr_=mp[1]
        if ml_+mr_<1: continue
        step=100*(mr_-ml_)/(0.5*(ml_+mr_))
        ma=wm(Yl[a]); mb=wm(Yl[b])
        if ma is None or mb is None: continue
        rows.append(dict(step=step,La=ma[0],Ra=ma[1],Lb=mb[0],Rb=mb[1],k=k,
                         ratioL=mb[0]/ma[0], ratioR=mb[1]/ma[1],
                         scene_a=100*(ma[1]-ma[0])/(0.5*(ma[0]+ma[1])),
                         scene_b=100*(mb[1]-mb[0])/(0.5*(mb[0]+mb[1]))))
    if not rows: print('pair',a,b,'no rows'); continue
    d={k2:np.array([r[k2] for r in rows],dtype=np.float64) for k2 in rows[0]}
    print(f'seam {a},{b}: rows={len(rows)} k={int(np.median(d["k"]))}')
    print(f'  M3b step (fused) median {np.median(d["step"]):+.2f}%  |step| {np.median(np.abs(d["step"])):.2f}%')
    print(f'  layer ratio b/a in L window: median {np.median(d["ratioL"]):.3f} (p10 {np.percentile(d["ratioL"],10):.3f} p90 {np.percentile(d["ratioL"],90):.3f})')
    print(f'  layer ratio b/a in R window: median {np.median(d["ratioR"]):.3f} (p10 {np.percentile(d["ratioR"],10):.3f} p90 {np.percentile(d["ratioR"],90):.3f})')
    print(f'  intrinsic scene step via cam a: median {np.median(d["scene_a"]):+.2f}%  via cam b: {np.median(d["scene_b"]):+.2f}%')
