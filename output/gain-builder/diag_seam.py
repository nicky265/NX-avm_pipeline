import sys, os, math, json, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics
from stage import *
def Y(bgr): return 0.114*bgr[...,0]+0.587*bgr[...,1]+0.299*bgr[...,2]
def run(setname, frames_dir, gain=None, label=''):
    run=metrics.load_run(GEOM); run.gain=np.asarray(gain,np.float32) if gain is not None else run.gain
    fs=metrics.load_frames(frames_dir)
    layers,oks=metrics.render_layers(fs.frames,run)
    ctx=metrics.build_context(layers,oks,run.rawW,run.calibs,run.W,run.H,run.W/(2*math.pi))
    W,H=ctx.W,ctx.H; Yp=Y(ctx.P); rel=metrics.reliable(ctx.P); ok=ctx.ok_any
    print('==',setname,label)
    for p,(a,b) in enumerate(ctx.seams.pairs):
        xeq=ctx.seams.xeq[:,p]; half=ctx.half_band[:,p]
        out=[]
        for r in range(H):
            xs=xeq[r]
            if not np.isfinite(xs): continue
            xc=int(round(float(xs)))%W
            # immediate neighbours +-6 px (pure seam step)
            Lc=np.arange(xc-14,xc-2)%W; Rc=np.arange(xc+2,xc+14)%W
            yl=Yp[r,Lc]; yr=Yp[r,Rc]; ml=rel[r,Lc]&ok[r,Lc]; mr=rel[r,Rc]&ok[r,Rc]
            if ml.sum()<8 or mr.sum()<8: continue
            m=(yl[ml].mean()+yr[mr].mean())/2
            if m<1: continue
            out.append(100*(yr[mr].mean()-yl[ml].mean())/(0.5*(yl[ml].mean()+yr[mr].mean())))
        out=np.array(out)
        print(f'  seam {a},{b}: rows={len(out)} signed step near seam median {np.median(out):+.2f}% |x| {np.median(np.abs(out)):.2f}%')
    return ctx,layers
# gain convention test with explicit layers: seam(1,0)
base=np.array([[1.,1.,1.]]*4)
resp=np.array([[1.0288,1.0288,1.0288],[1.1813]*3,[0.9654]*3,[0.972]*3])
inv=np.array([[0.9717]*3,[0.8462]*3,[1.0354]*3,[1.0283]*3])
for tag,g in (('none',None),('resp',resp),('inv',inv),('inv_only_cam1',None)):
    if tag=='inv_only_cam1':
        g=np.array([[1.,1.,1.]]*4); g[1]=[0.86,0.86,0.86]
    run('fullres',FULLRES,g,tag)
