import sys, numpy as np
sys.path.insert(0,'src')
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H, CAMERA_COUNT
from weights import theta_fields_from_calib, softmax_weights
from metrics import read_weight
RUN='20261204-2200_alt1n16_v1'
CYCLIC=((0,3),(3,2),(2,1),(1,0))
fields,_=theta_fields_from_calib(RUN,W,H)
base,_=softmax_weights(fields,ramp_deg=8.0)
paths=np.load(RUN+'/seam_paths.npy')
valid=[b>0 for b in base]
bs=np.stack(base); vc=np.stack(valid).sum(0)
res=np.zeros_like(bs)
tot=bs.sum(0); np.divide(bs,tot,out=res,where=tot>1e-12)
theta=np.stack([np.where(valid[k],fields[k],np.inf) for k in range(4)])
chosen=np.argmin(theta,axis=0)
for c in range(4):
    sel=(vc==1)&valid[c]; res[:,sel]=0; res[c][sel]=1.0
many=vc>=3
for c in range(4):
    sel=many&(chosen==c); res[:,sel]=0; res[c][sel]=1.0
cols=np.arange(W,dtype=np.float32)
two=vc==2
for p,(a,b) in enumerate(CYCLIC):
    pv=valid[a]&valid[b]&two
    # hard select by min theta first
    sel_a=pv&(chosen==a); sel_b=pv&(chosen==b)
    res[:,sel_a]=0; res[a][sel_a]=1.0
    res[:,sel_b]=0; res[b][sel_b]=1.0
    for r in np.flatnonzero(pv.any(axis=1)):
        xs=float(paths[r,p])
        if not np.isfinite(xs): continue
        left=xs-8.0; right=xs+8.0
        inside=pv[r]&(cols>=left)&(cols<=right)
        if not inside.any(): continue
        t=np.clip((cols[inside]-left)/16.0,0,1)
        res[a][r,inside]=1-t; res[b][r,inside]=t
for k in range(4):
    d=np.abs(res[k]-read_weight(RUN+f'/camera_{k}/weight.bin')[2])
    print('cam',k,'maxdiff',float(d.max()),'frac>1e-5',float((d>1e-5).mean()))

d=np.abs(res[0]-read_weight(RUN+'/camera_0/weight.bin')[2])
ys,xs=np.nonzero(d>1e-5)
import collections
print('rows hist', np.histogram(ys,bins=[0,50,200,400,550,700,768])[0])
print('sample', list(zip(ys[:10],xs[:10])))
for (r,c) in list(zip(ys,xs))[:6]:
    print('r,c',r,c,'res',res[:,r,c],'deliv',[read_weight(RUN+f'/camera_{k}/weight.bin')[2][r,c] for k in range(4)],'theta',fields[:,r,c],'vc',vc[r,c],'chosen',chosen[r,c])
