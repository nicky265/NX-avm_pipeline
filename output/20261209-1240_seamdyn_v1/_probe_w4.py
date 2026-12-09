import sys, numpy as np
sys.path.insert(0,'src')
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H
from weights import theta_fields_from_calib, softmax_weights
from metrics import read_weight
RUN='20261204-2200_alt1n16_v1'
CYCLIC=((0,3),(3,2),(2,1),(1,0))
fields,_=theta_fields_from_calib(RUN,W,H)
base,_=softmax_weights(fields,ramp_deg=8.0)
paths=np.load(RUN+'/seam_paths.npy')
valid=[b>0 for b in base]; bs=np.stack(base); vc=np.stack(valid).sum(0)
res=np.zeros_like(bs); tot=bs.sum(0); np.divide(bs,tot,out=res,where=tot>1e-12)
th=np.stack([np.where(valid[k],fields[k],np.inf) for k in range(4)]); chosen=np.argmin(th,axis=0)
for c in range(4):
    s=(vc==1)&valid[c]; res[:,s]=0; res[c][s]=1
for c in range(4):
    s=(vc>=3)&(chosen==c); res[:,s]=0; res[c][s]=1
cols=np.arange(W,dtype=np.float32)
two=vc==2
for p,(a,b) in enumerate(CYCLIC):
    pv=valid[a]&valid[b]&two
    for r in np.flatnonzero(pv.any(axis=1)):
        xs=float(paths[r,p])
        if not np.isfinite(xs): continue
        row=pv[r]
        left=xs-8.0; right=xs+8.0
        lsel=row&(cols<=left); rsel=row&(cols>right)
        res[:,r,lsel]=0; res[a][r,lsel]=1
        res[:,r,rsel]=0; res[b][r,rsel]=1
        ins=row&(cols>left)&(cols<=right)
        if ins.any():
            t=np.clip((cols[ins]-left)/16.0,0,1)
            res[a][r,ins]=1-t; res[b][r,ins]=t
for k in range(4):
    d=np.abs(res[k]-read_weight(RUN+f'/camera_{k}/weight.bin')[2])
    print('cam',k,'maxdiff',float(d.max()),'frac>1e-5',float((d>1e-5).mean()))

d=np.abs(res[2]-read_weight(RUN+'/camera_2/weight.bin')[2])
ys,xs=np.nonzero(d>1e-5); print('n',len(ys),'rows',np.unique(ys)[:10],'cols',np.unique(xs)[:10], np.unique(xs).size)
for r,c in list(zip(ys,xs))[:5]:
    print(r,c,'res',np.round(res[:,r,c],3),'deliv',[round(float(read_weight(RUN+f'/camera_{k}/weight.bin')[2][r,c]),3) for k in range(4)],'vc',vc[r,c])
