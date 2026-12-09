import sys, numpy as np
sys.path.insert(0,'src')
from common import SEAM_PAIRS, PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H
from weights import softmax_weights, theta_fields_from_calib
from seam import weights_from_seam
from metrics import read_weight
RUN='20261204-2200_alt1n16_v1'
fields,recs=theta_fields_from_calib(RUN,W,H)
base,st=softmax_weights(fields,ramp_deg=8.0)
paths=np.load(RUN+'/seam_paths.npy')
deliv=[read_weight(RUN+f'/camera_{k}/weight.bin')[2] for k in range(4)]
ww=weights_from_seam(base,paths[:, [3,0,1,2]],N=16,valid=[b>0 for b in base],theta_fields=fields)
for k in range(4):
    d=np.abs(ww[k]-deliv[k]); print('cam',k,'frac>1e-3',float((d>1e-3).mean()),'deliv uniq',np.unique(deliv[k])[:8])
    m=d>1e-3
    if m.any():
        ys,xs=np.nonzero(m); print('   diff bbox rows',ys.min(),ys.max(),'cols',xs.min(),xs.max(),'n',m.sum())
# check sum and support
print('deliv sum range', min(d.min() for d in [deliv[k].sum(axis=0) for k in range(4)]), max(d.max() for d in [deliv[k].sum(axis=0) for k in range(4)]))
print('deliv zero frac', [float((deliv[k]==0).mean()) for k in range(4)])
