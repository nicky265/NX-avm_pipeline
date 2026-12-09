import sys, numpy as np
sys.path.insert(0,'src')
from common import SEAM_PAIRS
from geom import load_calib, seam_eq_locus_all, theta_field
from weights import softmax_weights, theta_fields_from_calib
RUN='20261204-2200_alt1n16_v1'
recs=load_calib(RUN)
print('SEAM_PAIRS',SEAM_PAIRS)
xeq,tilt=seam_eq_locus_all([r['intr'] for r in recs],[r['extr'] for r in recs],3072,768)
print('xeq mid', np.round(xeq[384],1))
print('xeq top', np.round(xeq[0],1))
print('xeq bot', np.round(xeq[-1],1))
sp=np.load(RUN+'/seam_paths.npy')
print('npy med', np.round(np.nanmedian(sp,axis=0),1))
print('npy top', np.round(sp[0],1), 'npy bot', np.round(sp[-1],1))
fields,recs2=theta_fields_from_calib(RUN,3072,768)
base,st=softmax_weights(fields,ramp_deg=8.0)
# for each pair find columns where both >=0.05 and compute centroid
for i,(a,b) in enumerate(SEAM_PAIRS):
    band=(base[a]>=0.05)&(base[b]>=0.05)
    cols=np.where(band.any(axis=0))[0]
    print('pair',a,b,'band cols',cols.min(),cols.max(),'n',len(cols))
w=np.stack([np.load(RUN+f'/camera_{k}/weight.bin'.replace('.bin','.bin')) if False else None for k in range(4)]) if False else None
