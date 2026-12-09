import sys, numpy as np
sys.path.insert(0,'src')
from common import SEAM_PAIRS, PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H
from geom import load_calib
from weights import softmax_weights, theta_fields_from_calib
from seam import weights_from_seam
from metrics import read_weight
RUN='20261204-2200_alt1n16_v1'
fields,recs=theta_fields_from_calib(RUN,W,H)
base,st=softmax_weights(fields,ramp_deg=8.0)
paths=np.load(RUN+'/seam_paths.npy')
perm=[3,0,1,2]
for name,p in [('raw',paths),('perm',paths[:,perm])]:
    ww,diag=weights_from_seam(base,p,N=16,valid=[b>0 for b in base],theta_fields=fields,return_diag=True)
    d=[np.max(np.abs(ww[k]-read_weight(RUN+f'/camera_{k}/weight.bin')[2])) for k in range(4)]
    print(name, 'maxdiff', [round(float(x),6) for x in d], diag['seam_rows'], diag['missing_path_rows'])
print('base sum', st.get('sum_max'), st.get('sum_min'))
