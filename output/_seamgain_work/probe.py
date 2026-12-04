import sys, time, json
from pathlib import Path
sys.path.insert(0, '/home/a1/hik-4/avm_pipeline/src')
import numpy as np, cv2
from render import render
from lutio import read_lut, read_weight
from geom import load_calib, seam_eq_locus_all
W,H=3072,768
CALIB=Path('/home/a1/hik-4/Calibration/2027-12-4_1_1840')
GEOM=Path('/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1')
AUDIT=Path('/home/a1/hik-4/hik-quad_gpu/data/audit-1840')
frames=[cv2.imread(str(AUDIT/f'cam{c}.png'),cv2.IMREAD_COLOR) for c in range(4)]
maps=[read_lut(str(GEOM/f'camera_{c}/lut.bin'))[:2] for c in range(4)]
weights=[read_weight(str(GEOM/f'camera_{c}/weight.bin')) for c in range(4)]
gains=json.load(open('/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1/gain.json'))
t=time.time()
onehot=[(m[0]>=0).astype(np.float32) for m in maps]
pc=[render(frames,maps,[(onehot[k] if k==c else np.zeros_like(onehot[k])) for k in range(4)],gains=gains) for c in range(4)]
print('per-camera gain render',round(time.time()-t,2),'s')
t=time.time()
p8=render(frames,maps,weights)
print('ramp8 nogain',round(time.time()-t,2))
t=time.time()
p8g=render(frames,maps,weights,gains=gains)
print('ramp8 gain',round(time.time()-t,2))
gray=[cv2.cvtColor(p,cv2.COLOR_BGR2GRAY).astype(np.float32) for p in pc]
for c in range(4):
    print(c,'gray mean',float(gray[c][gray[c]>0].mean()),'sat>250',float((gray[c]>=250).mean()))
np.save('probe_pc.npy',np.stack(pc))
