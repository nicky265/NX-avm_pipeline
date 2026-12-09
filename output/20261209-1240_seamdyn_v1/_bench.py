import sys, time, numpy as np, cv2
sys.path.insert(0,'src')
import seam_dyn as sd
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H
import geom
from metrics import read_weight
RUN='20261204-2200_alt1n16_v1'
SRC='data/20261204-1730_motion_v1'
t0=time.time()
maps=sd.load_maps_half(RUN,8)
caps=[cv2.VideoCapture(f'{SRC}/cam{k}.mp4') for k in range(4)]
frames=[]
for k in range(4):
    ok,f=caps[k].read(); assert ok; frames.append(cv2.resize(f,(230,230),interpolation=cv2.INTER_AREA).astype(np.float32))
t1=time.time()
lyr=[sd.sample_panorama(frames[k],maps[k][0],maps[k][1],(96,384)) for k in range(4)]
gy=[sd.gray_bgr(l) for l in lyr]
t2=time.time()
ed=np.load('output/gain-builder/disparity_audit1840.npy')
from energy import ed_term
edf=ed_term(ed,threshold=2.0,sigma_d=24.0,target_shape=(H,W))
ed8=cv2.resize(edf,(384,96),interpolation=cv2.INTER_AREA)
t3=time.time()
cal=geom.load_calib(RUN)
xeq=sd.geom_eq_to_cyclic(geom.seam_eq_locus_all([c['intr'] for c in cal],[c['extr'] for c in cal],W,H)[0])
t4=time.time()
base=[read_weight(RUN+f'/camera_{k}/weight.bin')[2]>0 for k in range(4)]
ENS=[]
for p,(a,b) in enumerate(sd.CYCLIC_PAIRS):
    band=base[a]|base[b]
    en=sd.energy_at_scale(gy[a],gy[b],ed8,None,0.0)
    E=sd.upsample_field(en['E'],(H,W))
    ENS.append(E)
band=base[0]|base[1]
paths=sd.solve_paths(ENS,base[0]|base[1]|base[2]|base[3],xeq,prev=None,max_step=4.0)
t5=time.time()
print('solve4 time',round(t5-t4,3))
print('setup',round(t1-t0,3),'pano',round(t2-t1,3),'ed',round(t3-t2,3),'xeq',round(t4-t3,3),'dp',round(t5-t4,3))
np.save('/tmp/xeq.npy',xeq)
print('xeq med',np.median(xeq,axis=0))
