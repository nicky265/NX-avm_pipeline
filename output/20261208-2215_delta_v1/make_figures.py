#!/usr/bin/env python3
import sys, csv, numpy as np, cv2
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src')
from lutio import read_lut, read_weight
from render import render
HERE='/home/a1/hik-4/avm_pipeline/output/20261208-2215_delta_v1'; P='20261208-2215_delta_v1_'
RUN='/tmp/calib920/run'; SRC='/home/a1/hik-4/output/20261208-221146'
XEQ=[1153,1922,2689,384]; BAND=170; SEAM=[(1,0),(0,3),(3,2),(2,1)]
W=[read_weight(f"{RUN}/camera_{k}/weight.bin") for k in range(4)]
MX=[];MY=[]
for k in range(4):
    mx,my,_,_=read_lut(f"{RUN}/camera_{k}/lut.bin"); MX.append(mx); MY.append(my)
bands=[(a,b,max(0,xc-BAND),min(3072,xc+BAND)) for (a,b),xc in zip(SEAM,XEQ)]
def band(fr,k,x0,x1):
    m=(W[k][:,x0:x1]>1e-3).astype(np.float32)
    bgr=render([fr[k]],[(MX[k][:,x0:x1],MY[k][:,x0:x1])],[m],dtype=np.float32)
    return cv2.cvtColor(bgr.astype(np.uint8),cv2.COLOR_BGR2GRAY)
rows=list(csv.DictReader(open(f'{HERE}/{P}delta_per_frame.csv')))
per={}
for r in rows:
    per.setdefault(r['pair'],[]).append((int(r['frame']),float(r['dx_px']),int(r['n_patches'])))
caps={k:cv2.VideoCapture(f"{SRC}/cam {k}.mp4") for k in range(4)}
def frames_at(fi):
    out={}
    for k in range(4):
        caps[k].set(cv2.CAP_PROP_POS_FRAMES,fi); out[k]=caps[k].read()[1]
    return out
# ---- worst-frame 1:1 strips (A/B overlay) ----
tiles=[]
for pi,(a,b) in enumerate(SEAM):
    v=[x for x in per[f'({a}, {b})'] if x[2]>=4 and not np.isnan(x[1])]
    worst=max(v,key=lambda x:abs(x[1])) if v else None
    if worst is None: continue
    fi=worst[0]; fr=frames_at(fi); x0,x1=bands[pi][2],bands[pi][3]
    A=band(fr,a,x0,x1); B=band(fr,b,x0,x1)
    gain=max(1.0, 60.0/max(A.mean(),B.mean(),1))
    rgb=np.dstack([np.clip(A*gain,0,255),np.clip(B*gain,0,255),np.zeros_like(A)]).astype(np.uint8)
    cv2.putText(rgb,f"pair {a}-{b} f{fi} dx={worst[1]:+.0f}",(4,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    tiles.append(rgb)
img=np.hstack(tiles)
cv2.imwrite(f'{HERE}/{P}worst_frames_1to1.png',img)
print("worst strip",img.shape)
# ---- before/after cut compensation on the largest static dx pair ----
pi=3; a,b=SEAM[pi]; x0,x1=bands[pi][2],bands[pi][3]
fi=250; fr=frames_at(fi); A=band(fr,a,x0,x1); B=band(fr,b,x0,x1)
# static estimate: median of per-frame medians
v=[x for x in per[f'({a}, {b})'] if x[2]>=3 and not np.isnan(x[1])]
dx0=float(np.median([x[1] for x in v]))
M=np.float32([[1,0,-dx0],[0,1,0]])
Bc=cv2.warpAffine(B,M,(B.shape[1],B.shape[0]),flags=cv2.INTER_LINEAR)
before=(0.5*A+0.5*B); after=(0.5*A+0.5*Bc)
g1=max(1.0,70.0/max(before.mean(),1)); g2=max(1.0,70.0/max(after.mean(),1))
bl=np.clip(before*g1,0,255).astype(np.uint8); al=np.clip(after*g2,0,255).astype(np.uint8)
cv2.putText(bl,f"BEFORE blend (dx={dx0:+.0f}px)",(6,22),cv2.FONT_HERSHEY_SIMPLEX,.55,255,1)
cv2.putText(al,f"AFTER static shift {dx0:+.0f}px",(6,22),cv2.FONT_HERSHEY_SIMPLEX,.55,255,1)
cv2.imwrite(f'{HERE}/{P}cut_before_after_1to1.png',np.hstack([bl,al]))
print("before/after dx0",dx0)
