#!/usr/bin/env python3
"""Measure adjacent-camera seam misalignment (dx,dy) per frame on the 920-domain
calibration, then separate static (parallax/geometry) from rotation-locked (skew).
Reads /home/a1/hik-4/output/20261208-221146/cam {0..3}.mp4 and the LUT in
/tmp/calib920/run.  Writes per-frame csv + per-patch npz into this directory."""
import sys, os, csv, time, numpy as np, cv2
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src')
from lutio import read_lut, read_weight
from render import render
from common import SEAM_PAIRS

RUN='/tmp/calib920/run'; SRC='/home/a1/hik-4/output/20261208-221146'
XEQ=[1153,1922,2689,384]; BAND=170
W=[read_weight(f"{RUN}/camera_{k}/weight.bin") for k in range(4)]
MX=[];MY=[]
for k in range(4):
    mx,my,_,_=read_lut(f"{RUN}/camera_{k}/lut.bin"); MX.append(mx); MY.append(my)
bands=[(a,b,max(0,xc-BAND),min(3072,xc+BAND)) for (a,b),xc in zip(SEAM_PAIRS,XEQ)]

PS, STRIDE, RAD = 56, 76, 56
MIN_STD, MIN_NCC = 10.0, 0.5
GRID=[(x,y) for y in range(0,768-PS+1,STRIDE) for x in range(0,340-PS+1,STRIDE)]

def band_img(frame,k,x0,x1):
    m=(W[k][:,x0:x1]>1e-3).astype(np.float32)
    bgr=render([frame],[(MX[k][:,x0:x1],MY[k][:,x0:x1])],[m],dtype=np.float32)
    g=cv2.cvtColor(bgr.astype(np.uint8),cv2.COLOR_BGR2GRAY)
    return g, (m>0.5)

def match_pair(A8,B8,va,vb):
    out=[]
    for (x,y) in GRID:
        p=A8[y:y+PS,x:x+PS]
        if p.std()<MIN_STD: out.append(None); continue
        x0=max(0,x-RAD); x1=min(340,x+PS+RAD); y0=max(0,y-RAD); y1=min(768,y+PS+RAD)
        if (x1-x0)<PS or (y1-y0)<PS: out.append(None); continue
        r=cv2.matchTemplate(B8[y0:y1,x0:x1],p,cv2.TM_CCOEFF_NORMED)
        _,mv,_,ml=cv2.minMaxLoc(r)
        if mv<MIN_NCC: out.append(None); continue
        out.append((ml[0]+x0+PS/2, ml[1]+y0+PS/2, float(mv)))
    return out

def main():
    caps=[cv2.VideoCapture(f"{SRC}/cam {k}.mp4") for k in range(4)]
    n=min(int(caps[k].get(cv2.CAP_PROP_FRAME_COUNT)) for k in range(4))
    # per pair: per patch list of dx
    store=[[[] for _ in GRID] for _ in range(4)]
    rows=[]; t0=time.time()
    for fi in range(n):
        fr=[caps[k].read()[1] for k in range(4)]
        if any(f is None for f in fr): break
        for pi,(a,b,x0,x1) in enumerate(bands):
            A,va=band_img(fr[a],a,x0,x1); B,vb=band_img(fr[b],b,x0,x1)
            res=match_pair(A,B,va,vb)
            dx=[];dy=[];ncc=[]
            for gi,q in enumerate(res):
                if q is None: continue
                xb,yb,mv=q; gx,gy=GRID[gi]
                ddx=xb-(gx+PS/2); ddy=yb-(gy+PS/2)
                dx.append(ddx); dy.append(ddy); ncc.append(mv)
                store[pi][gi].append((fi,ddx,ddy,mv))
            rows.append((pi,fi,
                         float(np.median(dx)) if dx else float('nan'),
                         float(np.median(dy)) if dy else float('nan'),
                         len(dx)/len(GRID), len(dx),
                         float(np.percentile(dx,10)) if dx else float('nan'),
                         float(np.percentile(dx,90)) if dx else float('nan')))
        if fi%100==0: print("frame",fi,"t=%.0fs"%(time.time()-t0),flush=True)
    for c in caps: c.release()
    with open(f"{HERE}/20261208-2215_delta_v1_delta_per_frame.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["pair","frame","dx_px","dy_px","valid_frac","n_patches","dx_p10","dx_p90"])
        for r in rows: w.writerow([SEAM_PAIRS[r[0]],r[1]]+[("%.3f"%v if isinstance(v,float) else v) for v in r[2:]])
    np.save(f"{HERE}/_patches.npy", np.array(store,dtype=object), allow_pickle=True)
    print("done",n,"frames",time.time()-t0)
main()
