import sys, numpy as np, cv2, time
P="/home/a1/hik-4/output/20261208-221146/pano-20261208-221146.mp4"
c=cv2.VideoCapture(P)
prev=None; rows=[]
t0=time.time(); i=-1
win=None
while True:
    ok,f=c.read()
    if not ok: break
    i+=1
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    g=cv2.resize(g,(1536,384),interpolation=cv2.INTER_AREA).astype(np.float32)
    if prev is not None:
        A=prev-prev.mean(); B=g-g.mean()
        if win is None: win=cv2.createHanningWindow((1536,384),cv2.CV_32F)
        (dx,dy),resp=cv2.phaseCorrelate(A,B,win)
        rows.append((i,dx*2,dy*2,resp))
    prev=g
c.release()
print("frames",i+1,"time",round(time.time()-t0,1))
o=np.array(rows)
np.save("/tmp/probe/omega_raw.npy", o)
d=o[:,1]
print("dx(px/frame,full res) p10/p50/p90", np.percentile(d,[10,50,90]).round(2))
print("resp p10/p50/p90", np.percentile(o[:,3],[10,50,90]).round(3))
print("deg/s p10/p50/p90", np.percentile(d*10/(3072/(2*np.pi)),[10,50,90]).round(1))
print(o[:5].round(2), o[-3:].round(2))
