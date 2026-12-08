import cv2,numpy as np
cap=cv2.VideoCapture('/home/a1/hik-4/output/pano-20261207-222727.mp4')
m=np.load('20261208-1905_motionreal_v1_motion.npy')
sp={int(r[0]):float(np.hypot(r[1],r[2])) for r in m}
frames=sorted(sp)
prof=[]
for i in frames[::2]:
    cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,f=cap.read()
    if not ok: break
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32)[160:600]
    gx=np.abs(np.diff(g,axis=1))
    lm=(gx[:,1:-1]>gx[:,:-2])&(gx[:,1:-1]>gx[:,2:])
    # excess over row-local median structure: value where local max, 0 elsewhere
    s=np.where(lm,gx[:,1:-1],0.0)
    # normalize by row contrast so dark rows don't dominate
    rc=gx.mean(axis=1,keepdims=True)+1.0
    prof.append((s/rc).mean(axis=0))
    if len(prof)%100==0: print('f',i,flush=True)
P=np.array(prof)  # (N, 3071)
spd=np.array([sp[frames[::2][k]] for k in range(len(P))])
C=np.zeros(P.shape[1]); C[:]=P.mean(axis=0)
st=C.copy()
import scipy.ndimage as ndi
base=ndi.median_filter(C,201)
D=C-base
np.savez('_probe/cut.npz',C=C,D=D,spd=spd,P=P)
mo=spd>6; st_=spd<0.5
Cm=np.zeros(P.shape[1]);Cm[:]=P[mo].mean(axis=0)
Cs=np.zeros(P.shape[1]);Cs[:]=P[st_].mean(axis=0)
diff=Cm-Cs
print('n motion',mo.sum(),'static',st_.sum())
print('diff p50',round(float(np.median(diff)),5),'p99',round(float(np.percentile(diff,99)),5),'max',round(float(diff.max()),5))
d=diff.copy()
for _ in range(8):
    j=int(d.argmax()); print('peak x',j,'diff',round(float(diff[j]),4),'z',round(float((diff[j]-np.median(diff))/(np.median(np.abs(diff-np.median(diff)))+1e-9)),1)); d[max(0,j-150):j+150]=-9
for name,cs in [('prior',[461,1171,1968,2711]),('detect',[496,1250,2055,2711])]:
    print(name,[(c,round(float(diff[max(0,c-60):c+60].max()),4)) for c in cs])
