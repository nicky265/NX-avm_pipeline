import cv2,numpy as np,sys
sys.path.insert(0,'.'); import mr_analyze as M
paths=M._paths(); ysc=[M.band_indices(paths,s) for s in range(4)]
cap=cv2.VideoCapture(M.VIDEO); maxdx=40
prof=np.full((623,4,maxdx+1),np.nan,np.float32)
raw=[]
for i in range(623):
    ok,f=cap.read()
    if not ok: break
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32)
    for s in range(4):
        ys,cols=ysc[s]; B=g[ys,cols]
        Bx=B-cv2.blur(B,(31,1))
        gx=np.abs(np.diff(Bx,axis=1)); thr=np.percentile(gx,75)
        mask=np.zeros_like(B); mask[:,1:]=(gx>thr); mask[:,0]=mask[:,1]
        if mask.sum()<500 or Bx.std()<3: continue
        pr=M.shift_profile(Bx,mask,maxdx)
        prof[i,s]=pr/ (np.abs(Bx[mask>0]).mean()+1e-6)
    if i%150==0: print('f',i,flush=True)
np.save('_probe/prof.npy',prof)
print('done',prof.shape)
