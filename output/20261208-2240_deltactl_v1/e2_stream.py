"""E2 (streaming): measure delta on dataset B while decoding frame by frame.
Also derives an angular-speed proxy omega from the same cam0 frame (band 1, 5-frame gap),
so memory stays ~1 frame/camera."""
import sys, os, json, time
sys.path.insert(0,'/tmp/dc920')
import numpy as np, cv2, dlib
from scipy.stats import spearmanr

B_DIR='/home/a1/hik-4/avm_pipeline/data/20261204-1730_motion_v1'
FACT='/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1'
STEP=6
DEG_PX=360.0/3072.0

maps={k:list(dlib.read_lut(f'{FACT}/camera_{k}/lut.bin'))[:2] for k in range(4)}
cams=[dlib.Cam(maps[k],None) for k in range(4)]
caps=[cv2.VideoCapture(f'{B_DIR}/cam{k}.mp4') for k in range(4)]
store={p:[[] for _ in dlib.GRID] for p in dlib.PAIRS}
perframe={p:[] for p in dlib.PAIRS}
meta=[]; prev=None; i=-1; t0=time.time(); n=0
while True:
    if not all(c.grab() for c in caps): break
    i+=1
    if i%STEP: continue
    fg={}
    okall=True
    for k in range(4):
        ok,f=caps[k].retrieve()
        if not ok: okall=False; break
        fg[k]=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    if not okall: break
    n+=1
    b,_=cams[0].render(1,fg[0]); b=b.astype(np.float32)
    om=0.0; resp=0.0
    if prev is not None:
        win=cv2.createHanningWindow((b.shape[1],b.shape[0]),cv2.CV_32F)
        (dxp,dyp),resp=cv2.phaseCorrelate(prev-prev.mean(),b-b.mean(),win)
        om=abs(dxp)*DEG_PX*(10.0/STEP)
    prev=b
    r=dlib.measure_frame(cams,fg)
    for pr,res in r.items():
        dd=[]
        for gi,v in enumerate(res):
            if v is None: continue
            store[pr][gi].append(v); dd.append(v[0])
        perframe[pr].append(float(np.median(dd)) if dd else np.nan)
    meta.append(dict(frame=i,omega=float(om),resp=float(resp)))
    if n%50==0: print(f'  n={n} t={time.time()-t0:.0f}s',flush=True)
for c in caps: c.release()
st=dlib.agg_patches(store)
dlib.summarise(st,'E2 B(all)')
om_arr=np.array([m['omega'] for m in meta])
print('omega n=%d p50/p90/max=%.1f/%.1f/%.1f static=%d fast=%d'%(len(om_arr),
      *np.percentile(om_arr,[50,90,100]),(om_arr<0.5).sum(),(om_arr>15).sum()))
split={}
for pr in dlib.PAIRS:
    v=np.array(perframe[pr])
    for gname,mask in [('all',np.ones_like(om_arr,bool)),('static',om_arr<0.5),('fast',om_arr>15.0)]:
        vv=v[mask&np.isfinite(v)]
        split.setdefault(gname,{})[str(pr)]=dict(n=int(len(vv)),
            dx_p50=float(np.median(vv)) if len(vv) else float('nan'),
            dx_abs_p50=float(np.median(np.abs(vv))) if len(vv) else float('nan'),
            dx_p95=float(np.percentile(np.abs(vv),95)) if len(vv) else float('nan'))
print('split:',{g:{k:(round(x['dx_p50'],1) if np.isfinite(x['dx_p50']) else None,x['n']) for k,x in d.items()} for g,d in split.items()})
corr={}
for pr in dlib.PAIRS:
    v=np.array(perframe[pr]); m=np.isfinite(v)&(om_arr>0.5)
    corr[str(pr)]=float(spearmanr(np.abs(v[m]),om_arr[m]).correlation) if m.sum()>10 else float('nan')
print('spearman(|dx|,omega):',corr)
# also split by |dx| median across pairs
json.dump({'stats':{str(k):v for k,v in st.items()},'split':split,'corr':corr,
           'perframe':{str(k):v for k,v in perframe.items()},'meta':meta,'step':STEP},
          open('/tmp/dc920/out/e2.json','w'),default=float)
print('json written')
print('done %.0fs'%(time.time()-t0))
