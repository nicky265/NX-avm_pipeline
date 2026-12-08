import cv2,numpy as np,sys
sys.path.insert(0,'.'); import mr_analyze as M
m=np.load('20261208-1905_motionreal_v1_motion.npy')
sp={int(r[0]):float(np.hypot(r[1],r[2])) for r in m}
paths=M._paths(); ysc=[M.band_indices(paths,s) for s in range(4)]
cap=cv2.VideoCapture(M.VIDEO)
acc={}
for cls in ['static','mid','motion']:
    acc[cls]={'cs':np.zeros(3072),'cq':np.zeros(3072),'n':0,
              'bs':[np.zeros((440,128)) for _ in range(4)],'bq':[np.zeros((440,128)) for _ in range(4)],
              'sharp':[],'mean':[],'absdiff':[],'step':[[] for _ in range(4)]}
prev=None; rows=[]
for i in range(623):
    ok,f=cap.read()
    if not ok: break
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32)
    s=sp.get(i,0.0)
    cls='static' if s<0.5 else ('motion' if s>6 else 'mid')
    a=acc[cls]; a['n']+=1
    gg=g[160:600]
    a['cs']+=gg.mean(0); a['cq']+=(gg.astype(np.float64)**2).mean(0)
    lap=cv2.Laplacian(g,cv2.CV_32F,ksize=1)
    sh=float(np.abs(lap[160:600]).mean()); gm=float(g.mean())
    a['sharp'].append(sh); a['mean'].append(gm)
    if prev is not None: a['absdiff'].append(float(np.abs(g-prev).mean()))
    prev=g
    for si in range(4):
        ys,cols=ysc[si]; B=g[ys,cols]
        a['bs'][si]+=B; a['bq'][si]+=B.astype(np.float64)**2
        a['step'][si].append(float(B[:,:8].mean()-B[:,-8:].mean()))
    rows.append([i,s,sh,gm,lap.mean()])
np.savez('temporal_stats.npz',**{f'{c}_{k}':np.array(v) for c,v in acc.items() for k,val in []},_placeholder=0)
import pickle
out={}
for c,v in acc.items():
    out[c]={'n':v['n'],'cmean':v['cs']/v['n'],'cstd':np.sqrt(np.maximum(v['cq']/v['n']-(v['cs']/v['n'])**2,0)),
            'bmean':[b/v['n'] for b in v['bs']],'bstd':[np.sqrt(np.maximum(v['bq'][k]/v['n']-(v['bs'][k]/v['n'])**2,0)) for k in range(4)],
            'sharp':np.array(v['sharp']),'mean':np.array(v['mean']),'absdiff':np.array(v['absdiff']),
            'step':[np.array(x) for x in v['step']]}
pickle.dump(out,open('temporal_stats.pkl','wb'))
np.save('frames_sharp.npy',np.array(rows))
print({c:(v['n'],round(float(np.median(v['sharp'])),3)) for c,v in acc.items()})
