"""Parallax signature test: within each seam pair, is |dx| larger for patches low in the
image (near ground) than high (horizon)?  A global domain offset would be row-independent."""
import sys, json, numpy as np, cv2
sys.path.insert(0,'/tmp/dc920'); import dlib
from scipy.stats import spearmanr

ROWS=[]; r=0
while r+dlib.PS<=768: ROWS.append(r+dlib.PS//2); r+=dlib.STRIDE

def med_by_patch(cams, imgs):
    store={p:[[] for _ in dlib.GRID] for p in dlib.PAIRS}
    for pr,res in dlib.measure_frame(cams,imgs).items():
        for gi,v in enumerate(res):
            if v is not None: store[pr][gi].append(v)
    return {pr:[float(np.median(np.array(s)[:,0])) if s else None for s in store[pr]] for pr in store}

def report(tag, cams, imgs):
    med=med_by_patch(cams,imgs); out={}
    for pr in dlib.PAIRS:
        xs=[];vs=[]
        for bi,v in enumerate(med[pr]):
            if v is None: continue
            _,row_i=divmod(bi,len(ROWS)); xs.append(abs(v)); vs.append(ROWS[row_i])
        if len(xs)>=6:
            rho,p=spearmanr(vs,xs)
            top=[a for a,b in zip(xs,vs) if b<=384]; bot=[a for a,b in zip(xs,vs) if b>384]
            out[str(pr)]={'n':len(xs),'rho_row_vs_absdx':round(float(rho),3),'p':round(float(p),4),
                          'absdx_upper_half':round(float(np.median(top)),1) if top else None,
                          'absdx_lower_half':round(float(np.median(bot)),1) if bot else None}
    print(tag, json.dumps(out))
    return out

A={k: cv2.cvtColor(cv2.imread(f'/home/a1/hik-4/hik-quad_gpu/data/audit-1840/cam{k}.png'),cv2.COLOR_BGR2GRAY) for k in range(4)}
c1840=dlib.load_cams_from_run('/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1')
res={'A':report('A_1840',c1840,A)}

def frame_at(path,n):
    cap=cv2.VideoCapture(path)
    for _ in range(n): cap.grab()
    ok,f=cap.read(); cap.release()
    return cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
C={k:frame_at(f'/home/a1/hik-4/output/20261208-221146/cam {k}.mp4',250) for k in range(4)}
c920=[dlib.Cam((c.mx*0.5,c.my*0.5)) for c in c1840]
res['C_b']=report('C_hypothesis_b',c920,C)
json.dump(res,open('/tmp/dc920/out/row_test.json','w'),indent=1)
