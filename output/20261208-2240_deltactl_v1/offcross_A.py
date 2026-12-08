"""Control: sweep the SAME source-offset on dataset A, whose true ROI offset is exactly 0.
If a source offset also drags A's |dx| down to single digits, then an offset sweep finds
content artefacts, not the true ROI."""
import sys, json; sys.path.insert(0,'/tmp/dc920')
import numpy as np, cv2, dlib
A={k: cv2.cvtColor(cv2.imread(f'/home/a1/hik-4/hik-quad_gpu/data/audit-1840/cam{k}.png'),cv2.COLOR_BGR2GRAY) for k in range(4)}
maps={k:list(dlib.read_lut(f'/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1/camera_{k}/lut.bin'))[:2] for k in range(4)}
def cams(dx):
    return [dlib.Cam((maps[k][0]-dx, maps[k][1]), None) for k in range(4)]
res={}
for dx in (0, 77, 154, 231, 308, 385, 462):
    c=cams(float(dx))
    store={p:[[] for _ in dlib.GRID] for p in dlib.PAIRS}
    for pr,rr in dlib.measure_frame(c,A).items():
        for gi,v in enumerate(rr):
            if v is not None: store[pr][gi].append(v)
    st=dlib.agg_patches(store)
    cov=float(np.mean([c[0].bands[i][4].mean() for i in range(4)]))
    d={str(p):dict(npat=st[p]['n_patches'],dx_p50=round(st[p]['dx_p50'],1)) for p in dlib.PAIRS}
    valid=[abs(st[p]['dx_p50']) for p in dlib.PAIRS if st[p]['n_patches']>=3]
    res[int(dx)]=dict(cov=round(cov,2),pairs=d,median_abs_p50=round(float(np.median(valid)),1) if valid else None,npairs=len(valid))
    print(dx, res[int(dx)], flush=True)
json.dump(res,open('/tmp/dc920/out/offcross_A.json','w'),indent=1)
