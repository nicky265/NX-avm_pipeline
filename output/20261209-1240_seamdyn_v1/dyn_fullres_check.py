import sys, json
sys.path.insert(0,'src')
import numpy as np, cv2
import metrics as M, seam_dyn as sd, geom
from weights import theta_fields_from_calib
from seam import solve_seam
from energy import ed_term
from common import PANORAMA_WIDTH as W, PANORAMA_HEIGHT as H
RUN='20261204-2200_alt1n16_v1'; CLIP='data/20261204-1730_motion_v1'; FOCAL=488.923985
W8,H8=W//8,H//8
run=M.load_run(RUN)
fields,_=theta_fields_from_calib(RUN,W,H)
base_w=[np.asarray(w,np.float32) for w in run.rawW]
base8=[cv2.resize((w>0).astype(np.uint8),(W8,H8),interpolation=cv2.INTER_AREA)>0 for w in base_w]
band8=[base8[a]|base8[b] for a,b in sd.CYCLIC_PAIRS]
bandfull=[cv2.resize(((base_w[a]>0)|(base_w[b]>0)).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0 for a,b in sd.CYCLIC_PAIRS]
maps=sd.load_maps_half(RUN,8)
map8=[(cv2.resize(mx,(W8,H8),interpolation=cv2.INTER_AREA),cv2.resize(my,(W8,H8),interpolation=cv2.INTER_AREA)) for mx,my in maps]
xeq=sd.geom_eq_to_cyclic(geom.seam_eq_locus_all([c['intr'] for c in geom.load_calib(RUN)],[c['extr'] for c in geom.load_calib(RUN)],W,H)[0])
gains=[]
for k in range(4):
    g=json.load(open(f'{RUN}/camera_{k}/gain.json')); gains.append(np.asarray([q for q in g['per_camera'] if q['camera']==k][0]['gain_bgr_linear'],np.float32))
edfull=ed_term(np.load('output/gain-builder/disparity_audit1840.npy'),target_shape=(H,W)).astype(np.float32)
ed8=cv2.resize(edfull,(W8,H8),interpolation=cv2.INTER_AREA)
def frames_of(fi):
    out=[]
    for c in range(4):
        cap=cv2.VideoCapture(f'{CLIP}/cam{c}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES,fi); ok,f=cap.read(); cap.release(); out.append(f)
    return out
def grays(frames):
    out=[]
    for c in range(4):
        sm=cv2.resize(frames[c],(230,230),interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append(sd.gray_bgr(M.apply_gain_bgr(sd.sample_panorama(sm,map8[c][0],map8[c][1],(H8,W8)),gains[c])))
    return out
def norm(term,band):
    v=term[band]; lo,hi=np.percentile(v,5),np.percentile(v,95)
    return np.zeros_like(term) if hi<=lo+1e-9 else np.clip((term-lo)/(hi-lo),0,1).astype(np.float32)
static_paths=np.load(f'{RUN}/seam_paths.npy')
def _hit(mfull,paths):
    hits=[]
    for k in range(4):
        rows=np.arange(paths.shape[0]); cols=np.clip(np.rint(paths[:,k]).astype(int),0,W-1)
        hits.append(float(mfull[k][rows,cols].mean()))
    return float(np.mean(hits))
res={}
for fi in (446,83):
    fr=frames_of(fi); g=grays(fr); gp=grays(frames_of(fi-1))
    E8=[];MSK=[]
    for p,(a,b) in enumerate(sd.CYCLIC_PAIRS):
        band=band8[p]
        ec=np.abs(g[a]-g[b]).astype(np.float32)
        gxa=cv2.Sobel(g[a],cv2.CV_32F,1,0,3); gya=cv2.Sobel(g[a],cv2.CV_32F,0,1,3)
        gxb=cv2.Sobel(g[b],cv2.CV_32F,1,0,3); gyb=cv2.Sobel(g[b],cv2.CV_32F,0,1,3)
        eg=((gxa-gxb)**2+(gya-gyb)**2).astype(np.float32)
        E8.append(0.4*norm(ec,band)+0.4*norm(eg,band)+0.2*norm(ed8,band))
        MSK.append(sd.object_mask(g[a],gp[a],band)|sd.object_mask(g[b],gp[b],band))
    Efull=[cv2.resize(E8[p]+1.0*MSK[p],(W,H),interpolation=cv2.INTER_CUBIC) for p in range(4)]
    pf,diag=solve_seam(Efull,bandfull,xeq,N=16,corridor=96,return_diag=True)
    mfull=[cv2.resize(MSK[p].astype(np.float32),(W,H),interpolation=cv2.INTER_NEAREST)>0.5 for p in range(4)]
    for name,paths in (('static',static_paths),('dynF',pf)):
        wl=base_w if name=='static' else sd.synth_weights_hard(base_w,paths,fields)
        layers,oks=M.render_layers(fr,run); MV=M.strict_map_valid(run)
        ctx=M.build_context(layers,oks,np.stack([np.asarray(x,np.float32) for x in wl],0),run.calibs,W,H,FOCAL,seam_paths=paths,map_valid=MV)
        m3=M.metric_M3_onpath(ctx); sc=sd.seam_content_metric(ctx.P,paths,mfull)
        res[f'{fi}_{name}']=dict(m3=m3,sc=sc,obj=_hit(mfull,paths))
        print(fi,name,'M3 p50/p95',round(m3['step_p50'],2),round(m3['step_p95'],2),'rows>30',m3['rows_gt30'],
              'SC.in_frac',round(sc['in_frac'],3),'SC.in.jump_p95',sc['in'].get('jump_p95'),'SC.out.jump_p95',sc['out'].get('jump_p95'),'objhit',round(res[f'{fi}_{name}']['obj'],3),flush=True)
json.dump(res,open('output/20261209-1240_seamdyn_v1/_fullres_res.json','w'),indent=1,default=float)
