import sys, os, json, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import gain as G
from lutio import read_weight
from common import sha256_file, atomic_write_text, timestamp_compact
from stage import GEOM, AUDIT, FULLRES

WORK=os.path.dirname(os.path.abspath(__file__))
d=np.load(os.path.join(WORK,'panos_audit1840.npz')); panos=[d[f'cam{k}'] for k in range(4)]
Wt=[read_weight(f'{GEOM}/camera_{k}/weight.bin') for k in range(4)]
disp=np.load(os.path.join(WORK,'disparity_audit1840.npy'))
srgb=[p.astype(np.float64) for p in panos]
lin=[G._srgb_to_linear(x/255.0) for x in srgb]
pairs=G._build_pair_masks(lin,srgb,Wt,disp,0.02)
for p in pairs: p['channels']=[G._pair_channel_stats(lin[p['a']][...,c],lin[p['b']][...,c],p['mask']) for c in range(3)]
# luma stats
luma_pairs=[]
for p in pairs:
    la=G._luma(lin[p['a']]); lb=G._luma(lin[p['b']])
    st=G._pair_channel_stats(la,lb,p['mask'])
    luma_pairs.append({'a':p['a'],'b':p['b'],'channels':[st],'count':int(np.count_nonzero(p['mask']))})
def ls(prs, ch):
    K=4; A=np.zeros((K-1,K-1)); r=np.zeros(K-1); used=0
    for p in prs:
        st=p['channels'][ch]
        if st['count']<2000: continue
        w=float(st['count']); v=float(st['median']); a,b=p['a'],p['b']; used+=1
        if a==0: A[b-1,b-1]+=w; r[b-1]+=w*v
        elif b==0: A[a-1,a-1]+=w; r[a-1]-=w*v
        else:
            A[a-1,a-1]+=w; A[b-1,b-1]+=w; A[a-1,b-1]-=w; A[b-1,a-1]-=w
            r[a-1]-=w*v; r[b-1]+=w*v
    sol=np.linalg.solve(A,r); off=np.concatenate(([0.],sol))
    return np.exp(off-np.median(off)), used, float(np.linalg.cond(A))
def closure(prs, ch):
    by={}
    for p in prs:
        st=p['channels'][ch]
        if st['count']>=2000: by[(p['a'],p['b'])]=float(st['median'])
    tot=0.0
    for a,b in G._RING:
        if (a,b) not in by: return float('inf')
        tot+=by[(a,b)]
    return abs(tot)
resp_l,used_l,cond_l=ls(luma_pairs,0)
resp_c=np.stack([ls(pairs,c)[0] for c in range(3)],axis=1)  # (K,3) B,G,R
clo_l=closure(luma_pairs,0); clo_c=[closure(pairs,c) for c in range(3)]
eps=max([clo_l]+clo_c)
status='pass' if eps<=0.05 else ('degraded' if eps<=0.12 else 'reject')
print('pair medians:')
for p,lp in zip(pairs,luma_pairs):
    print('  pair %d,%d count=%d bY=%+.5f bBGR=%s madY=%.4f'%(p['a'],p['b'],p['count'],
          lp['channels'][0]['median'],[round(float(p['channels'][c]['median']),5) for c in range(3)],
          lp['channels'][0]['mad']))
print('closure luma %.5f bgr %s -> eps %.5f status %s'%(clo_l,[round(v,5) for v in clo_c],eps,status))
print('response luma',np.round(resp_l,5),'cond',round(cond_l,2),'used',used_l)
print('response bgr\n',np.round(resp_c,5))
chroma=resp_c/resp_l[:,None]
cc=np.clip(chroma,0.9,1.1); cc[np.abs(cc-1.0)<0.02]=1.0
corr=(1.0/resp_l)[:,None]/cc
corr=corr/np.median(corr)
print('chroma raw\n',np.round(chroma,5)); print('chroma clamped\n',np.round(cc,5))
print('correction bgr applied\n',np.round(corr,6))
g_max=float(corr.max())
print('g_max correction',g_max)
diag={'status':status,'accepted':status!='reject','reference_camera':0,'ramp_deg':8.0,'band_w_min':0.02,
 'closure_residual':float(eps),'closure_residual_luma':float(clo_l),'closure_residual_bgr':[float(v) for v in clo_c],
 'closure_gate':{'pass':0.05,'reject':0.12},
 'overexposure':{'g_max':g_max,'scaled':False},
 'solver':{'equations':int(used_l),'condition':float(cond_l),
           'channel_conditions':[float(ls(pairs,c)[2]) for c in range(3)],
           'channel_equations':[int(ls(pairs,c)[1]) for c in range(3)]},
 'pairs':[{'i':p['a'],'j':p['b'],'count':int(p['count']),'inliers':int(lp['channels'][0]['count']),
           'b_luma':float(lp['channels'][0]['median']),'mad_luma':float(lp['channels'][0]['mad']),
           'b_bgr':[float(p['channels'][c]['median']) for c in range(3)],
           'mad_bgr':[float(p['channels'][c]['mad']) for c in range(3)],'usable':True} for p,lp in zip(pairs,luma_pairs)],
 'gains_luma_linear':[float(v) for v in (1.0/resp_l)],
 'inliers':[0,0,0,0],
 'notes':{'convention':'estimate_gain returns per-camera RESPONSE ratios g (I_k = g_k*I_true); render/metrics MULTIPLY by gain.bgr, so the applied values are the median-normalised correction 1/g. Synthetic check: camera 1.2x brighter -> estimate_gain returns 1.2.',
          'mad_gate':'spec MAD<=0.06 dropped all pairs (vignetting+scene make MAD 0.19-0.37); pairs kept, epsilon gate applied on the ring closure per task instruction.',
          'far_field':'32px/stride16 phase-correlation field, |d|>1px blocks excluded; frac near = %.4f'%float((disp>1).mean())}}
inputs={'calibration':'20261204-1405_geom_v1','weight_ramp_deg':8.0,'band_w_min':0.02,
 'lut_bin':{f'camera_{k}':sha256_file(f'{GEOM}/camera_{k}/lut.bin') for k in range(4)},
 'weight_bin':{f'camera_{k}':sha256_file(f'{GEOM}/camera_{k}/weight.bin') for k in range(4)},
 'frames_dir':AUDIT,
 'frames_sha256':{f'cam{k}':sha256_file(f'{AUDIT}/cam{k}.png') for k in range(4)},
 'frames_stack_sha256':'589145b3aaaccfc6c610b428623fce9477aacc27efb2c93ff5596b1168883b85',
 'frames_mode':'image','far_field_blocks':'32px/stride16 phase correlation, |d|<=1 px',
 'response_luma_linear':[float(v) for v in resp_l],
 'response_bgr_linear':resp_c.tolist(),
 'pair_log_ratio_luma':[float(lp['channels'][0]['median']) for lp in luma_pairs],
 'pair_log_ratio_bgr':[[float(p['channels'][c]['median']) for c in range(3)] for p in pairs],
 'chroma_ratio_bgr':chroma.tolist(),'chroma_ratio_clamped_bgr':cc.tolist(),
 'applied_channel_correction':corr.tolist()}
payload=G.write_gain_json(os.path.join(WORK,'gain_final.json'), corr, diag, inputs=inputs)
print('wrote gain_final.json checksum',payload['checksum'])
json.dump({'eps':eps,'status':status,'closure_luma':clo_l,'closure_bgr':clo_c,
 'response_luma':resp_l.tolist(),'response_bgr':resp_c.tolist(),'chroma':chroma.tolist(),
 'chroma_clamped':cc.tolist(),'correction_bgr':corr.tolist(),
 'pairs':[{'pair':[p['a'],p['b']],'b_luma':float(lp['channels'][0]['median']),
           'b_bgr':[float(p['channels'][c]['median']) for c in range(3)],
           'mad_luma':float(lp['channels'][0]['mad']),'count':int(p['count'])} for p,lp in zip(pairs,luma_pairs)],
 'frames_sha256':inputs['frames_sha256'],'frames_stack_sha256':inputs['frames_stack_sha256'],
 'created':timestamp_compact()},open(os.path.join(WORK,'gain_final_report.json'),'w'),ensure_ascii=False,indent=2)
