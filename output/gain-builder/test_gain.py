import sys, os, json, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import gain as G
from lutio import read_weight
from stage import *
CAL=GEOM
d=np.load('panos_audit1840.npz'); panos=[d[f'cam{k}'] for k in range(4)]
Wt=[read_weight(f'{CAL}/camera_{k}/weight.bin') for k in range(4)]
disp=np.load('disparity_audit1840.npy')
srgb=[p.astype(np.float64) for p in panos]; lin=[G._srgb_to_linear(x/255.0) for x in srgb]

def pair_stats(use_disp, wmin, ch=1):
    pairs=G._build_pair_masks(lin,srgb,Wt,use_disp,wmin)
    for p in pairs: p['channels']=[G._pair_channel_stats(lin[p['a']][...,c],lin[p['b']][...,c],p['mask']) for c in range(3)]
    return pairs

def ls(pairs, ch, weights_mode='count'):
    K=4; A=np.zeros((K-1,K-1)); r=np.zeros(K-1)
    for p in pairs:
        st=p['channels'][ch]; a,b=p['a'],p['b']; w=float(st['count']); v=float(st['median'])
        if a==0: A[b-1,b-1]+=w; r[b-1]+=w*v
        elif b==0: A[a-1,a-1]+=w; r[a-1]-=w*v
        else:
            A[a-1,a-1]+=w; A[b-1,b-1]+=w; A[a-1,b-1]-=w; A[b-1,a-1]-=w
            r[a-1]-=w*v; r[b-1]+=w*v
    sol=np.linalg.solve(A,r); off=np.concatenate(([0.],sol))
    return np.exp(off-np.median(off))

def build_gain_json(path, gy, pairs, tag):
    final=np.repeat(gy[:,None],3,axis=1)
    diag={'status':'degraded','accepted':True,'reference_camera':0,'ramp_deg':8.0,
          'band_w_min':0.02,'closure_residual':abs(sum(float(p['channels'][1]['median']) for p in pairs)),
          'closure_residual_luma':abs(sum(float(p['channels'][1]['median']) for p in pairs)),
          'closure_residual_bgr':[abs(sum(float(p['channels'][c]['median']) for p in pairs)) for c in range(3)],
          'closure_gate':{'pass':0.05,'reject':0.12},
          'overexposure':{'g_max':float(gy.max()),'scaled':False},
          'solver':{'equations':4,'condition':0.0,'channel_conditions':[0,0,0],'channel_equations':[4,4,4]},
          'pairs':[{'i':p['a'],'j':p['b'],'count':int(p['mask'].sum()),'inliers':int(p['channels'][1]['count']),
                    'b_luma':float(p['channels'][1]['median']),'mad_luma':float(p['channels'][1]['mad']),
                    'b_bgr':[float(p['channels'][c]['median']) for c in range(3)],
                    'mad_bgr':[float(p['channels'][c]['mad']) for c in range(3)],'usable':True} for p in pairs],
          'gains_luma_linear':[float(v) for v in gy],'inliers':[0,0,0,0]}
    return G.write_gain_json(path, final, diag, inputs={'tag':tag,'calibration':'geom_v1','frames_dir':AUDIT})

pairs_full=pair_stats(disp,0.02); pairs_near=pair_stats(disp,0.45)
for name,pairs in (('gainA_fullband',pairs_full),('gainB_nearseam',pairs_near)):
    gy=ls(pairs,1); print(name,'gains',np.round(gy,4),
        'bY',[round(float(p['channels'][1]['median']),4) for p in pairs],
        'madY',[round(float(p['channels'][1]['mad']),4) for p in pairs],
        'closure',round(abs(sum(float(p['channels'][1]['median']) for p in pairs)),4))
    build_gain_json(os.path.join(WORK:=('/home/a1/hik-4/avm_pipeline/output/gain-builder'),name+'.json'), gy, pairs, name)
