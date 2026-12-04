import sys, os, json, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src')
import gain as G
from common import atomic_write_text
for name in ('gainA_fullband','gainB_nearseam'):
    p=json.load(open(name+'.json'))
    resp=np.array([c['gain_luma_linear'] for c in p['per_camera']])
    inv=1.0/resp; inv=inv/np.median(inv)
    diag=json.load(open('gain_est_report.json')) if os.path.exists('gain_est_report.json') else {}
    # rebuild a diag from the stored json
    d={'status':'degraded','accepted':True,'reference_camera':0,'ramp_deg':8.0,'band_w_min':0.02,
       'closure_residual':p['diagnostics']['closure_residual_luma'],
       'closure_residual_luma':p['diagnostics']['closure_residual_luma'],
       'closure_residual_bgr':p['diagnostics']['closure_residual_bgr'],
       'closure_gate':{'pass':0.05,'reject':0.12},
       'overexposure':{'g_max':float(inv.max()),'scaled':False},
       'solver':{'equations':4,'condition':1.0,'channel_conditions':[1,1,1],'channel_equations':[4,4,4]},
       'pairs':p['diagnostics']['pairs'],'gains_luma_linear':[float(v) for v in resp],'inliers':[0,0,0,0]}
    final=np.repeat(inv[:,None],3,axis=1)
    G.write_gain_json(name+'_inv.json', final, d, inputs=p['inputs'])
    print(name,'response',np.round(resp,4),'correction',np.round(inv,4))
