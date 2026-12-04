import sys, os, json, hashlib, shutil, time, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics
from pack import pack_run, verify_manifest
from common import atomic_write_json
from stage import *

here=os.path.dirname(os.path.abspath(__file__)); OUTROOT='/home/a1/hik-4/avm_pipeline'
rep=json.load(open(os.path.join(here,'gain_final_report.json')))
sel=json.load(open(os.path.join(here,'sweep_results.json')))
def sha(p):
    h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def frames_sha(d):
    return {f'cam{k}':sha(os.path.join(d,f'cam{k}.png')) for k in range(4)}
def lut_weight_sha():
    return {'lut_sha256':[sha(os.path.join(GEOM,f'camera_{k}','lut.bin')) for k in range(4)],
            'weight_sha256':[sha(os.path.join(GEOM,f'camera_{k}','weight.bin')) for k in range(4)]}
GAINBLOCK={
 'mode':'overlap_log_least_squares',
 'source':'far-field overlap-band pixels (w_min=0.02, block disparity |d|<=1 px) of the bright-field static audit-1840 frames',
 'estimator':'src/gain.estimate_gain (median per-pair log ratio, x0=0 LS, median-normalised to 1)',
 'closure_residual':rep['eps'],'closure_luma':rep['closure_luma'],'closure_bgr':rep['closure_bgr'],
 'closure_gate':'pass<=0.05, degraded<=0.12, reject>0.12 (do not write)',
 'status':rep['status'],'accepted':rep['status']!='reject',
 'pairs':[{'pair':p['pair'],'b_luma':p['b_luma'],'b_bgr':p['b_bgr'],'mad_luma':p['mad_luma'],'count':p['count']} for p in rep['pairs']],
 'response_luma_linear':rep['response_luma'],'response_bgr_linear':rep['response_bgr'],
 'chroma_ratio_raw_bgr':rep['chroma'],'chroma_ratio_clamped_bgr':rep['chroma_clamped'],
 'applied_gain_bgr_linear':rep['correction_bgr'],
 'applied_semantics':'render/metrics multiply the layer by these linear-sRGB gains; values are the inverse-response correction normalised so median(gain)=1',
 'g_max':1.0381718722198374,'overexposure_guard':'g_max>1.10 -> divide all by g_max; not triggered',
 'gain_json_sha256':sha(os.path.join(here,'gain_final.json')),
 'convention_note':'src/gain.py returns the response ratio g (camera c vs cam 0) but src/render.py applies the value multiplicatively, so the physically effective correction is 1/g. This run stores 1/g (see diagnostics.pairs in gain.json for the raw ratios).',
 'artifacts':['gain.json (root; read by src/metrics.py)','camera_k/gain.json (same values, runtime copy)']}
INPUTS={'frames_dir':AUDIT,'frames_sha256':frames_sha(AUDIT),'frames_stack_sha256':rep['frames_stack_sha256'],
        'fullres_frames_dir':FULLRES,'fullres_frames_sha256':frames_sha(FULLRES),
        'fullres_frames_stack_sha256':'f6c675ab21720affdffdd8285943e730271bca62325013d6e49ce1288b02dbc9',
        'lut_sha256':lut_weight_sha()['lut_sha256'],'weight_sha256':lut_weight_sha()['weight_sha256'],
        'note':'gain derived ONLY from static far-field overlap pixels of audit-1840; fullres replay frames recorded for traceability only'}
def publish(src,run_id,tech,ramp):
    out=pack_run(src,OUTROOT,run_id=run_id,tech=tech,version=1,ramp=ramp,calibration_src=GEOM,force=True)
    man=json.load(open(os.path.join(out,'manifest.json')))
    man['gain']=GAINBLOCK; man['inputs']=INPUTS; man['gain_mode']='per_camera'
    man['ramp_selection']={'rule':'§2.a: smallest ramp in {4,6,8} with M3a<=3% AND M3b<=3% AND M1*.band<=0.5*base AND M1.p90<=1.5*base; fallback 8 deg if none',
        'chosen_deg':ramp,'baseline_sigma35_fullres':sel['baseline_sigma35_fullres'],'sweep':sel['rows']}
    man['notes']='root gain.json is what src/metrics.py reads; camera_k/gain.json mirrors it for runtime. metrics.json is evaluated on the fullres replay frame set (canonical §4 comparability); *_audit1840.json holds the gain-source frame set.'
    atomic_write_json(os.path.join(out,'manifest.json'),man)
    for f in ('gain_final.json','gain_final_report.json','sweep_results.json'):
        shutil.copy2(os.path.join(here,f),os.path.join(out,f))
    print('verify',run_id,verify_manifest(out),flush=True)
    return out
srcA=os.path.join(here,'publish_A'); stage_run(srcA,8.0,gain_path=os.path.join(here,'gain_final.json'),force=True)
srcB=os.path.join(here,'publish_B'); stage_run(srcB,8.0,gain_path=os.path.join(here,'gain_final.json'),force=True)
outA=publish(srcA,'20261204-1512_gain_v1','gain',8.0)
outB=publish(srcB,'20261204-1512_gainnoramp_v1','gainnoramp',8.0)
for out in (outA,outB):
    rid=os.path.basename(out)
    for fsdir,sfx,primary in ((FULLRES,'',True),(AUDIT,'_audit1840',False)):
        t=time.time(); res=metrics.evaluate(fsdir,out,baseline_dir=BASE_SIGMA35,write_json=primary)
        if not primary: atomic_write_json(os.path.join(out,rid+sfx+'.json'),res)
        m=res['metrics']
        print(rid,sfx or 'primary','M1 %.3f/%.2f M1*b %.3f M2 %.4f M3a %.2f M3b %.2f b25 %.4f sup %.3f M6 %.2f (%.0fs)'%(
            m['M1']['mean'],m['M1']['p90'],m['M1_star']['band'],m['M2']['frac'],m['M3']['a_step_p50'],m['M3']['b_step_p50'],
            m['M5']['band25'],m['M5']['support'],m['M6']['psnr'],time.time()-t),flush=True)
        if primary:
            print('FAILED',[v['name']+':'+v['value'] for v in res['verdicts'] if not v['passed']],flush=True)
print('DONE')
