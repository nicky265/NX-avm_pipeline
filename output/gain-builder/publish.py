import sys, os, json, math, time, shutil, argparse, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics
from pack import pack_run, verify_manifest
from common import atomic_write_json, timestamp_compact
from stage import *
ap=argparse.ArgumentParser()
ap.add_argument('--ramp-a',type=float,required=True); ap.add_argument('--ramp-b',type=float,default=8.0)
ap.add_argument('--gain',required=True); ap.add_argument('--run-a',required=True); ap.add_argument('--run-b',required=True)
ap.add_argument('--outroot',default='/home/a1/hik-4/avm_pipeline'); ap.add_argument('--tag',default='')
a=ap.parse_args()
rep=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gain_final_report.json')))
sel=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sweep_results.json')))
selrows=[r for r in sel['rows']]
def gain_block():
    return {
      'mode':'overlap_log_least_squares',
      'source':'far-field band pixels (w_min=0.02, |d_block|<=1 px) of the 4-camera overlap bands, audit-1840 bright-field static frames; see input_frames',
      'estimator':'gain.estimate_gain (median per-pair log ratio, x0=0 LS, median-normalised to 1)',
      'closure_residual':rep['eps'], 'closure_luma':rep['closure_residual_luma'], 'closure_bgr':rep['closure_residual_bgr'],
      'closure_gate':'pass<=0.05, degraded<=0.12, reject>0.12',
      'status':rep['status'],
      'per_pair_log_ratio_luma':[p['b_luma'] for p in rep['pairs']],
      'per_pair_log_ratio_bgr':[p['b_bgr'] for p in rep['pairs']],
      'pairs':[[p['i'],p['j']] for p in rep['pairs']],
      'response_luma_linear':rep['response_luma_linear'],
      'response_bgr_linear':rep['response_bgr_linear'],
      'chroma_ratio_raw_bgr':rep['chroma_ratio_raw_bgr'], 'chroma_ratio_clamped_bgr':rep['chroma_ratio_clamped_bgr'],
      'applied_gain_bgr_linear':rep['applied_channel_correction'],
      'applied_semantics':'render/metrics multiply the layer by this gain (linear sRGB); values are the inverse-response correction, median-normalised to 1',
      'g_max':rep['g_max'], 'overexposure_guard':'g_max>1.10 -> divide all by g_max (not triggered, g_max=%.4f)'%rep['g_max'],
      'gain_json_sha256':rep['checksum'],
      'convention_note':'src/gain.py returns the response ratio g^c (camera c vs reference); src/render.py applies the value multiplicatively, so the physically effective applied values are 1/g^c. This run stores the 1/response correction.',
      'artifacts':['gain.json (root, read by src/metrics.py)','camera_k/gain.json (per camera, same values, for runtime)'],
    }
def inp_block():
    d=rep['inputs']
    return {'frames_sha256':d['frames_sha256'],'frames_stack_sha256':d['frames_stack_sha256'],
            'frames_dir':d.get('frames_dir'),'fullres_frames_sha256':d.get('fullres_frames_sha256') or {},
            'lut_sha256':d['lut_sha256'],'weight_sha256':d['weight_sha256'],
            'note':'gain derived ONLY from static far-field overlap pixels of the bright-field audit-1840 frame set; fullres replay set recorded for traceability'}
def publish(src_run, run_id, tech, ramp, evaluate_primary=True):
    out=pack_run(src_run, a.outroot, run_id=run_id, tech=tech, version=1, ramp=ramp,
                 calibration_src=GEOM, force=True)
    man=json.load(open(os.path.join(out,'manifest.json')))
    man['gain']=gain_block(); man['inputs']=inp_block(); man['ramp']=ramp
    man['ramp_selection']={'rule':'§2.a min ramp in {4,6,8} with M3a<=3%, M3b<=3%, M1*.band<=0.5*base, M1.p90<=1.5*base','chosen_deg':ramp,
                           'baseline_sigma35':sel['baseline_sigma35_fullres'],'sweep_table':selrows}
    man['gain_mode']='per_camera'; man['notes']='root gain.json is read by src/metrics.py; camera_k/gain.json mirrors it for runtime.'
    atomic_write_json(os.path.join(out,'manifest.json'),man)
    # provenance copies
    for f in ('gain_final.json','gain_final_report.json','sweep_results.json'):
        shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)),f), os.path.join(out,f))
    os.makedirs(os.path.join(out,'figures'),exist_ok=True)
    print('verify',run_id,verify_manifest(out))
    return out
here=os.path.dirname(os.path.abspath(__file__))
srcA=os.path.join(here,'publish_A'); srcB=os.path.join(here,'publish_B')
stage_run(srcA, a.ramp_a, gain_path=a.gain, force=True)
stage_run(srcB, a.ramp_b, gain_path=a.gain, force=True)
outA=publish(srcA,a.run_a,'gain',a.ramp_a)
outB=publish(srcB,a.run_b,'gainnoramp',a.ramp_b)
# evaluations: primary = fullres (canonical §4 frame set, comparable to frozen sigma35 baseline)
for out in (outA,outB):
    rid=os.path.basename(out)
    for fsdir,sfx,primary in ((FULLRES,'',True),(AUDIT,'_audit1840',False)):
        t=time.time()
        res=metrics.evaluate(fsdir, out, baseline_dir=BASE_SIGMA35, write_json=primary)
        if not primary:
            atomic_write_json(os.path.join(out,rid+sfx+'.json'),res)
        else:
            m=json.load(open(os.path.join(out,'metrics.json')))
            print('PRIMARY',rid,json.dumps({'M1':[m['metrics']['M1']['mean'],m['metrics']['M1']['p90']],
                'M1star_band':m['metrics']['M1_star']['band'],'M2':m['metrics']['M2']['frac'],
                'M3a':m['metrics']['M3']['a_step_p50'],'M3b':m['metrics']['M3']['b_step_p50'],
                'M5band25':m['metrics']['M5']['band25'],'support':m['metrics']['M5']['support'],
                'M6psnr':m['metrics']['M6']['psnr']},ensure_ascii=False))
            vp=[v for v in m['verdicts'] if not v['passed']]
            print('FAILED',rid,[v['name']+':'+v['value'] for v in vp])
        print('eval',rid,sfx,'%.1fs'%(time.time()-t),flush=True)
print('DONE')
