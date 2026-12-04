import sys, os, json, shutil, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
from stage import *
from common import atomic_write_text
WORK=os.path.dirname(os.path.abspath(__file__))
GAIN=os.path.join(WORK,'gain_final.json')
BASE=json.load(open(os.path.join(BASE_SIGMA35,'metrics.json')))['metrics']
BASEV={'M1.mean':BASE['M1']['mean'],'M1.p90':BASE['M1']['p90'],'M1s.band':BASE['M1_star']['band'],
       'M2':BASE['M2']['frac'],'M3a':BASE['M3']['a_step_p50'],'M3b':BASE['M3']['b_step_p50'],
       'M5.band25':BASE['M5']['band25'],'M6.psnr':BASE['M6']['psnr']}
rows=[]
# --- sigma35 baseline evaluated on the bright frame set
sig_run=os.path.join(WORK,'trial_sigma35')
if os.path.isdir(sig_run): shutil.rmtree(sig_run)
os.makedirs(sig_run)
for k in range(4):
    d=os.path.join(sig_run,f'camera_{k}'); os.makedirs(d)
    for name in ('intrinsics.yml','extrinsics.yml','lut.bin','weight.bin'):
        src=os.path.join(BASE_SIGMA35,f'camera_{k}',name)
        try: os.link(src,os.path.join(d,name))
        except OSError: shutil.copy2(src,os.path.join(d,name))
line,res=eval_run(sig_run, AUDIT, tag='sigma35_audit'); rows.append(line)
json.dump(res,open(os.path.join(WORK,'eval_sigma35_audit.json'),'w'))
print(json.dumps(line,ensure_ascii=False))
# --- geom_v1 no gain on both sets
for fs,tag in ((AUDIT,'audit'),(FULLRES,'fullres')):
    line,res=eval_run(GEOM, fs, baseline_dir=BASE_SIGMA35, tag='geom_v1_nogain_'+tag); rows.append(line)
    json.dump(res,open(os.path.join(WORK,f'eval_geomv1_nogain_{tag}.json'),'w'))
    print(json.dumps(line,ensure_ascii=False))
# --- ramps with gain
for ramp in (4.0,6.0,8.0,12.0,16.0):
    run=os.path.join(WORK,f'trial_gain_ramp{int(ramp)}')
    stage_run(run, ramp, gain_path=GAIN)
    for fs,tag in ((AUDIT,'audit'),(FULLRES,'fullres')):
        line,res=eval_run(run, fs, baseline_dir=BASE_SIGMA35, tag=f'gain_ramp{int(ramp)}_{tag}'); rows.append(line)
        json.dump(res,open(os.path.join(WORK,f'eval_gain_ramp{int(ramp)}_{tag}.json'),'w'))
        print(json.dumps(line,ensure_ascii=False), flush=True)
json.dump({'rows':rows,'baseline_sigma35_fullres':BASEV},open(os.path.join(WORK,'sweep_results.json'),'w'),indent=1)
print('DONE')
