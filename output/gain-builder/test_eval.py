import sys, os, json
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
from stage import *
rows=[]
# bright baseline (geom_v1, no gain)
line,res=eval_run(GEOM, AUDIT, baseline_dir=BASE_SIGMA35, tag='geom_v1_nogain');
rows.append(line); print(json.dumps(line,ensure_ascii=False)); json.dump(res,open('eval_geomv1_audit.json','w'))
for name in ('gainA_fullband','gainB_nearseam'):
    run=os.path.join(AVM,'output','gain-builder','trial_'+name)
    stage_run(run, 8.0, gain_path=os.path.join(AVM,'output','gain-builder',name+'.json'))
    for fs,tag in ((AUDIT,'audit'),(FULLRES,'fullres')):
        line,res=eval_run(run, fs, baseline_dir=BASE_SIGMA35, tag=name+'_'+tag)
        rows.append(line); print(json.dumps(line,ensure_ascii=False))
        json.dump(res,open(f'eval_{name}_{tag}.json','w'))
json.dump(rows,open('trial_rows.json','w'),indent=1)
