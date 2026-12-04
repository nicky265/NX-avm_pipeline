import sys, os, json, time, shutil, numpy as np
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics
from common import atomic_write_json
from stage import *
A='/home/a1/hik-4/avm_pipeline/20261204-1512_gain_v1'
B='/home/a1/hik-4/avm_pipeline/20261204-1512_gainnoramp_v1'
rows=[]
for out in (A,B):
    rid=os.path.basename(out)
    os.makedirs(os.path.join('/home/a1/hik-4/avm_pipeline/output',rid),exist_ok=True)
    if not os.path.exists(os.path.join(out,'metrics.json')):
        res=metrics.evaluate(FULLRES,out,baseline_dir=BASE_SIGMA35,write_json=True)
        print(rid,'primary',json.dumps({'M1':[res['metrics']['M1']['mean'],res['metrics']['M1']['p90']],'M3b':res['metrics']['M3']['b_step_p50']}))
    for fsdir,sfx in ((AUDIT,'_audit1840'),):
        res=metrics.evaluate(fsdir,out,baseline_dir=BASE_SIGMA35,write_json=False)
        atomic_write_json(os.path.join(out,rid+sfx+'.json'),res)
        shutil.copy2(os.path.join(out,rid+sfx+'.json'),os.path.join('/home/a1/hik-4/avm_pipeline/output',rid,rid+sfx+'.json'))
        print(rid,sfx,json.dumps({'M1':[round(res['metrics']['M1']['mean'],3),round(res['metrics']['M1']['p90'],2)],
            'M1star_band':round(res['metrics']['M1_star']['band'],3),'M2':round(res['metrics']['M2']['frac'],5),
            'M3a':round(res['metrics']['M3']['a_step_p50'],2),'M3b':round(res['metrics']['M3']['b_step_p50'],2),
            'band25':round(res['metrics']['M5']['band25'],4),'support':round(res['metrics']['M5']['support'],3),
            'M6':round(res['metrics']['M6']['psnr'],2)},ensure_ascii=False),flush=True)
# copy figures to B's output dir
src=os.path.join('/home/a1/hik-4/avm_pipeline/output','20261204-1512_gain_v1')
dst=os.path.join('/home/a1/hik-4/avm_pipeline/output','20261204-1512_gainnoramp_v1'); os.makedirs(dst,exist_ok=True)
for f in os.listdir(src):
    if f.endswith('.png'): shutil.copy2(os.path.join(src,f),os.path.join(dst,f))
# summary table for report
tab=[]
for rid,out in (('gain_v1',A),('gainnoramp_v1',B)):
    m=json.load(open(os.path.join(out,'metrics.json')))['metrics']
    ma=json.load(open(os.path.join(out,os.path.basename(out)+'_audit1840.json')))['metrics']
    tab.append({'run':rid,
      'fullres':{'M1.mean':m['M1']['mean'],'M1.p90':m['M1']['p90'],'M1star.band':m['M1_star']['band'],'M2.frac':m['M2']['frac'],
                 'M3a':m['M3']['a_step_p50'],'M3b':m['M3']['b_step_p50'],'M5.band25':m['M5']['band25'],'M5.support':m['M5']['support'],'M6.psnr':m['M6']['psnr']},
      'audit1840':{'M1.mean':ma['M1']['mean'],'M1.p90':ma['M1']['p90'],'M1star.band':ma['M1_star']['band'],'M2.frac':ma['M2']['frac'],
                 'M3a':ma['M3']['a_step_p50'],'M3b':ma['M3']['b_step_p50'],'M5.band25':ma['M5']['band25'],'M5.support':ma['M5']['support'],'M6.psnr':ma['M6']['psnr']},
      'failed':json.load(open(os.path.join(out,'metrics.json')))['verdicts']['failed']})
atomic_write_json(os.path.join(os.path.dirname(os.path.abspath(__file__)),'final_table.json'),tab)
print('DONE')
