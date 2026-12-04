import sys, os, math, json, argparse, copy, numpy as np, cv2
sys.path.insert(0,'/home/a1/hik-4/avm_pipeline/src'); sys.path.insert(0,'.')
import metrics, render
from weights import softmax_weights
from common import atomic_write_json
from stage import *

ap=argparse.ArgumentParser()
ap.add_argument('--run-id',required=True); ap.add_argument('--ramp',type=float,required=True)
ap.add_argument('--gain',required=True); ap.add_argument('--outdir',required=True)
ap.add_argument('--tag',default='default')
a=ap.parse_args()
os.makedirs(a.outdir,exist_ok=True)
FONT=cv2.FONT_HERSHEY_SIMPLEX
theta=load_theta(); Wt={}
Wt[8.0]=softmax_weights(theta,ramp_deg=8.0,trunc=1e-3)[0]
if abs(a.ramp-8.0)>1e-9: Wt[a.ramp]=softmax_weights(theta,ramp_deg=a.ramp,trunc=1e-3)[0]
gain=json.load(open(a.gain))
run=metrics.load_run(GEOM); seams=metrics.compute_seams(run.calibs,run.W,run.H,run.W/(2*math.pi))
H=run.H; Wd=run.W
def pano(frames,weights,gains):
    maps=list(zip(run.mapx,run.mapy))
    return render.render(frames,maps,weights,gains=gains,normalize=True)
def label(img,text,org=(6,18),scale=0.42):
    cv2.putText(img,text,org,FONT,scale,(255,255,255),1,cv2.LINE_AA)
def panel(img,title,sub=None):
    img=img.copy(); cv2.rectangle(img,(0,26),(img.shape[1]-1,44),(40,40,40),-1)
    cv2.putText(img,title,(6,40),FONT,0.40,(255,255,255),1,cv2.LINE_AA)
    return img
def strips(P,seams,x0s=None,width=480):
    out=[]
    for p in range(4):
        x0=int(round(float(seams.xeq[seams.xeq.shape[0]//2,p])))
        if x0<width//2: x0=width//2
        if x0>P.shape[1]-width//2: x0=P.shape[1]-width//2
        x0s= x0s or {}; x0s[p]=x0
        s=P[:,x0-width//2:x0+width//2].copy()
        cv2.rectangle(s,(0,s.shape[0]-20),(s.shape[1]-1,s.shape[0]-1),(40,40,40),-1)
        for dx in range(0,width,50):
            col=(x0-width//2+dx)%P.shape[1]
            cv2.line(s,(dx,s.shape[0]-20),(dx,s.shape[0]-6),(200,200,200),1)
            cv2.putText(s,str(col),(dx+2,s.shape[0]-8),FONT,0.32,(220,220,220),1,cv2.LINE_AA)
        # seam polyline (wrap-aware, relative to strip)
        for y in range(H):
            xs=float(seams.xeq[y,p])
            if not np.isfinite(xs): continue
            d=(xs-(x0-width//2))%(P.shape[1])
            if 0<=d<width:
                s[y,int(d)]=(0,255,255)
        label(s,f'seam {seams.pairs[p][0]},{seams.pairs[p][1]}  x={x0}',(6,16),0.36)
        out.append(s)
    return out
def ruler(img):
    cv2.rectangle(img,(0,img.shape[0]-20),(img.shape[1]-1,img.shape[0]-1),(40,40,40),-1)
    for x in range(0,img.shape[1],100):
        cv2.putText(img,str(x),(x+2,img.shape[0]-6),FONT,0.36,(200,200,200),1,cv2.LINE_AA)
    return img
def caption(img,text):
    out=img.copy(); cv2.rectangle(out,(0,0),(img.shape[1]-1,24),(30,30,30),-1)
    cv2.putText(out,text,(6,17),FONT,0.42,(255,255,255),1,cv2.LINE_AA)
    return out
sets=[('audit1840',AUDIT),('fullres',FULLRES)]
for setname,fsdir in sets:
    fs=metrics.load_frames(fsdir)
    P={}
    P['A']=pano(fs.frames,Wt[8.0],None)
    P['B']=pano(fs.frames,Wt[8.0],gain)
    P['C']=pano(fs.frames,Wt[a.ramp],gain)
    titles={'A':f'A ramp8 no gain','B':f'B ramp8 +gain ({a.tag})','C':f'C ramp{a.ramp:g} +gain ({a.tag})'}
    # full panoramas
    for k in 'ABC':
        cv2.imwrite(os.path.join(a.outdir,f'{a.run_id}_pano_{k}_{setname}.png'),P[k])
    stack=np.vstack([caption(P[k],f'{a.run_id}  {setname}  {titles[k]}') for k in 'ABC'])
    cv2.imwrite(os.path.join(a.outdir,f'{a.run_id}_pano_ABC_{setname}.png'),stack)
    # seam strips
    for p in range(4):
        cols=[]
        for k in 'ABC':
            s=strips(P[k],seams)[p]
            s=panel(s,titles[k])
            cols.append(s)
        comp=np.hstack(cols)
        x0=int(round(float(seams.xeq[H//2,p])))
        cap=f'{a.run_id}  {setname}  seam {seams.pairs[p][0]},{seams.pairs[p][1]}  cols {x0-240}..{x0+240} @1:1'
        comp=caption(comp,cap)
        fn=os.path.join(a.outdir,f'{a.run_id}_seam{p}_{seams.pairs[p][0]}{seams.pairs[p][1]}_ABC_{setname}.png')
        cv2.imwrite(fn,comp); print('wrote',fn,comp.shape)
print('DONE')
