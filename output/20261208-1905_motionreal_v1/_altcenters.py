import numpy as np, sys
sys.path.insert(0,'.')
import mr_analyze as M
C=[496,1250,2055,2711]
paths=np.zeros((768,4),np.float32)
for s,c in enumerate(C): paths[:,s]=c
M._paths = lambda: paths
M.pass_seams(step=3)
a=np.load(M.p('seam_meas.npy')); np.save('_probe/seam_meas_alt.npy',a)
m=np.load(M.p('motion.npy'))
sp={int(r[0]):float(np.hypot(r[1],r[2])) for r in m}
spd=np.array([sp.get(int(f),0.) for f in a[:,0]])
for s in range(4):
    b=a[a[:,1]==s]; ss=spd[a[:,1]==s]; st=ss<0.5; mo=ss>6
    print(f'alt seam{s} dx st {np.nanmedian(b[st,2]):.2f} mo {np.nanmedian(b[mo,2]):.2f} '
          f'doublet st {np.nanmedian(b[st,7]):.1f} mo {np.nanmedian(b[mo,7]):.1f} '
          f'(mo p95 {np.nanpercentile(b[mo,7],95):.1f}) resid st {np.nanmedian(b[st,4]):.2f} mo {np.nanmedian(b[mo,4]):.2f}',flush=True)
