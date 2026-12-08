import cv2, numpy as np
V="/home/a1/hik-4/output/pano-20261207-222727.mp4"
paths=np.load("/home/a1/hik-4/avm_pipeline/output/20261204-1457_seam-scan16_v1/seam_paths.npy")
def get(f):
    c=cv2.VideoCapture(V); c.set(cv2.CAP_PROP_POS_FRAMES,f); ok,im=c.read(); c.release(); return im
def panel(im,seam_col,xc,lab,cut=None):
    crop=im[240:400, xc-80:xc+80].copy()
    up=cv2.resize(crop,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
    cv2.line(up,(80*4,0),(80*4,up.shape[0]),(0,0,255),1)
    if cut is not None:
        cv2.line(up,((80+cut-xc)*4,0),((80+cut-xc)*4,up.shape[0]),(0,255,0),1)
    cv2.putText(up,lab,(6,20),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    return up
seams=[("A",460,478),("B",1145,1122),("C",1962,1950),("D",2706,2734)]
im_m=get(435); im_s=get(573)
rows=[]
for lab,xc,cut in seams:
    p=np.hstack([panel(im_m,None,xc,f"{lab} motion f435",cut),
                 np.full((640,8,3),255,np.uint8),
                 panel(im_s,None,xc,f"{lab} static f573",cut)])
    rows.append(p); rows.append(np.full((8,p.shape[1],3),255,np.uint8))
out=np.vstack(rows[:-1])
out=cv2.resize(out,None,fx=0.62,fy=0.62,interpolation=cv2.INTER_AREA)
cv2.imwrite("20261208-1905_motionreal_v1_seam_zoom_motion_vs_static.png",out)
print(out.shape)
