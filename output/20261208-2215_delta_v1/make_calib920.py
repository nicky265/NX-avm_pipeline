#!/usr/bin/env python3
"""Build the 920-domain calibration (2x downsample of the 1840 ROI) into /tmp/calib920.
Scales: K rows/cols 0,1 x0.5 (fx,fy,cx,cy); circle_center x0.5; circle_radius x0.5;
leaves D, fold_radius, model, rms, mean_error untouched; copies extrinsics verbatim."""
import cv2, os, shutil, sys
SRC='/home/a1/hik-4/Calibration/2027-12-4_1_1840'
DST=(sys.argv[1] if len(sys.argv)>1 else '/tmp/calib920')+'/2027-12-4_1_1840'
os.makedirs(DST,exist_ok=True)
for k in range(4):
    s=f'{SRC}/camera_{k}'; d=f'{DST}/camera_{k}'; os.makedirs(d,exist_ok=True)
    shutil.copy(f'{s}/extrinsics.yml', f'{d}/extrinsics.yml')
    fi=cv2.FileStorage(f'{s}/intrinsics.yml',cv2.FILE_STORAGE_READ)
    K=fi.getNode('K').mat().copy(); D=fi.getNode('D').mat().copy()
    cc=fi.getNode('circle_center').mat().copy(); cr=fi.getNode('circle_radius').real()
    fr=fi.getNode('fold_radius').real(); rms=fi.getNode('rms').real(); me=fi.getNode('mean_error').real()
    model=fi.getNode('model').string() or 'fisheye'
    fi.release()
    K[0,0]*=.5; K[1,1]*=.5; K[0,2]*=.5; K[1,2]*=.5
    cc*=.5
    fo=cv2.FileStorage(f'{d}/intrinsics.yml',cv2.FILE_STORAGE_WRITE)
    fo.write('model',model); fo.write('K',K); fo.write('D',D)
    fo.write('image_width',920); fo.write('image_height',920)
    fo.write('circle_center',cc); fo.write('circle_radius',cr*.5)
    fo.write('fold_radius',float(fr)); fo.write('rms',float(rms)); fo.write('mean_error',float(me))
    fo.release()
print('wrote',DST)
