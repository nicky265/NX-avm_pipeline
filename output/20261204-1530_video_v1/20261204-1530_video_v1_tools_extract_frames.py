#!/usr/bin/env python3
"""Decode the 120 replay frames of all four cameras and crop the ROI.

Source: hik-quad_gpu/data/replay/fullres/camK/cam0.mp4  (3072x2048, 20 fps, 120 frames)
ROI:    crop=1840:1840:616:104  (x=616, y=104)
Output: /tmp/video_ab/frames/camK/f0000.png .. f0119.png
"""
import os

import cv2

OUT = "/tmp/video_ab/frames"
for k in range(4):
    path = f"/home/a1/hik-4/hik-quad_gpu/data/replay/fullres/cam{k}/cam0.mp4"
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), path
    os.makedirs(f"{OUT}/cam{k}", exist_ok=True)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        roi = frame[104:104 + 1840, 616:616 + 1840]
        cv2.imwrite(f"{OUT}/cam{k}/f{i:04d}.png", roi)
        i += 1
    print(f"cam{k}: {i} frames")
