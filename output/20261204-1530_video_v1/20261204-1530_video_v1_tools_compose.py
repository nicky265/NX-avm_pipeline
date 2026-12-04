#!/usr/bin/env python3
"""Compose the A/B comparison frames.

Video:  each side cropped to 1536x384 and placed left/right -> 3072x384.
Still:  frame N at 1:1, full panoramas stacked vertically -> 3072x1536.
Labels: white plate, black English text, top-left corner of each side.
"""
import argparse
import os

import cv2
import numpy as np

LABEL_A = "OLD sigma35 (defective LUT)"
LABEL_B = "NEW geom+seam+gain"


def label(img, text, scale, pad=6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    h, w = img.shape[:2]
    x0, y0 = pad, pad
    cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + tw + 2, y0 + th + base + 2), (255, 255, 255), -1)
    cv2.putText(img, text, (x0, y0 + th), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pano-a", default="/tmp/video_ab/pano/A")
    ap.add_argument("--pano-b", default="/tmp/video_ab/pano/B")
    ap.add_argument("--crop-x", type=int, default=768)
    ap.add_argument("--crop-y", type=int, default=192)
    ap.add_argument("--crop-w", type=int, default=1536)
    ap.add_argument("--crop-h", type=int, default=384)
    ap.add_argument("--f0", type=int, default=0)
    ap.add_argument("--f1", type=int, default=119)
    ap.add_argument("--video-dir", default="/tmp/video_ab/combined")
    ap.add_argument("--still-frame", type=int, default=None)
    ap.add_argument("--still-out", default=None)
    args = ap.parse_args()

    os.makedirs(args.video_dir, exist_ok=True)
    for f in range(args.f0, args.f1 + 1):
        a = cv2.imread(f"{args.pano_a}/f{f:04d}.png", cv2.IMREAD_COLOR)
        b = cv2.imread(f"{args.pano_b}/f{f:04d}.png", cv2.IMREAD_COLOR)
        assert a is not None and b is not None, f
        ca = a[args.crop_y:args.crop_y + args.crop_h, args.crop_x:args.crop_x + args.crop_w].copy()
        cb = b[args.crop_y:args.crop_y + args.crop_h, args.crop_x:args.crop_x + args.crop_w].copy()
        label(ca, LABEL_A, 0.72)
        label(cb, LABEL_B, 0.72)
        out = np.hstack([ca, cb])
        cv2.imwrite(f"{args.video_dir}/combined_{f:04d}.png", out)

    if args.still_frame is not None and args.still_out:
        f = args.still_frame
        a = cv2.imread(f"{args.pano_a}/f{f:04d}.png", cv2.IMREAD_COLOR)
        b = cv2.imread(f"{args.pano_b}/f{f:04d}.png", cv2.IMREAD_COLOR)
        top, bot = a.copy(), b.copy()
        label(top, LABEL_A, 1.1, pad=10)
        label(bot, LABEL_B, 1.1, pad=10)
        out = np.vstack([top, bot])
        cv2.imwrite(args.still_out, out)
        print("still", args.still_out, out.shape)


if __name__ == "__main__":
    main()
