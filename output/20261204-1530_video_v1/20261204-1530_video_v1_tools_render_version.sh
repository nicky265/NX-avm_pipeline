#!/bin/bash
# Render 120 panorama frames for one version, one hik_quad_stitch process per
# frame (the image mode prints the pure stitchFrames() time), and record it.
set -u
version="$1"       # A | B
lut_flag="$2"      # "" for --calib only, or the B lut dir for --lut-dir
frames_dir="$3"
out_dir="/tmp/video_ab/pano/$version"
timing="/tmp/video_ab/timing_$version.csv"
calib="/home/a1/hik-4/Calibration/2027-12-4_1_1840"
bin="/home/a1/hik-4/hik-quad_gpu/build-09-a/hik_quad_stitch"

mkdir -p "$out_dir"
printf "frame,stitch_ms\n" > "$timing"
in_dir="/tmp/video_ab/in_$version"
rm -rf "$in_dir"
mkdir -p "$in_dir"

for i in $(seq 0 119); do
  f=$(printf "f%04d" "$i")
  for k in 0 1 2 3; do
    ln -sfn "$frames_dir/cam$k/$f.png" "$in_dir/cam$k.png"
  done
  if [ -n "$lut_flag" ]; then
    out=$("$bin" --calib "$calib" --lut-dir "$lut_flag" --input "$in_dir" \
              --out "$out_dir/$f.png" 2>/dev/null)
  else
    out=$("$bin" --calib "$calib" --input "$in_dir" --out "$out_dir/$f.png" 2>/dev/null)
  fi
  ms=$(printf '%s\n' "$out" | sed -n 's/.* in \([0-9.]*\) ms.*/\1/p')
  if [ -z "$ms" ]; then
    echo "FAILED $version $f: $out" >&2
    exit 1
  fi
  printf "%s,%s\n" "$f" "$ms" >> "$timing"
  if [ $((i % 20)) -eq 0 ]; then echo "$version $f ${ms}ms"; fi
done
echo "done $version"
