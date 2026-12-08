#!/usr/bin/env bash
# 录制一次"四路原图"运动素材（供离线量缝错位 Δ 用）
# 用法: ./record_motion.sh [输出目录]
set -u
OUT=${1:-/home/a1/hik-4/avm_pipeline/data/$(date +%Y%m%d-%H%M)_motioncap_v1}
N=$(lsusb | grep -c "2bdf:0001" || true)
echo "检测到相机数: $N"
if [ "$N" -ne 4 ]; then
  echo "需要 4 路，当前只有 $N 路 —— 请先插好四路 USB 相机（4 条都要在同一个 10G hub 上）"; exit 1
fi
if pgrep -x hik_quad_live >/dev/null 2>&1; then
  echo "检测到 hik_quad_live 在跑，请先停掉（Ctrl+C 或 killall hik_quad_live），否则相机会被占用"; exit 1
fi
mkdir -p "$OUT"
echo "输出目录: $OUT"
echo "开始录制：20 s / 200 帧集 / 10 fps。节奏建议：静止 3 s → 慢转 → 快转 → 停 2 s"
cd /home/a1/hik-4/hik-quad_gpu || exit 1
./build-09-a/hik_quad_capture --config /tmp/cap_motion.json --video --frames 200 --out "$OUT" 2>&1 | tee "$OUT/capture.log"
echo "----"
echo "完成。cam0..3.mp4 与 capture.log 在 $OUT"
ls -la "$OUT"
