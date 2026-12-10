#!/usr/bin/env bash
# Build the encode bench. No pipeline source is modified.
set -euo pipefail
cd "$(dirname "$0")"

CUDA_ROOT=${CUDA_ROOT:-/usr/local/cuda}
NVJPEG_LIB="$CUDA_ROOT/targets/sbsa-linux/lib"

g++ -O3 -std=c++17 -pthread main.cpp -o encode_bench \
  -I/usr/include/opencv4 \
  -I"$CUDA_ROOT/include" \
  -L/usr/lib -lopencv_core -lopencv_imgcodecs -lopencv_imgproc \
  -L"$NVJPEG_LIB" -lnvjpeg -lcudart \
  -Wl,-rpath,"$NVJPEG_LIB"

echo "built: $(pwd)/encode_bench"
