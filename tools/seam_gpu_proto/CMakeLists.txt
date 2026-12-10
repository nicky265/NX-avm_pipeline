cmake_minimum_required(VERSION 3.16)
project(seam_gpu_proto LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)

# Orin: one SM arch only, avoids fatbin bloat
set(CMAKE_CUDA_ARCHITECTURES 87)
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

add_executable(seam_gpu_bench bench.cu)
target_compile_options(seam_gpu_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
