#!/bin/bash
# Builds v3_trt against TensorRT 10 (the libraries of the pip package tensorrt-cu12, the headers of the matching
# release of github.com/NVIDIA/TensorRT, include/) and the CUDA runtime.
#   TRT_LIBS=<dir with libnvinfer.so.10>  TRT_INCLUDE=<dir with NvInfer.h>  ./build.sh
set -e
cd "$(dirname "$0")"
CUDA=${CUDA_HOME:-/usr/local/cuda}
: "${TRT_LIBS:?set TRT_LIBS}" "${TRT_INCLUDE:?set TRT_INCLUDE}"
g++ -O2 -std=c++17 main.cpp -o v3_trt -I"$TRT_INCLUDE" -I"$CUDA/include" \
  -L"$TRT_LIBS" -Wl,-rpath,"$TRT_LIBS" -l:libnvinfer.so.10 -l:libnvinfer_plugin.so.10 \
  -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcudart
