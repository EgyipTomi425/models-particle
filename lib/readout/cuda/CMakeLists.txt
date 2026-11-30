cmake_minimum_required(VERSION 3.28)

# All partitions of the 60 layers into readout channels on the GPU (particle issue #3).
#   cmake -S lib/readout/cuda -B lib/cache/readout_cuda -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
#   cmake --build lib/cache/readout_cuda
project(readout_exhaustive LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)          # H200
endif()

add_executable(readout_exhaustive exhaustive.cu)
# no fused multiply-add: the sums are formed in the same order as the Python reference, so results can be compared exactly
target_compile_options(readout_exhaustive PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=false>)
