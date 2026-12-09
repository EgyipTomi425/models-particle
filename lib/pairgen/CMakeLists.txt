cmake_minimum_required(VERSION 3.28)

# Balanced A+B shower pairs on the GPU (particle issue #3) and the 2M pair sets of issue #5.
#   cmake -S lib/pairgen -B lib/cache/pairgen_build -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
#   cmake --build lib/cache/pairgen_build
project(balanced_pairs LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)          # H200
endif()

add_executable(balanced_pairs balanced_pairs.cu)
target_compile_options(balanced_pairs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)

# The 2M pair sets of particle issue #5 (all species combinations, one event split per species).
add_executable(plan_pairs plan_pairs.cu)
target_compile_options(plan_pairs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
