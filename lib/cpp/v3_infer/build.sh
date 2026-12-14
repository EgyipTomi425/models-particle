#!/bin/bash
# Builds v3_infer against the libtorch of the Python environment (the same build that compiled the .pt2 packages).
#   PY=<python of that environment> ./build.sh      (default: python)
set -e
T=$("${PY:-python}" -c "import torch, os; print(os.path.dirname(torch.__file__))")
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 main.cpp -o v3_infer \
  -I$T/include -I$T/include/torch/csrc/api/include \
  -L$T/lib -Wl,-rpath,$T/lib -Wl,--no-as-needed -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10
