"""Every partition of L layers into C channels, evaluated on the GPU by the C++/CUDA program in cuda/exhaustive.cu.

All C(L-1, C-1) partitions are enumerated; for L = 60, C = 13 that is 1 119 487 075 980. The program returns the exact
minimum and maximum, a histogram of the partition costs between them and the number of partitions within given distances
of a reference cost. This wrapper builds the program with CMake (into lib/cache/readout_cuda) when it is missing, passes
the interval costs in a binary file and reads the result back.
"""

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

NBINS = 1024
N_DELTAS = 4
HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[0] / "cache" / "readout_cuda"
BINARY = BUILD / "readout_exhaustive"
NVCC = os.environ.get("CUDACXX", "/usr/local/cuda-13.1/bin/nvcc")


def build():
    src = HERE / "cuda"
    if BINARY.exists() and BINARY.stat().st_mtime >= (src / "exhaustive.cu").stat().st_mtime:
        return BINARY
    subprocess.run(["cmake", "-S", str(src), "-B", str(BUILD), "-G", "Ninja", f"-DCMAKE_CUDA_COMPILER={NVCC}"],
                   check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(BUILD)], check=True, capture_output=True)
    return BINARY


def exhaustive(w_matrix, C, lo, hi, ref, deltas):
    """Evaluate all partitions of L = w_matrix.shape[0] - 1 layers into C >= 5 channels.

    w_matrix: (L+1, L+1) interval costs (W[i, j] for i < j; other entries are ignored). lo, hi: histogram range (use the
    exact minimum and maximum of the dynamic programme). ref, deltas: count the partitions with cost - ref <= delta.
    Returns dict(n, min, max, hist (NBINS,), edges (NBINS+1,), near (4,)).
    """
    L = w_matrix.shape[0] - 1
    assert len(deltas) == N_DELTAS
    W = np.where(np.isfinite(w_matrix), w_matrix, 0.0).astype("<f8")
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        with open(fin, "wb") as f:
            f.write(struct.pack("<ii", L, C))
            f.write(W.tobytes())
            f.write(np.array([lo, hi, ref, *deltas], dtype="<f8").tobytes())
        subprocess.run([str(build()), str(fin), str(fout)], check=True)
        raw = fout.read_bytes()
    n = struct.unpack_from("<Q", raw, 0)[0]
    vmin, vmax = struct.unpack_from("<dd", raw, 8)
    hist = np.frombuffer(raw, dtype="<u8", count=NBINS, offset=24).astype(np.int64)
    near = np.frombuffer(raw, dtype="<u8", count=N_DELTAS, offset=24 + 8 * NBINS).astype(np.int64)
    assert int(hist.sum()) == n
    return dict(n=int(n), min=float(vmin), max=float(vmax), hist=hist, edges=np.linspace(lo, hi, NBINS + 1), near=near)
