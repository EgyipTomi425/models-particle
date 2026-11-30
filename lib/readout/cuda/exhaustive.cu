// Every partition of L ordered layers into C contiguous channels, evaluated on the GPU (particle issue #3).
//
// A partition is given by its cuts 0 = a_0 < a_1 < ... < a_C = L; its cost is sum_c W[a_c][a_{c+1}] for the interval
// costs W (additive). For L = 60, C = 13 there are C(59, 12) = 1 119 487 075 980 partitions.
//
// Each thread takes one combination of the first k = C - 5 cuts (lexicographic unranking from the values 1..L-5) and
// loops over the last four cuts, adding the interval costs incrementally in a fixed order. The kernel returns the exact
// minimum and maximum, a histogram of the costs between lo and hi, and the number of partitions with cost - ref <= delta
// for four deltas.
//
// Input file (little endian): int32 L, int32 C, float64 W[(L+1)*(L+1)] (row major, W[i*(L+1)+j] for i < j),
//                             float64 lo, hi, ref, delta[4].
// Output file:                uint64 n, float64 min, float64 max, uint64 hist[NBINS], uint64 near[4].
//
//     readout_exhaustive input.bin output.bin

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

namespace {

constexpr int MAX_L = 60;
constexpr int NBINS = 1024;
constexpr int NDELTA = 4;
constexpr int BLOCK = 256;

#define CUDA_CHECK(call)                                                                                   \
    do {                                                                                                   \
        cudaError_t err_ = (call);                                                                         \
        if (err_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

__global__ void enumerate_partitions(const double* W, int L, int k, int V, unsigned long long n_prefix,
                                     const unsigned long long* binom, int binom_cols, double lo, double inv_bw,
                                     double ref, const double* deltas, unsigned long long* hist,
                                     unsigned long long* near, double* block_min, double* block_max) {
    __shared__ double sW[(MAX_L + 1) * (MAX_L + 1)];
    __shared__ unsigned int sH[NBINS];
    __shared__ unsigned long long sN[NDELTA];
    __shared__ double sMin[BLOCK];
    __shared__ double sMax[BLOCK];
    const int tid = threadIdx.x;
    const int S1 = L + 1;
    for (int t = tid; t < S1 * S1; t += BLOCK) sW[t] = W[t];
    for (int t = tid; t < NBINS; t += BLOCK) sH[t] = 0u;
    if (tid < NDELTA) sN[tid] = 0ull;
    __syncthreads();

    double vmin = 1e300, vmax = -1e300;
    unsigned long long n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    const unsigned long long r = static_cast<unsigned long long>(blockIdx.x) * BLOCK + tid;
    if (r < n_prefix) {
        // lexicographic unranking of the first k cuts
        unsigned long long rem = r;
        int x = 1, prev = 0;
        double S = 0.0;
        for (int i = 0; i < k; ++i) {
            while (true) {
                const unsigned long long cnt = binom[(V - x) * binom_cols + (k - i - 1)];
                if (rem < cnt) break;
                rem -= cnt;
                ++x;
            }
            S += sW[prev * S1 + x];
            prev = x;
            ++x;
        }
        const double d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
        for (int a = prev + 1; a < L - 3; ++a) {
            const double Sa = S + sW[prev * S1 + a];
            for (int b = a + 1; b < L - 2; ++b) {
                const double Sb = Sa + sW[a * S1 + b];
                for (int c = b + 1; c < L - 1; ++c) {
                    const double Sc = Sb + sW[b * S1 + c];
                    for (int d = c + 1; d < L; ++d) {
                        const double v = Sc + sW[c * S1 + d] + sW[d * S1 + L];
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                        int bi = static_cast<int>((v - lo) * inv_bw);
                        bi = bi < 0 ? 0 : (bi >= NBINS ? NBINS - 1 : bi);
                        atomicAdd(&sH[bi], 1u);
                        const double dv = v - ref;
                        n0 += (dv <= d0);
                        n1 += (dv <= d1);
                        n2 += (dv <= d2);
                        n3 += (dv <= d3);
                    }
                }
            }
        }
    }
    sMin[tid] = vmin;
    sMax[tid] = vmax;
    atomicAdd(&sN[0], n0);
    atomicAdd(&sN[1], n1);
    atomicAdd(&sN[2], n2);
    atomicAdd(&sN[3], n3);
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sMin[tid + s] < sMin[tid]) sMin[tid] = sMin[tid + s];
            if (sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_min[blockIdx.x] = sMin[0];
        block_max[blockIdx.x] = sMax[0];
    }
    for (int t = tid; t < NBINS; t += BLOCK)
        if (sH[t]) atomicAdd(&hist[t], static_cast<unsigned long long>(sH[t]));
    if (tid < NDELTA) atomicAdd(&near[tid], sN[tid]);
}

unsigned long long binomial(int n, int m) {
    if (m < 0 || m > n) return 0ull;
    unsigned long long r = 1ull;
    for (int i = 1; i <= m; ++i) r = r * static_cast<unsigned long long>(n - m + i) / static_cast<unsigned long long>(i);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s input.bin output.bin\n", argv[0]);
        return 1;
    }
    FILE* fin = std::fopen(argv[1], "rb");
    if (!fin) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    int32_t L = 0, C = 0;
    if (std::fread(&L, 4, 1, fin) != 1 || std::fread(&C, 4, 1, fin) != 1 || L > MAX_L || L < 6 || C < 5 || C > L) {
        std::fprintf(stderr, "bad header: L = %d, C = %d (need 5 <= C <= L <= %d)\n", L, C, MAX_L);
        return 1;
    }
    const int S1 = L + 1;
    std::vector<double> W(static_cast<size_t>(S1) * S1);
    double lo = 0, hi = 0, ref = 0, deltas[NDELTA];
    if (std::fread(W.data(), 8, W.size(), fin) != W.size() || std::fread(&lo, 8, 1, fin) != 1 ||
        std::fread(&hi, 8, 1, fin) != 1 || std::fread(&ref, 8, 1, fin) != 1 ||
        std::fread(deltas, 8, NDELTA, fin) != NDELTA) {
        std::fprintf(stderr, "truncated input\n");
        return 1;
    }
    std::fclose(fin);

    const int k = C - 5, V = L - 5, cols = C + 1;
    std::vector<unsigned long long> binom(static_cast<size_t>(L + 1) * cols);
    for (int n = 0; n <= L; ++n)
        for (int m = 0; m <= C; ++m) binom[n * cols + m] = binomial(n, m);
    const unsigned long long n_prefix = binomial(V, k);
    const unsigned long long n_blocks = (n_prefix + BLOCK - 1) / BLOCK;
    const double inv_bw = hi > lo ? NBINS / (hi - lo) * (1.0 - 1e-12) : 0.0;

    double *dW, *dDeltas, *dMin, *dMax;
    unsigned long long *dBinom, *dHist, *dNear;
    CUDA_CHECK(cudaMalloc(&dW, W.size() * 8));
    CUDA_CHECK(cudaMalloc(&dDeltas, NDELTA * 8));
    CUDA_CHECK(cudaMalloc(&dBinom, binom.size() * 8));
    CUDA_CHECK(cudaMalloc(&dHist, NBINS * 8));
    CUDA_CHECK(cudaMalloc(&dNear, NDELTA * 8));
    CUDA_CHECK(cudaMalloc(&dMin, n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&dMax, n_blocks * 8));
    CUDA_CHECK(cudaMemcpy(dW, W.data(), W.size() * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dDeltas, deltas, NDELTA * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBinom, binom.data(), binom.size() * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dHist, 0, NBINS * 8));
    CUDA_CHECK(cudaMemset(dNear, 0, NDELTA * 8));

    enumerate_partitions<<<static_cast<unsigned int>(n_blocks), BLOCK>>>(dW, L, k, V, n_prefix, dBinom, cols, lo, inv_bw,
                                                                        ref, dDeltas, dHist, dNear, dMin, dMax);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned long long> hist(NBINS), near(NDELTA);
    std::vector<double> bmin(n_blocks), bmax(n_blocks);
    CUDA_CHECK(cudaMemcpy(hist.data(), dHist, NBINS * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(near.data(), dNear, NDELTA * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bmin.data(), dMin, n_blocks * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bmax.data(), dMax, n_blocks * 8, cudaMemcpyDeviceToHost));
    double vmin = 1e300, vmax = -1e300;
    for (unsigned long long b = 0; b < n_blocks; ++b) {
        if (bmin[b] < vmin) vmin = bmin[b];
        if (bmax[b] > vmax) vmax = bmax[b];
    }
    unsigned long long n = 0;
    for (auto h : hist) n += h;
    cudaFree(dW);
    cudaFree(dDeltas);
    cudaFree(dBinom);
    cudaFree(dHist);
    cudaFree(dNear);
    cudaFree(dMin);
    cudaFree(dMax);

    FILE* fout = std::fopen(argv[2], "wb");
    if (!fout) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::fwrite(&n, 8, 1, fout);
    std::fwrite(&vmin, 8, 1, fout);
    std::fwrite(&vmax, 8, 1, fout);
    std::fwrite(hist.data(), 8, NBINS, fout);
    std::fwrite(near.data(), 8, NDELTA, fout);
    std::fclose(fout);
    return 0;
}
