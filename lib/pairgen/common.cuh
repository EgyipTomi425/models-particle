// Shared parts of the pair generators (balanced_pairs.cu, plan_pairs.cu): .npy reading, hashing, logging and the
// GPU kernels that count the shared cells of shower pairs from an inverted index.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace {

constexpr int NBIN = 80;        // momentum bins of 1 GeV/c
constexpr int NCLS = 11;        // overlap classes 0, 10, ..., 100 %
constexpr int NKEY = 1 << 20;   // cell keys
constexpr int BLOCK = 512;

#define CUDA_CHECK(call)                                                                                   \
    do {                                                                                                   \
        cudaError_t err_ = (call);                                                                         \
        if (err_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

double seconds() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void logf(const char* fmt, ...) {
    std::printf("[%8.1f s] ", seconds());
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
}

__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__host__ __device__ inline double to_unit(uint64_t h) { return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0); }

// reproducible uniform number of the pair (a, b) of global shower indices
__host__ __device__ inline double pair_uniform(uint64_t seed, uint32_t a, uint32_t b) {
    return to_unit(splitmix64(seed ^ splitmix64((static_cast<uint64_t>(a) << 32) | b)));
}

// ---------------------------------------------------------------------------------------------------------------- npy
template <class T>
std::vector<T> read_npy(const std::string& path, const char* descr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(path + " is not a .npy file");
    unsigned char ver[2];
    f.read(reinterpret_cast<char*>(ver), 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) {
        uint16_t h = 0;
        f.read(reinterpret_cast<char*>(&h), 2);
        hlen = h;
    } else {
        f.read(reinterpret_cast<char*>(&hlen), 4);
    }
    std::string header(hlen, ' ');
    f.read(header.data(), hlen);
    if (header.find(std::string("'descr': '") + descr + "'") == std::string::npos)
        throw std::runtime_error(path + ": expected dtype " + descr + ", header " + header);
    if (header.find("'fortran_order': False") == std::string::npos) throw std::runtime_error(path + ": Fortran order");
    const auto s = header.find("'shape': (");
    if (s == std::string::npos) throw std::runtime_error(path + ": no shape");
    const size_t n = std::stoull(header.substr(s + 10));
    if (header.find(',', s + 10) > header.find(')', s + 10)) throw std::runtime_error(path + ": not one-dimensional");
    std::vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!f) throw std::runtime_error(path + ": truncated");
    return v;
}

// ------------------------------------------------------------------------------------------------------------ kernels
struct Cand {
    int32_t a, b, shared, uni;
};

// number of rows per cell key, for the column showers of one chunk
__global__ void count_keys(const int32_t* cols, int len, const int64_t* ptr, const int32_t* key, int32_t* cnt) {
    const int t = blockIdx.x;
    if (t >= len) return;
    const int b = cols[t];
    for (int64_t i = ptr[b] + threadIdx.x; i < ptr[b + 1]; i += blockDim.x) atomicAdd(&cnt[key[i]], 1);
}

__global__ void fill_keys(const int32_t* cols, int len, const int64_t* ptr, const int32_t* key, int32_t* cursor,
                          uint16_t* list) {
    const int t = blockIdx.x;
    if (t >= len) return;
    const int b = cols[t];
    for (int64_t i = ptr[b] + threadIdx.x; i < ptr[b + 1]; i += blockDim.x) {
        const int pos = atomicAdd(&cursor[key[i]], 1);
        list[pos] = static_cast<uint16_t>(t);
    }
}

// One block per row shower a (row-local index r). Shared counts with the chunk's columns are accumulated in shared
// memory; then each (a, b) pair is classified. Same species: only columns after the row (b_local > r).
template <bool PASS2>
__global__ void pair_kernel(int same, int base, int len, const int32_t* rows, const int64_t* a_ptr,
                            const int32_t* a_key, const int32_t* a_ncell, const int8_t* a_bin, const int32_t* cols,
                            const int32_t* b_ncell, const int8_t* b_bin, const int32_t* cellptr,
                            const uint16_t* list, unsigned long long* counts, const float* q, uint64_t seed,
                            Cand* out, unsigned long long* n_out, unsigned long long cap,
                            unsigned int* flags_a = nullptr, unsigned int* flags_b = nullptr) {
    extern __shared__ int smem[];
    int* acc = smem;
    unsigned int* hist = reinterpret_cast<unsigned int*>(smem + len);
    unsigned int* rowflag = hist + NBIN * NCLS;          // pass 1 with flags: the row's classes per partner bin
    const int r = blockIdx.x;
    const int lo = same ? max(0, r + 1 - base) : 0;
    if (lo >= len) return;
    const int a = rows[r];
    for (int t = threadIdx.x; t < len; t += blockDim.x) acc[t] = 0;
    if (!PASS2) {
        for (int t = threadIdx.x; t < NBIN * NCLS; t += blockDim.x) hist[t] = 0u;
        if (flags_a)
            for (int t = threadIdx.x; t < NBIN; t += blockDim.x) rowflag[t] = 0u;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    for (int64_t i = a_ptr[a] + warp; i < a_ptr[a + 1]; i += nwarps) {
        const int k = a_key[i];
        const int s1 = cellptr[k + 1];
        for (int j = cellptr[k] + lane; j < s1; j += 32) atomicAdd(&acc[list[j]], 1);
    }
    __syncthreads();
    const int na = a_ncell[a];
    const int ba = a_bin[a];
    for (int t = lo + threadIdx.x; t < len; t += blockDim.x) {
        const int b = cols[base + t];
        const int I = acc[t];
        const int U = na + b_ncell[b] - I;
        const int c = (I == 0 || U <= 0) ? 0 : (10 * I + U - 1) / U;
        const int bb = b_bin[b];
        if (!PASS2) {
            atomicAdd(&hist[bb * NCLS + c], 1u);
            if (flags_a) {
                atomicOr(&rowflag[bb], 1u << c);
                atomicOr(&flags_b[static_cast<size_t>(b) * NBIN + ba], 1u << c);
            }
        } else {
            const float qq = q[(ba * NBIN + bb) * NCLS + c];
            if (qq > 0.f && pair_uniform(seed, static_cast<uint32_t>(a), static_cast<uint32_t>(b)) < qq) {
                const unsigned long long slot = atomicAdd(n_out, 1ull);
                if (slot < cap) out[slot] = Cand{a, b, I, U};
            }
        }
    }
    if (!PASS2) {
        __syncthreads();
        for (int t = threadIdx.x; t < NBIN * NCLS; t += blockDim.x)
            if (hist[t]) atomicAdd(&counts[static_cast<size_t>(ba) * NBIN * NCLS + t], static_cast<unsigned long long>(hist[t]));
        if (flags_a)
            for (int t = threadIdx.x; t < NBIN; t += blockDim.x)
                if (rowflag[t]) atomicOr(&flags_a[static_cast<size_t>(a) * NBIN + t], rowflag[t]);
    }
}

}  // namespace
