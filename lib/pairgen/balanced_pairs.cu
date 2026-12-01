// Balanced A+B shower pairs for the segmentation networks (particle issue #3), generated on the GPU.
//
// Inputs: two shower stores (species A and B; giving the same store twice gives same-species pairs). Each store is a
// directory written by lib/scripts/pairs_export_store.py:
//   event_number.npy int64 (n), momentum.npy float64 (n, GeV/c), ptr.npy int64 (n + 1),
//   key.npy int32 (cells; (ix * 128 + iy) * 64 + layer, strictly increasing within a shower).
// Every shower goes to train / val / test by a splitmix64 hash of its event number (70 / 15 / 15 %, the same split as
// lib/scripts/readout_energy.py). Pairs are formed only inside a split, so no shower is shared between splits.
//
// Overlap is the cell Jaccard index J = |A ∩ B| / |A ∪ B| over the hit cells (tower × layer). This is the definition
// of robi/preprocess/create-combined-dataset.ipynb and lib/cpp: class 0 for J = 0, otherwise ceil(10 J) · 10 %
// (integer arithmetic). Momentum uses 1-GeV/c bins [0,1), [1,2), ..., [79,80] of the incoming momentum.
//
// Pass 1 counts all pairs of showers of a split by (bin A, bin B, class). Every pair is enumerated, so the counts are
// exact. Pass 2 keeps a reproducible random subset of about --k-store candidates per (momentum cell, class). The host
// then:
//   (1) gives every momentum cell the same number of pairs;
//   (2) spreads them over the overlap classes as evenly as the candidates allow (class weights fitted iteratively,
//       capped by availability);
//   (3) draws the pairs, using each shower at most --reuse times where possible.
//
// The GPU part: for one row shower a and a chunk of column showers, the shared-cell counts I(a, b) are accumulated in
// shared memory from an inverted index (cell -> the chunk's column showers that hit it).
//
//     balanced_pairs --store-a DIR --store-b DIR --out DIR [--pairs 100000] [--pmin 0] [--max-class 40]
//                    [--k-store 256] [--reuse 2] [--class-weight-max 1] [--seed 20261201] [--chunk 24576]
//                    [--subsample 1.0]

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

// -------------------------------------------------------------------------------------------------------------- store
struct Store {
    std::string dir;
    std::vector<int64_t> event, ptr;
    std::vector<double> p;
    std::vector<int32_t> key;
    std::vector<int32_t> ncell;
    std::vector<int8_t> bin;    // -1: not used (below --pmin or not in the subsample)
    std::vector<int8_t> split;  // 0 train, 1 val, 2 test
    int64_t* d_ptr = nullptr;
    int32_t* d_key = nullptr;
    int32_t* d_ncell = nullptr;
    int8_t* d_bin = nullptr;
};

int split_of(int64_t event_number) {    // lib/scripts/readout_energy.py: split_of
    const double u = to_unit(splitmix64(static_cast<uint64_t>(event_number)));
    return u < 0.70 ? 0 : (u < 0.85 ? 1 : 2);
}

void load_store(Store& s, const std::string& dir, double pmin, double subsample) {
    s.dir = dir;
    s.event = read_npy<int64_t>(dir + "/event_number.npy", "<i8");
    s.p = read_npy<double>(dir + "/momentum.npy", "<f8");
    s.ptr = read_npy<int64_t>(dir + "/ptr.npy", "<i8");
    s.key = read_npy<int32_t>(dir + "/key.npy", "<i4");
    const size_t n = s.event.size();
    if (s.p.size() != n || s.ptr.size() != n + 1 || static_cast<size_t>(s.ptr[n]) != s.key.size())
        throw std::runtime_error(dir + ": inconsistent array lengths");
    s.ncell.resize(n);
    s.bin.resize(n);
    s.split.resize(n);
    size_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        s.ncell[i] = static_cast<int32_t>(s.ptr[i + 1] - s.ptr[i]);
        for (int64_t j = s.ptr[i]; j < s.ptr[i + 1]; ++j)
            if (s.key[j] < 0 || s.key[j] >= NKEY || (j > s.ptr[i] && s.key[j] <= s.key[j - 1]))
                throw std::runtime_error(dir + ": cell keys out of range or not strictly increasing");
        const int b = std::min(NBIN - 1, static_cast<int>(std::floor(s.p[i])));
        const bool keep = s.p[i] >= pmin && b >= 0 &&
                          (subsample >= 1.0 || to_unit(splitmix64(static_cast<uint64_t>(s.event[i]) ^ 0xA5A5A5A5ull)) < subsample);
        s.bin[i] = keep ? static_cast<int8_t>(b) : static_cast<int8_t>(-1);
        s.split[i] = static_cast<int8_t>(split_of(s.event[i]));
        used += keep;
    }
    CUDA_CHECK(cudaMalloc(&s.d_ptr, s.ptr.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&s.d_key, std::max<size_t>(1, s.key.size()) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_ncell, n * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_bin, n * sizeof(int8_t)));
    CUDA_CHECK(cudaMemcpy(s.d_ptr, s.ptr.data(), s.ptr.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_key, s.key.data(), s.key.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_ncell, s.ncell.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_bin, s.bin.data(), n * sizeof(int8_t), cudaMemcpyHostToDevice));
    logf("store %s: %zu showers (%zu used), %zu cells", dir.c_str(), n, used, s.key.size());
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

// ------------------------------------------------------------------------------------------------------- the options
struct Options {
    std::string store_a, store_b, out;
    long pairs = 100000;
    double pmin = 0.0;
    int max_class = 40;
    int k_store = 256;
    int reuse = 2;
    double class_weight_max = 1.0;   // 1: equal shares of the classes inside every momentum cell
    uint64_t seed = 20261201;
    int chunk = 24576;
    double subsample = 1.0;
    bool count_only = false;   // pass 1 only, plus the distinct showers per (bin, partner bin, class); no pairs
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--store-a") o.store_a = val();
        else if (k == "--store-b") o.store_b = val();
        else if (k == "--out") o.out = val();
        else if (k == "--pairs") o.pairs = std::stol(val());
        else if (k == "--pmin") o.pmin = std::stod(val());
        else if (k == "--max-class") o.max_class = std::stoi(val());
        else if (k == "--k-store") o.k_store = std::stoi(val());
        else if (k == "--reuse") o.reuse = std::stoi(val());
        else if (k == "--class-weight-max") o.class_weight_max = std::stod(val());
        else if (k == "--seed") o.seed = std::stoull(val());
        else if (k == "--chunk") o.chunk = std::stoi(val());
        else if (k == "--subsample") o.subsample = std::stod(val());
        else if (k == "--count-only") o.count_only = true;
        else throw std::runtime_error("unknown option " + k);
    }
    if (o.store_a.empty() || o.store_b.empty() || o.out.empty()) throw std::runtime_error("--store-a, --store-b and --out are required");
    if (o.chunk < 1024 || o.chunk > 49152) throw std::runtime_error("--chunk must be in [1024, 49152]");
    if (o.max_class % 10 != 0 || o.max_class < 0 || o.max_class > 100) throw std::runtime_error("--max-class must be 0, 10, ..., 100");
    return o;
}

// ------------------------------------------------------------------------------------------------- the allocation
// Spread total T over the classes proportionally to w, no class above its cap; returns the amounts.
std::vector<double> waterfill(double T, const std::vector<double>& w, const std::vector<double>& cap) {
    const size_t K = w.size();
    std::vector<double> x(K, 0.0);
    double capsum = 0.0;
    for (double c : cap) capsum += c;
    double rem = std::min(T, capsum);
    std::vector<bool> active(K);
    for (size_t k = 0; k < K; ++k) active[k] = cap[k] > 0.0 && w[k] > 0.0;
    while (rem > 1e-9) {
        double W = 0.0;
        for (size_t k = 0; k < K; ++k)
            if (active[k]) W += w[k];
        if (W <= 0.0) break;
        bool capped = false;
        for (size_t k = 0; k < K; ++k)
            if (active[k] && x[k] + rem * w[k] / W >= cap[k]) {
                rem -= cap[k] - x[k];
                x[k] = cap[k];
                active[k] = false;
                capped = true;
            }
        if (!capped) {
            for (size_t k = 0; k < K; ++k)
                if (active[k]) x[k] += rem * w[k] / W;
            rem = 0.0;
        }
    }
    return x;
}

struct Cell {
    int i, j;   // momentum bins of A and B (same species: i <= j)
};

struct SplitResult {
    std::vector<Cand> chosen;
    std::vector<int> chosen_cell, chosen_class;
    std::vector<double> class_total, class_target, weights;
    long cells_short = 0, pairs_short = 0, moved = 0, reuse_relaxed = 0;
    std::vector<long> reuse_hist;
};

const char* SPLIT_NAME[3] = {"train", "val", "test"};

}  // namespace

int main(int argc, char** argv) {
    Options o;
    try {
        o = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    const bool same = o.store_a == o.store_b;
    const int KMAX = o.max_class / 10;      // classes 0..KMAX are targeted
    const int b_lo = std::max(0, static_cast<int>(std::floor(o.pmin)));
    Store A, Bst;
    try {
        load_store(A, o.store_a, o.pmin, o.subsample);
        if (!same) load_store(Bst, o.store_b, o.pmin, o.subsample);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    Store& B = same ? A : Bst;
    // momentum cells
    std::vector<Cell> cells;
    std::vector<int> cell_of(NBIN * NBIN, -1);   // ordered (i, j) -> cell
    for (int i = b_lo; i < NBIN; ++i)
        for (int j = (same ? i : b_lo); j < NBIN; ++j) {
            cell_of[i * NBIN + j] = static_cast<int>(cells.size());
            if (same) cell_of[j * NBIN + i] = static_cast<int>(cells.size());
            cells.push_back({i, j});
        }
    const int NC = static_cast<int>(cells.size());
    logf("%s pairs, %d momentum cells (bins %d-%d), classes 0-%d %%, %ld pairs requested", same ? "same-species" : "two-species",
         NC, b_lo, NBIN - 1, o.max_class, o.pairs);
    std::string cmd = "mkdir -p '" + o.out + "'";
    if (std::system(cmd.c_str()) != 0) return 1;
    const double split_frac[3] = {0.70, 0.15, 0.15};
    std::FILE* fsum = std::fopen((o.out + "/summary.json").c_str(), "w");
    std::fprintf(fsum, "{\n \"store_a\": \"%s\", \"store_b\": \"%s\", \"same_species\": %s, \"pairs\": %ld, \"pmin\": %g,\n"
                       " \"max_class\": %d, \"k_store\": %d, \"reuse\": %d, \"class_weight_max\": %g, \"seed\": %llu,"
                       " \"subsample\": %g,\n \"splits\": {\n",
                 o.store_a.c_str(), o.store_b.c_str(), same ? "true" : "false", o.pairs, o.pmin, o.max_class, o.k_store,
                 o.reuse, o.class_weight_max, static_cast<unsigned long long>(o.seed), o.subsample);
    std::FILE* fpairs = std::fopen((o.out + "/pairs.csv").c_str(), "w");
    std::fprintf(fpairs, "split,pair,index_a,index_b,event_a,event_b,momentum_a,momentum_b,bin_a,bin_b,cells_a,cells_b,shared,jaccard,overlap\n");
    std::FILE* favail = std::fopen((o.out + "/availability.csv").c_str(), "w");
    std::fprintf(favail, "split,bin_a,bin_b,overlap,pairs\n");
    std::FILE* falloc = std::fopen((o.out + "/allocation.csv").c_str(), "w");
    std::fprintf(falloc, "split,bin_a,bin_b,overlap,available,stored,allocated,selected\n");
    long pair_id = 0;

    for (int s = 0; s < 3; ++s) {
        // the showers of this split
        std::vector<int32_t> rows, cols;
        for (size_t i = 0; i < A.event.size(); ++i)
            if (A.bin[i] >= 0 && A.split[i] == s) rows.push_back(static_cast<int32_t>(i));
        for (size_t i = 0; i < B.event.size(); ++i)
            if (B.bin[i] >= 0 && B.split[i] == s) cols.push_back(static_cast<int32_t>(i));
        const int nR = static_cast<int>(rows.size()), nCcol = static_cast<int>(cols.size());
        const unsigned long long expected = same ? static_cast<unsigned long long>(nR) * (nR - 1) / 2
                                                 : static_cast<unsigned long long>(nR) * nCcol;
        logf("%s: %d row and %d column showers, %llu pairs to enumerate", SPLIT_NAME[s], nR, nCcol, expected);
        int32_t *d_rows, *d_cols;
        CUDA_CHECK(cudaMalloc(&d_rows, std::max(1, nR) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cols, std::max(1, nCcol) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_rows, rows.data(), nR * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cols, cols.data(), nCcol * sizeof(int32_t), cudaMemcpyHostToDevice));
        // inverted indices of all column chunks
        const int nchunk = (nCcol + o.chunk - 1) / o.chunk;
        std::vector<int32_t*> d_cellptr(nchunk);
        std::vector<uint16_t*> d_list(nchunk);
        int32_t* d_cnt;
        CUDA_CHECK(cudaMalloc(&d_cnt, (NKEY + 1) * sizeof(int32_t)));
        for (int h = 0; h < nchunk; ++h) {
            const int base = h * o.chunk, len = std::min(o.chunk, nCcol - base);
            CUDA_CHECK(cudaMemset(d_cnt, 0, (NKEY + 1) * sizeof(int32_t)));
            count_keys<<<len, 128>>>(d_cols + base, len, B.d_ptr, B.d_key, d_cnt);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMalloc(&d_cellptr[h], (NKEY + 1) * sizeof(int32_t)));
            thrust::exclusive_scan(thrust::device, thrust::device_pointer_cast(d_cnt), thrust::device_pointer_cast(d_cnt) + NKEY + 1,
                                   thrust::device_pointer_cast(d_cellptr[h]));
            int32_t total = 0;
            CUDA_CHECK(cudaMemcpy(&total, d_cellptr[h] + NKEY, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMalloc(&d_list[h], std::max(1, total) * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_cnt, d_cellptr[h], (NKEY + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice));
            fill_keys<<<len, 128>>>(d_cols + base, len, B.d_ptr, B.d_key, d_cnt, d_list[h]);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const size_t smem = static_cast<size_t>(o.chunk) * sizeof(int) + NBIN * NCLS * sizeof(unsigned int) + NBIN * sizeof(unsigned int);
        CUDA_CHECK(cudaFuncSetAttribute(pair_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        CUDA_CHECK(cudaFuncSetAttribute(pair_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        // pass 1: exact counts by (bin of the row shower, bin of the column shower, class)
        unsigned long long* d_counts;
        CUDA_CHECK(cudaMalloc(&d_counts, NBIN * NBIN * NCLS * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_counts, 0, NBIN * NBIN * NCLS * sizeof(unsigned long long)));
        unsigned int *d_flags_a = nullptr, *d_flags_b = nullptr;
        if (o.count_only) {
            CUDA_CHECK(cudaMalloc(&d_flags_a, A.event.size() * NBIN * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_flags_a, 0, A.event.size() * NBIN * sizeof(unsigned int)));
            if (same) {
                d_flags_b = d_flags_a;
            } else {
                CUDA_CHECK(cudaMalloc(&d_flags_b, B.event.size() * NBIN * sizeof(unsigned int)));
                CUDA_CHECK(cudaMemset(d_flags_b, 0, B.event.size() * NBIN * sizeof(unsigned int)));
            }
        }
        for (int h = 0; h < nchunk; ++h) {
            const int base = h * o.chunk, len = std::min(o.chunk, nCcol - base);
            const int grid = same ? std::min(nR, base + len - 1) : nR;
            if (grid <= 0) continue;
            pair_kernel<false><<<grid, BLOCK, smem>>>(same, base, len, d_rows, A.d_ptr, A.d_key, A.d_ncell, A.d_bin, d_cols,
                                                      B.d_ncell, B.d_bin, d_cellptr[h], d_list[h], d_counts, nullptr, o.seed,
                                                      nullptr, nullptr, 0ull, d_flags_a, d_flags_b);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned long long> counts(NBIN * NBIN * NCLS);
        CUDA_CHECK(cudaMemcpy(counts.data(), d_counts, counts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        unsigned long long total = 0;
        for (auto c : counts) total += c;
        logf("%s pass 1: %llu pairs counted (expected %llu)%s", SPLIT_NAME[s], total, expected,
             total == expected ? "" : "  <-- MISMATCH");
        if (total != expected) return 3;
        // availability per (cell, class); the q table for pass 2
        std::vector<unsigned long long> avail(static_cast<size_t>(NC) * NCLS, 0ull);
        for (int i = 0; i < NBIN; ++i)
            for (int j = 0; j < NBIN; ++j) {
                const int c = cell_of[i * NBIN + j];
                if (c < 0) continue;
                for (int k = 0; k < NCLS; ++k) avail[static_cast<size_t>(c) * NCLS + k] += counts[(i * NBIN + j) * NCLS + k];
            }
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k < NCLS; ++k)
                std::fprintf(favail, "%s,%d,%d,%d,%llu\n", SPLIT_NAME[s], cells[c].i, cells[c].j, 10 * k,
                             avail[static_cast<size_t>(c) * NCLS + k]);
        if (o.count_only) {
            // distinct showers with at least one partner of a class, per (own bin, partner bin, class) and per (own bin,
            // class) over all partner bins; no candidates, no selection
            std::FILE* fpart = std::fopen((o.out + "/participation.csv").c_str(), s == 0 ? "w" : "a");
            if (s == 0) std::fprintf(fpart, "split,side,bin,partner_bin,overlap,showers\n");
            std::FILE* fany = std::fopen((o.out + "/participation_any.csv").c_str(), s == 0 ? "w" : "a");
            if (s == 0) std::fprintf(fany, "split,side,bin,overlap,showers\n");
            for (int side = 0; side < (same ? 1 : 2); ++side) {
                const std::vector<int32_t>& ids = side == 0 ? rows : cols;
                const Store& st = side == 0 ? A : B;
                std::vector<unsigned int> fl(st.event.size() * NBIN);
                CUDA_CHECK(cudaMemcpy(fl.data(), side == 0 ? d_flags_a : d_flags_b, fl.size() * sizeof(unsigned int),
                                      cudaMemcpyDeviceToHost));
                std::vector<long> per(static_cast<size_t>(NBIN) * NBIN * NCLS, 0), any(static_cast<size_t>(NBIN) * NCLS, 0);
                for (int32_t id : ids) {
                    const int bi = st.bin[id];
                    unsigned int all = 0u;
                    for (int j = 0; j < NBIN; ++j) {
                        const unsigned int f = fl[static_cast<size_t>(id) * NBIN + j];
                        all |= f;
                        for (int k = 0; k < NCLS; ++k)
                            if (f & (1u << k)) ++per[(static_cast<size_t>(bi) * NBIN + j) * NCLS + k];
                    }
                    for (int k = 0; k < NCLS; ++k)
                        if (all & (1u << k)) ++any[static_cast<size_t>(bi) * NCLS + k];
                }
                for (int i = 0; i < NBIN; ++i)
                    for (int k = 0; k < NCLS; ++k) {
                        std::fprintf(fany, "%s,%c,%d,%d,%ld\n", SPLIT_NAME[s], side == 0 ? 'A' : 'B', i, 10 * k,
                                     any[static_cast<size_t>(i) * NCLS + k]);
                        for (int j = 0; j < NBIN; ++j)
                            if (per[(static_cast<size_t>(i) * NBIN + j) * NCLS + k])
                                std::fprintf(fpart, "%s,%c,%d,%d,%d,%ld\n", SPLIT_NAME[s], side == 0 ? 'A' : 'B', i, j, 10 * k,
                                             per[(static_cast<size_t>(i) * NBIN + j) * NCLS + k]);
                    }
            }
            std::fclose(fpart);
            std::fclose(fany);
            logf("%s: participation written (count only)", SPLIT_NAME[s]);
            CUDA_CHECK(cudaFree(d_flags_a));
            if (!same) CUDA_CHECK(cudaFree(d_flags_b));
            for (int h = 0; h < nchunk; ++h) {
                CUDA_CHECK(cudaFree(d_cellptr[h]));
                CUDA_CHECK(cudaFree(d_list[h]));
            }
            CUDA_CHECK(cudaFree(d_cnt));
            CUDA_CHECK(cudaFree(d_counts));
            CUDA_CHECK(cudaFree(d_rows));
            CUDA_CHECK(cudaFree(d_cols));
            continue;
        }
        std::vector<float> q(NBIN * NBIN * NCLS, 0.f);
        double expect_out = 0.0;
        for (int i = 0; i < NBIN; ++i)
            for (int j = 0; j < NBIN; ++j) {
                const int c = cell_of[i * NBIN + j];
                if (c < 0) continue;
                for (int k = 0; k <= KMAX; ++k) {
                    const double av = static_cast<double>(avail[static_cast<size_t>(c) * NCLS + k]);
                    q[(i * NBIN + j) * NCLS + k] = av > 0 ? static_cast<float>(std::min(1.0, o.k_store / av)) : 0.f;
                }
            }
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k <= KMAX; ++k) expect_out += std::min<double>(o.k_store, avail[static_cast<size_t>(c) * NCLS + k]);
        // pass 2: the candidates
        const unsigned long long cap = static_cast<unsigned long long>(expect_out * 1.3) + 1000000ull;
        float* d_q;
        Cand* d_out;
        unsigned long long* d_nout;
        CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_out, cap * sizeof(Cand)));
        CUDA_CHECK(cudaMalloc(&d_nout, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_nout, 0, sizeof(unsigned long long)));
        for (int h = 0; h < nchunk; ++h) {
            const int base = h * o.chunk, len = std::min(o.chunk, nCcol - base);
            const int grid = same ? std::min(nR, base + len - 1) : nR;
            if (grid <= 0) continue;
            pair_kernel<true><<<grid, BLOCK, smem>>>(same, base, len, d_rows, A.d_ptr, A.d_key, A.d_ncell, A.d_bin, d_cols,
                                                     B.d_ncell, B.d_bin, d_cellptr[h], d_list[h], nullptr, d_q, o.seed, d_out,
                                                     d_nout, cap);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long nout = 0;
        CUDA_CHECK(cudaMemcpy(&nout, d_nout, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (nout > cap) {
            std::fprintf(stderr, "candidate buffer overflow: %llu > %llu\n", nout, cap);
            return 4;
        }
        std::vector<Cand> cand(nout);
        CUDA_CHECK(cudaMemcpy(cand.data(), d_out, nout * sizeof(Cand), cudaMemcpyDeviceToHost));
        logf("%s pass 2: %llu candidates stored (expected about %.0f)", SPLIT_NAME[s], nout, expect_out);
        for (int h = 0; h < nchunk; ++h) {
            CUDA_CHECK(cudaFree(d_cellptr[h]));
            CUDA_CHECK(cudaFree(d_list[h]));
        }
        CUDA_CHECK(cudaFree(d_cnt));
        CUDA_CHECK(cudaFree(d_counts));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_nout));
        CUDA_CHECK(cudaFree(d_rows));
        CUDA_CHECK(cudaFree(d_cols));

        // check the shared counts of a sample of candidates against a CPU set intersection
        {
            long bad = 0, checked = 0;
            const size_t stride = std::max<size_t>(1, cand.size() / 20000);
            for (size_t t = 0; t < cand.size(); t += stride) {
                const Cand& x = cand[t];
                const int32_t* ka = A.key.data() + A.ptr[x.a];
                const int32_t* kb = B.key.data() + B.ptr[x.b];
                const int na = A.ncell[x.a], nb = B.ncell[x.b];
                int I = 0;
                for (int u = 0, v = 0; u < na && v < nb;) {
                    if (ka[u] < kb[v]) ++u;
                    else if (ka[u] > kb[v]) ++v;
                    else { ++I; ++u; ++v; }
                }
                bad += (I != x.shared) || (na + nb - I != x.uni);
                ++checked;
            }
            logf("%s check: %ld of %ld candidate intersections differ from the CPU recount", SPLIT_NAME[s], bad, checked);
            if (bad) return 5;
        }

        // group the candidates by (cell, class), in a reproducible random order
        std::vector<std::vector<int>> group(static_cast<size_t>(NC) * NCLS);
        std::vector<double> key_of(cand.size());
        for (size_t t = 0; t < cand.size(); ++t) {
            const Cand& x = cand[t];
            const int c = cell_of[A.bin[x.a] * NBIN + B.bin[x.b]];
            const int k = (x.shared == 0 || x.uni <= 0) ? 0 : (10 * x.shared + x.uni - 1) / x.uni;
            group[static_cast<size_t>(c) * NCLS + k].push_back(static_cast<int>(t));
            key_of[t] = pair_uniform(o.seed ^ 0x51ED270B27ull, static_cast<uint32_t>(x.a), static_cast<uint32_t>(x.b));
        }
        for (auto& g : group) std::sort(g.begin(), g.end(), [&](int u, int v) { return key_of[u] < key_of[v]; });
        // pairs per momentum cell
        const long N = std::lround(o.pairs * split_frac[s]);
        std::vector<long> T(NC, N / NC);
        {
            std::vector<int> order(NC);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int u, int v) {
                return splitmix64(o.seed ^ (0x7000ull + 977ull * u + s)) < splitmix64(o.seed ^ (0x7000ull + 977ull * v + s));
            });
            for (long r = 0; r < N - (N / NC) * NC; ++r) T[order[r]] += 1;
        }
        // class weights: equal class totals as far as the candidates allow
        const int K = KMAX + 1;
        std::vector<std::vector<double>> capk(NC, std::vector<double>(K));
        std::vector<double> maxach(K, 0.0);
        double reachable = 0.0;
        for (int c = 0; c < NC; ++c) {
            double cs = 0.0;
            for (int k = 0; k < K; ++k) {
                capk[c][k] = static_cast<double>(group[static_cast<size_t>(c) * NCLS + k].size());
                maxach[k] += std::min<double>(T[c], capk[c][k]);
                cs += capk[c][k];
            }
            reachable += std::min<double>(T[c], cs);
        }
        std::vector<double> target(K, 0.0);
        {
            std::vector<bool> act(K, true);
            double rem = reachable;
            for (int it = 0; it < K; ++it) {
                int na = 0;
                for (int k = 0; k < K; ++k) na += act[k];
                if (!na) break;
                const double share = rem / na;
                bool changed = false;
                for (int k = 0; k < K; ++k)
                    if (act[k] && maxach[k] < share) {
                        target[k] = maxach[k];
                        rem -= maxach[k];
                        act[k] = false;
                        changed = true;
                    }
                if (!changed) {
                    for (int k = 0; k < K; ++k)
                        if (act[k]) target[k] = share;
                    break;
                }
            }
        }
        std::vector<double> w(K, 1.0);
        std::vector<std::vector<double>> x(NC);
        std::vector<double> tot(K);
        for (int it = 0; it < 2000; ++it) {
            std::fill(tot.begin(), tot.end(), 0.0);
            for (int c = 0; c < NC; ++c) {
                x[c] = waterfill(static_cast<double>(T[c]), w, capk[c]);
                for (int k = 0; k < K; ++k) tot[k] += x[c][k];
            }
            double dev = 0.0;
            for (int k = 0; k < K; ++k) dev = std::max(dev, std::fabs(tot[k] - target[k]) / std::max(1.0, target[k]));
            if (dev < 1e-4) break;
            double lg = 0.0;
            for (int k = 0; k < K; ++k) {
                if (tot[k] > 0 && target[k] > 0) w[k] *= std::pow(target[k] / tot[k], 0.7);
                lg += std::log(w[k]);
            }
            const double gm = std::exp(lg / K);
            for (int k = 0; k < K; ++k) w[k] = std::clamp(w[k] / gm, 1.0 / std::sqrt(o.class_weight_max), std::sqrt(o.class_weight_max));
        }

        double ipf_dev = 0.0;
        {
            for (int k = 0; k < K; ++k) ipf_dev = std::max(ipf_dev, std::fabs(tot[k] - target[k]) / std::max(1.0, target[k]));
            std::string ft;
            for (int k = 0; k < K; ++k) ft += (k ? ", " : "") + std::to_string(static_cast<long>(std::lround(tot[k])));
            logf("%s: fitted (fractional) class totals [%s], largest relative deviation from the targets %.2e", SPLIT_NAME[s],
                 ft.c_str(), ipf_dev);
        }
        // integer numbers per (cell, class) by systematic sampling: n[k] is floor or ceil of x[k], its expectation is
        // x[k], so the class totals stay unbiased also when a cell holds only a few pairs
        std::vector<std::vector<long>> n(NC, std::vector<long>(K, 0));
        for (int c = 0; c < NC; ++c) {
            double cum = 0.0;
            const double u0 = to_unit(splitmix64(o.seed ^ (0x9100ull + 131ull * c + 1000003ull * s)));
            double next = u0;
            for (int k = 0; k < K; ++k) {
                cum += x[c][k];
                while (next < cum - 1e-9) {
                    ++n[c][k];
                    next += 1.0;
                }
                n[c][k] = std::min<long>(n[c][k], static_cast<long>(capk[c][k]));
            }
        }

        // draw the pairs: scarce groups first; each shower at most --reuse times, relaxed if a group cannot be filled
        SplitResult res;
        std::vector<int> use_a(A.event.size(), 0), use_b_own(same ? 0 : B.event.size(), 0);
        std::vector<int>& use_b = same ? use_a : use_b_own;
        std::vector<std::pair<double, int>> gorder;
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k < K; ++k)
                if (n[c][k] > 0) gorder.push_back({capk[c][k] / n[c][k], c * NCLS + k});
        std::sort(gorder.begin(), gorder.end());
        std::vector<std::vector<long>> sel(NC, std::vector<long>(K, 0));
        std::vector<char> taken(cand.size(), 0);
        auto take_from = [&](int c, int k, long need, int limit) {
            long got = 0;
            for (int t : group[static_cast<size_t>(c) * NCLS + k]) {
                if (got >= need) break;
                if (taken[t]) continue;
                const Cand& y = cand[t];
                if (use_a[y.a] >= limit || use_b[y.b] >= limit) continue;
                taken[t] = 1;
                ++use_a[y.a];
                ++use_b[y.b];
                res.chosen.push_back(y);
                res.chosen_cell.push_back(c);
                res.chosen_class.push_back(k);
                ++got;
            }
            return got;
        };
        for (const auto& g : gorder) {
            const int c = g.second / NCLS, k = g.second % NCLS;
            long got = take_from(c, k, n[c][k], o.reuse);
            for (int limit = o.reuse + 1; got < n[c][k] && limit <= o.reuse + 3; ++limit) {
                const long more = take_from(c, k, n[c][k] - got, limit);
                res.reuse_relaxed += more;
                got += more;
            }
            if (got == 0) {   // coverage: every (momentum cell, class) that has candidates gets at least one pair
                const long more = take_from(c, k, 1, o.reuse + 8);
                res.reuse_relaxed += more;
                got += more;
            }
            sel[c][k] = got;
        }
        // cells that are still short: fill from the other classes of the same cell (momentum uniformity first), one pair
        // at a time from the class that is furthest below its target over the whole split
        std::vector<double> running(K, 0.0);
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k < K; ++k) running[k] += sel[c][k];
        for (int c = 0; c < NC; ++c) {
            long have = 0, capsum = 0;
            for (int k = 0; k < K; ++k) {
                have += sel[c][k];
                capsum += static_cast<long>(capk[c][k]);
            }
            const long want = std::min<long>(T[c], capsum);
            std::vector<bool> exhausted(K, false);
            while (have < want) {
                int best = -1;
                for (int k = 0; k < K; ++k)
                    if (!exhausted[k] && (best < 0 || target[k] - running[k] > target[best] - running[best])) best = k;
                if (best < 0) break;
                const long more = take_from(c, best, 1, o.reuse + 3);
                if (!more) {
                    exhausted[best] = true;
                    continue;
                }
                sel[c][best] += more;
                running[best] += more;
                have += more;
                res.moved += more;
            }
            if (have < T[c]) {
                ++res.cells_short;
                res.pairs_short += T[c] - have;
            }
        }
        res.class_total.assign(K, 0.0);
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k < K; ++k) res.class_total[k] += sel[c][k];
        long maxuse = 0;
        for (int u : use_a) maxuse = std::max<long>(maxuse, u);
        for (int u : use_b) maxuse = std::max<long>(maxuse, u);
        res.reuse_hist.assign(maxuse + 1, 0);
        for (size_t i = 0; i < A.event.size(); ++i)
            if (A.bin[i] >= 0 && A.split[i] == s) ++res.reuse_hist[use_a[i]];
        if (!same)
            for (size_t i = 0; i < B.event.size(); ++i)
                if (B.bin[i] >= 0 && B.split[i] == s) ++res.reuse_hist[use_b[i]];
        // outputs
        for (int c = 0; c < NC; ++c)
            for (int k = 0; k < K; ++k)
                std::fprintf(falloc, "%s,%d,%d,%d,%llu,%zu,%.4f,%ld\n", SPLIT_NAME[s], cells[c].i, cells[c].j, 10 * k,
                             avail[static_cast<size_t>(c) * NCLS + k], group[static_cast<size_t>(c) * NCLS + k].size(), x[c][k], sel[c][k]);
        // A/B order: random for same-species pairs (the lower index is not always A)
        std::vector<size_t> ord(res.chosen.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t u, size_t v) {
            return pair_uniform(o.seed ^ 0xC0FFEEull, res.chosen[u].a, res.chosen[u].b) <
                   pair_uniform(o.seed ^ 0xC0FFEEull, res.chosen[v].a, res.chosen[v].b);
        });
        for (size_t r : ord) {
            Cand y = res.chosen[r];
            const Store* SA = &A;
            const Store* SB = &B;
            if (same && (splitmix64(o.seed ^ 0xAB0ull ^ ((static_cast<uint64_t>(y.a) << 32) | static_cast<uint32_t>(y.b))) & 1ull))
                std::swap(y.a, y.b);
            const double J = y.uni > 0 ? static_cast<double>(y.shared) / y.uni : 0.0;
            std::fprintf(fpairs, "%s,%ld,%d,%d,%lld,%lld,%.6f,%.6f,%d,%d,%d,%d,%d,%.6f,%d\n", SPLIT_NAME[s], pair_id++, y.a, y.b,
                         static_cast<long long>(SA->event[y.a]), static_cast<long long>(SB->event[y.b]), SA->p[y.a], SB->p[y.b],
                         SA->bin[y.a], SB->bin[y.b], SA->ncell[y.a], SB->ncell[y.b], y.shared, J, 10 * res.chosen_class[r]);
        }
        logf("%s: %zu pairs selected (target %ld); short cells %ld (%ld pairs), moved between classes %ld, beyond the reuse "
             "limit %ld",
             SPLIT_NAME[s], res.chosen.size(), N, res.cells_short, res.pairs_short, res.moved, res.reuse_relaxed);
        std::string ct, tg, ww, rh;
        for (int k = 0; k < K; ++k) {
            ct += (k ? ", " : "") + std::to_string(static_cast<long>(res.class_total[k]));
            tg += (k ? ", " : "") + std::to_string(static_cast<long>(std::lround(target[k])));
            char buf[32];
            std::snprintf(buf, sizeof buf, "%s%.4g", k ? ", " : "", w[k]);
            ww += buf;
        }
        for (size_t u = 0; u < res.reuse_hist.size(); ++u) rh += (u ? ", " : "") + std::to_string(res.reuse_hist[u]);
        logf("%s: class totals [%s] (targets [%s]), class weights [%s]; showers used 0, 1, 2, ... times: [%s]", SPLIT_NAME[s],
             ct.c_str(), tg.c_str(), ww.c_str(), rh.c_str());
        std::fprintf(fsum,
                     "  \"%s\": {\"row_showers\": %d, \"column_showers\": %d, \"pairs_enumerated\": %llu, \"candidates\": %llu,"
                     " \"selected\": %zu, \"target\": %ld, \"cells_short\": %ld, \"pairs_short\": %ld, \"moved\": %ld,"
                     " \"beyond_reuse\": %ld,\n   \"class_totals\": [%s], \"class_targets\": [%s], \"class_weights\": [%s],"
                     " \"reuse_histogram\": [%s]}%s\n",
                     SPLIT_NAME[s], nR, nCcol, expected, nout, res.chosen.size(), N, res.cells_short, res.pairs_short, res.moved,
                     res.reuse_relaxed, ct.c_str(), tg.c_str(), ww.c_str(), rh.c_str(), s < 2 ? "," : "");
    }
    std::fprintf(fsum, " }\n}\n");
    std::fclose(fsum);
    std::fclose(fpairs);
    std::fclose(favail);
    std::fclose(falloc);
    logf("written to %s", o.out.c_str());
    return 0;
}
