// The 2M A+B pair sets of particle issue #5, generated on the GPU: one set of --pairs pairs per species combination,
// balanced over the overlap classes 0 / 10 / 20 / 30 / 40+ % and the momentum combinations by the issue's rules.
//
// Inputs: one shower store per species, written by lib/scripts/pairs2m_store.py (event_number.npy int64, momentum.npy
// float64, bin.npy int8, cx.npy / cy.npy float32 in mm, ptr.npy int64, key.npy int32 = tower * 64 + layer, strictly
// increasing per shower; one tower dictionary for all species). Momentum bin: the source CSV's incoming_momentum_bin,
// 0-based (bin i of the issue is b = i - 1). Overlap: cell Jaccard index J = |A ∩ B| / |A ∪ B| over the hit cells,
// a cell being a position (tower, layer); class 0 for J = 0, otherwise ceil(10 J) · 10 %, and "40" stands for every
// J > 30 % (40%+). Momentum combinations: (i, j), i <= j, for one species (3240); ordered (i, j) for two
// species (6400), A being the first species of the dataset.
//
// The issue's rules:
//  1. Event-level split train / val / test, per momentum bin 70 / 15 / 15 % (17 500 / 3 750 / 3 750 of 25 000);
//     pairs only inside a set. The 30 and 40+ pairs are chosen first, from all events, and split 70 / 15 / 15 % at
//     pair level; both events of a pair are in the pair's set.
//  2. Class order 40+, 30, 20, 10, 0: a class's target is the budget not yet given out divided by the classes left;
//     a class with fewer pairs gives all of them.
//  3. Classes 0, 10, 20: the same number q = ceil((N - S30 - S40) / (3 NC)) per combination, split
//     q_val = q_test = round(0.15 q), q_train = q - 2 q_val. Classes 30 and 40+: round robin over the combinations,
//     one pair per combination per round while candidates last.
//  4. Combinations with fewer 20 % pairs than q_s give all of them; the deficit goes to the other combinations, at
//     most floor(1.5 q_s) each (applied in the same way to 10 % and 0 % if they ever run short).
//  5. Reuse without a limit, but inside a combination the pair whose events were used least so far comes first
//     (key: uses of the more-used event of the pair, then the sum of both, then a fixed random number).
//  6. Exact total: the surplus of rounding q up is taken from class 0, split 70 / 15 / 15 % over the sets and spread
//     over the combinations.
// Our choices, also written to the outputs:
//  - one event split per species, shared by all datasets: an event is in the same set in every dataset;
//  - --split-mode random (default): the events of every momentum bin in a fixed hash order, the first 15 % to val,
//    the next 15 % to test, the rest to train, so train, val and test are samples of the same distribution. A rare pair
//    goes to a set only if both showers are in it; the 40+ pairs crowd onto few showers, so val and test get fewer of
//    them than 15 % of the class and train takes the rest of the class target (rule 2 before the 70 / 15 / 15 split);
//  - --split-mode tiles: the split follows the showers' impact tiles (the unweighted centroid of a shower's cells in a
//    square tile of --tile-mm, 300 mm), dealt so that the showers and every dataset's 40+ candidate pairs are split
//    70 / 15 / 15 %; val and test then come from detector regions not seen in training (a spatial holdout). Showers that overlap sit at nearly the same place, so most rare pairs
//    have both showers in one set; a pair across two sets is never used. The exact bin quotas are reached at the end
//    by moving showers that are in no rare pair;
//  - the rare classes: every set runs its own round robin over the combinations up to its share (70 / 15 / 15 %) of
//    the class target, taking pairs whose two showers are both in that set and whose bins still have room in the
//    set's quota; datasets take turns in every round, in a rotating order. If a set runs out of pairs, the others
//    continue until the class target is reached or no pair is left.
//
//     plan_pairs --store proton=DIR [--store pion=DIR ...] --datasets proton:proton,proton:pion,... --out DIR
//                [--pairs 2000000] [--split-mode random|tiles] [--tile-mm 300] [--seed 20261206] [--k-rare 4000]
//                [--store-all 20000000] [--k-common-mult 8] [--k-common-min 64] [--chunk 24576] [--subsample 1]
// Outputs in --out: <dataset>/pairs.csv, allocation.csv, summary.json; events_<split state>.csv; plan.log is the
// caller's redirect.

#include "common.cuh"

#include <array>
#include <functional>
#include <map>
#include <memory>

namespace {

constexpr int NC5 = 5;   // classes 0, 10, 20, 30, 40+
const char* SET_NAME[3] = {"train", "val", "test"};
const double SET_FRAC[3] = {0.70, 0.15, 0.15};

inline int cls5(int k) { return k < 4 ? k : 4; }
inline int class_of(int I, int U) { return (I == 0 || U <= 0) ? 0 : (10 * I + U - 1) / U; }

// n split as the issue does: val = test = round(0.15 n), train = the rest
void split3(long n, long out[3]) {
    const long v = std::lround(0.15 * static_cast<double>(n));
    out[1] = v;
    out[2] = v;
    out[0] = n - 2 * v;
}

uint64_t name_hash(const std::string& s) {   // FNV-1a
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

// ------------------------------------------------------------------------------------------------------------ species
struct Species {
    std::string name, dir;
    std::vector<int64_t> event, ptr;
    std::vector<double> p;
    std::vector<int32_t> key, ncell;
    std::vector<int8_t> bin;      // 0..79; -1: not in the --subsample
    std::vector<int32_t> used;    // the showers in use, in store order
    std::vector<float> cx, cy;    // unweighted centroid of the cells, mm
    std::vector<int8_t> pre;      // the set of the shower's impact tile; -1 for showers not in use
    int64_t* d_ptr = nullptr;
    int32_t* d_key = nullptr;
    int32_t* d_ncell = nullptr;
    int8_t* d_bin = nullptr;
};

void load_species(Species& s, const std::string& name, const std::string& dir, double subsample) {
    s.name = name;
    s.dir = dir;
    s.event = read_npy<int64_t>(dir + "/event_number.npy", "<i8");
    s.p = read_npy<double>(dir + "/momentum.npy", "<f8");
    s.ptr = read_npy<int64_t>(dir + "/ptr.npy", "<i8");
    s.key = read_npy<int32_t>(dir + "/key.npy", "<i4");
    s.cx = read_npy<float>(dir + "/cx.npy", "<f4");
    s.cy = read_npy<float>(dir + "/cy.npy", "<f4");
    const std::vector<int8_t> bins = read_npy<int8_t>(dir + "/bin.npy", "|i1");
    const size_t n = s.event.size();
    if (s.p.size() != n || s.ptr.size() != n + 1 || s.ptr[0] != 0 || static_cast<size_t>(s.ptr[n]) != s.key.size() || s.cx.size() != n ||
        s.cy.size() != n || bins.size() != n)
        throw std::runtime_error(dir + ": inconsistent array lengths");
    if (n >= static_cast<size_t>(INT32_MAX)) throw std::runtime_error(dir + ": too many showers");
    s.ncell.resize(n);
    s.bin.resize(n);
    s.pre.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
        const int64_t m = s.ptr[i + 1] - s.ptr[i];
        if (m <= 0) throw std::runtime_error(dir + ": a shower without cells");
        s.ncell[i] = static_cast<int32_t>(m);
        for (int64_t j = s.ptr[i]; j < s.ptr[i + 1]; ++j)
            if (s.key[j] < 0 || s.key[j] >= NKEY || (j > s.ptr[i] && s.key[j] <= s.key[j - 1]))
                throw std::runtime_error(dir + ": cell keys out of range or not strictly increasing");
        if (!std::isfinite(s.p[i]) || s.p[i] < 0.0) throw std::runtime_error(dir + ": bad momentum");
        const int b = bins[i];
        if (b < 0 || b >= NBIN || std::fabs(s.p[i] - (b + 0.5)) > 0.5 + 1e-4) throw std::runtime_error(dir + ": a bin off its momentum");
        const bool keep = subsample >= 1.0 || to_unit(splitmix64(static_cast<uint64_t>(s.event[i]) ^ 0xA5A5A5A5ull)) < subsample;
        s.bin[i] = keep ? static_cast<int8_t>(b) : static_cast<int8_t>(-1);
        if (keep) s.used.push_back(static_cast<int32_t>(i));
    }
    std::vector<int64_t> ev(s.event);
    std::sort(ev.begin(), ev.end());
    if (std::adjacent_find(ev.begin(), ev.end()) != ev.end()) throw std::runtime_error(dir + ": repeated event numbers");
    CUDA_CHECK(cudaMalloc(&s.d_ptr, s.ptr.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&s.d_key, s.key.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_ncell, n * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&s.d_bin, n * sizeof(int8_t)));
    CUDA_CHECK(cudaMemcpy(s.d_ptr, s.ptr.data(), s.ptr.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_key, s.key.data(), s.key.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_ncell, s.ncell.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.d_bin, s.bin.data(), n * sizeof(int8_t), cudaMemcpyHostToDevice));
    logf("species %s: %zu showers (%zu used), %zu cells, from %s", name.c_str(), n, s.used.size(), s.key.size(), dir.c_str());
}

// Random split: per species and momentum bin, the showers in a fixed hash order; the first round(0.15 n) to val, the
// next round(0.15 n) to test, the rest to train (exactly the bin quotas).
void random_sets(std::map<std::string, std::unique_ptr<Species>>& species, uint64_t seed) {
    for (auto& [name, sp] : species) {
        std::vector<std::vector<int32_t>> by_bin(NBIN);
        for (int32_t i : sp->used) by_bin[sp->bin[i]].push_back(i);
        long n_set[3] = {};
        for (auto& v : by_bin) {
            std::sort(v.begin(), v.end(), [&](int32_t x, int32_t y) {
                return splitmix64(seed ^ static_cast<uint64_t>(sp->event[x])) < splitmix64(seed ^ static_cast<uint64_t>(sp->event[y]));
            });
            long q[3];
            split3(static_cast<long>(v.size()), q);
            for (size_t r = 0; r < v.size(); ++r) {
                const int s = static_cast<long>(r) < q[1] ? 1 : (static_cast<long>(r) < q[1] + q[2] ? 2 : 0);
                sp->pre[v[r]] = static_cast<int8_t>(s);
                ++n_set[s];
            }
        }
        logf("random split %s: %ld / %ld / %ld showers to train / val / test", name.c_str(), n_set[0], n_set[1], n_set[2]);
    }
}

// -------------------------------------------------------------------------------------------------------- split state
// The set of every shower of one species, and the quotas per momentum bin.
struct SplitState {
    std::string label;
    Species* sp = nullptr;
    std::vector<int8_t> set;   // -1: no set yet, 0 train, 1 val, 2 test
    long nbin[NBIN] = {}, quota[NBIN][3] = {}, assigned[NBIN][3] = {};
    long moved = 0;

    void init(const std::string& l, Species* s) {
        label = l;
        sp = s;
        set.assign(s->event.size(), -1);
        for (int32_t i : s->used) ++nbin[s->bin[i]];
        for (int b = 0; b < NBIN; ++b) split3(nbin[b], quota[b]);
    }
    bool can(int32_t e, int s, long need = 1) const {
        if (set[e] >= 0) return set[e] == s;
        if (sp->pre[e] != s) return false;
        const int b = sp->bin[e];
        return assigned[b][s] + need <= quota[b][s];
    }
    void put(int32_t e, int s) {
        if (set[e] >= 0) return;
        set[e] = static_cast<int8_t>(s);
        ++assigned[sp->bin[e]][s];
    }
};

// ------------------------------------------------------------------------------------------------------- enumeration
// Every pair of rows x cols (same species: rows == cols, and only pairs i < j by list position) is classified on the
// GPU. Pass 1 fills counts by (bin of the row shower, bin of the column shower, class 0..10) and checks the total.
// With make_q, the counts give the keep-probability table and pass 2 returns the kept candidates, whose shared cells
// are then recounted on the CPU for a sample.
using MakeQ = std::function<std::vector<float>(const std::vector<unsigned long long>&, double&)>;

void enumerate(const Species& A, const Species& B, bool same, const std::vector<int32_t>& rows,
               const std::vector<int32_t>& cols, int chunk, uint64_t seed, const std::string& what,
               std::vector<unsigned long long>& counts, const MakeQ& make_q, std::vector<Cand>* cand) {
    const int nR = static_cast<int>(rows.size()), nC = static_cast<int>(cols.size());
    if (same && rows != cols) throw std::logic_error("same-species enumeration needs rows == cols");
    const unsigned long long expected = same ? static_cast<unsigned long long>(nR) * (nR > 0 ? nR - 1 : 0) / 2
                                             : static_cast<unsigned long long>(nR) * nC;
    counts.assign(static_cast<size_t>(NBIN) * NBIN * NCLS, 0ull);
    if (cand) cand->clear();
    if (expected == 0) {
        logf("%s: no pairs", what.c_str());
        if (make_q) {
            double e = 0.0;
            make_q(counts, e);
        }
        return;
    }
    int32_t *d_rows, *d_cols;
    CUDA_CHECK(cudaMalloc(&d_rows, nR * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cols, nC * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_rows, rows.data(), nR * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cols, cols.data(), nC * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int nchunk = (nC + chunk - 1) / chunk;
    std::vector<int32_t*> d_cellptr(nchunk);
    std::vector<uint16_t*> d_list(nchunk);
    int32_t* d_cnt;
    CUDA_CHECK(cudaMalloc(&d_cnt, (NKEY + 1) * sizeof(int32_t)));
    for (int h = 0; h < nchunk; ++h) {
        const int base = h * chunk, len = std::min(chunk, nC - base);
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
    const size_t smem = static_cast<size_t>(chunk) * sizeof(int) + NBIN * NCLS * sizeof(unsigned int) + NBIN * sizeof(unsigned int);
    CUDA_CHECK(cudaFuncSetAttribute(pair_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    CUDA_CHECK(cudaFuncSetAttribute(pair_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    unsigned long long* d_counts;
    CUDA_CHECK(cudaMalloc(&d_counts, counts.size() * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_counts, 0, counts.size() * sizeof(unsigned long long)));
    for (int h = 0; h < nchunk; ++h) {
        const int base = h * chunk, len = std::min(chunk, nC - base);
        const int grid = same ? std::min(nR, base + len - 1) : nR;
        if (grid <= 0) continue;
        pair_kernel<false><<<grid, BLOCK, smem>>>(same, base, len, d_rows, A.d_ptr, A.d_key, A.d_ncell, A.d_bin, d_cols, B.d_ncell,
                                                  B.d_bin, d_cellptr[h], d_list[h], d_counts, nullptr, seed, nullptr, nullptr, 0ull);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(counts.data(), d_counts, counts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    unsigned long long total = 0;
    for (auto c : counts) total += c;
    logf("%s pass 1: %llu pairs counted (expected %llu)%s", what.c_str(), total, expected, total == expected ? "" : "  <-- MISMATCH");
    if (total != expected) throw std::runtime_error("pair count mismatch");
    if (make_q && cand) {
        double expect_out = 0.0;
        const std::vector<float> q = make_q(counts, expect_out);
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
            const int base = h * chunk, len = std::min(chunk, nC - base);
            const int grid = same ? std::min(nR, base + len - 1) : nR;
            if (grid <= 0) continue;
            pair_kernel<true><<<grid, BLOCK, smem>>>(same, base, len, d_rows, A.d_ptr, A.d_key, A.d_ncell, A.d_bin, d_cols, B.d_ncell,
                                                     B.d_bin, d_cellptr[h], d_list[h], nullptr, d_q, seed, d_out, d_nout, cap);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long nout = 0;
        CUDA_CHECK(cudaMemcpy(&nout, d_nout, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (nout > cap) throw std::runtime_error("candidate buffer overflow");
        cand->resize(nout);
        CUDA_CHECK(cudaMemcpy(cand->data(), d_out, nout * sizeof(Cand), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_nout));
        // the kernel's shared counts of a sample of candidates against a CPU set intersection
        long bad = 0, checked = 0;
        const size_t stride = std::max<size_t>(1, cand->size() / 20000);
        for (size_t t = 0; t < cand->size(); t += stride) {
            const Cand& x = (*cand)[t];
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
        logf("%s pass 2: %llu candidates kept (expected about %.0f); CPU recount differs for %ld of %ld", what.c_str(), nout,
             expect_out, bad, checked);
        if (bad) throw std::runtime_error("shared-cell recount mismatch");
    }
    for (int h = 0; h < nchunk; ++h) {
        CUDA_CHECK(cudaFree(d_cellptr[h]));
        CUDA_CHECK(cudaFree(d_list[h]));
    }
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_rows));
    CUDA_CHECK(cudaFree(d_cols));
}

// ----------------------------------------------------------------------------------------------------------- datasets
struct Cell {
    int i, j;
};

struct Pick {
    int32_t a, b, shared, uni, cell;
    int8_t cls, set;
};

// heap entry; the heap keeps the least-used pair on top (key: uses of the more-used event, sum of uses, random)
struct Entry {
    uint32_t mx, sm, rnd;
    int32_t idx;
};
inline bool after(const Entry& x, const Entry& y) {
    if (x.mx != y.mx) return x.mx > y.mx;
    if (x.sm != y.sm) return x.sm > y.sm;
    return x.rnd > y.rnd;
}

struct Dataset {
    std::string name;
    Species* A = nullptr;
    Species* B = nullptr;
    bool same = false;
    SplitState* SA = nullptr;
    SplitState* SB = nullptr;
    uint64_t seed = 0;
    std::vector<Cell> cells;
    std::vector<int> cell_of;   // ordered (bin A, bin B) -> combination
    int NC = 0;
    std::vector<unsigned long long> all_avail;   // (combination, class) over all events, no split
    std::vector<unsigned long long> rare_stored;
    bool rare_all[NC5] = {};
    std::vector<Cand> rare;
    std::vector<int8_t> rare_cls;
    std::vector<int32_t> rare_cell;
    std::vector<char> rare_taken;
    std::vector<std::vector<Entry>> heap;   // (rare class 3/4, combination, set)
    std::vector<char> dead;                 // (rare class 3/4, combination, set): no qualifying candidate left
    std::vector<int32_t> use_a_own, use_b_own;
    int32_t* use_a = nullptr;
    int32_t* use_b = nullptr;
    std::vector<Pick> picks;
    long class_target[NC5] = {}, target[NC5][3] = {}, chosen[NC5][3] = {};
    long q = 0, qs[3] = {}, surplus = 0, surplus_s[3] = {};
    std::vector<unsigned long long> set_avail[3], set_stored[3];   // (combination, class) inside a set
    std::vector<long> set_target[3], set_chosen[3];               // (combination, class)
    long short_cells[NC5][3] = {}, deficit[NC5][3] = {}, moved[NC5][3] = {}, unfilled[NC5][3] = {};
    long rare_left_ok[NC5] = {}, rare_left_conflict[NC5] = {}, cross_set[NC5] = {};

    size_t hidx(int k5, int c, int s) const { return (static_cast<size_t>(k5 - 3) * NC + c) * 3 + s; }
    bool pair_can(int32_t a, int32_t b, int s) const {
        if (SA == SB && SA->set[a] < 0 && SA->set[b] < 0 && A->bin[a] == A->bin[b]) return SA->can(a, s, 2);
        return SA->can(a, s) && SB->can(b, s);
    }
};

void setup_cells(Dataset& d) {
    d.cell_of.assign(NBIN * NBIN, -1);
    for (int i = 0; i < NBIN; ++i)
        for (int j = (d.same ? i : 0); j < NBIN; ++j) {
            d.cell_of[i * NBIN + j] = static_cast<int>(d.cells.size());
            if (d.same) d.cell_of[j * NBIN + i] = static_cast<int>(d.cells.size());
            d.cells.push_back({i, j});
        }
    d.NC = static_cast<int>(d.cells.size());
}

std::vector<int> cell_order(const Dataset& d, uint64_t salt) {
    std::vector<int> o(d.NC);
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(), [&](int u, int v) {
        return splitmix64(d.seed ^ salt ^ (0x100000001b3ull * (u + 1))) < splitmix64(d.seed ^ salt ^ (0x100000001b3ull * (v + 1)));
    });
    return o;
}

// (bin, bin, class 0..10) counts -> (combination, class 0..4)
std::vector<unsigned long long> by_cell(const Dataset& d, const std::vector<unsigned long long>& counts) {
    std::vector<unsigned long long> out(static_cast<size_t>(d.NC) * NC5, 0ull);
    for (int i = 0; i < NBIN; ++i)
        for (int j = 0; j < NBIN; ++j) {
            const int c = d.cell_of[i * NBIN + j];
            if (c < 0) continue;
            for (int k = 0; k < NCLS; ++k) out[static_cast<size_t>(c) * NC5 + cls5(k)] += counts[(static_cast<size_t>(i) * NBIN + j) * NCLS + k];
        }
    return out;
}

struct Options {
    std::vector<std::pair<std::string, std::string>> stores, datasets;
    std::string out;
    long pairs = 2000000;
    double tile_mm = 300.0;
    bool tiles = false;
    uint64_t seed = 20261206;
    int k_rare = 4000;
    long store_all = 20000000;
    int k_common_mult = 8, k_common_min = 64;
    int chunk = 24576;
    double subsample = 1.0;
};

std::vector<std::string> split_list(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        const size_t b = s.find(sep, a);
        out.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--store") {
            const auto kv = split_list(val(), '=');
            if (kv.size() != 2) throw std::runtime_error("--store wants NAME=DIR");
            o.stores.push_back({kv[0], kv[1]});
        } else if (k == "--datasets") {
            for (const auto& ds : split_list(val(), ',')) {
                const auto ab = split_list(ds, ':');
                if (ab.size() != 2) throw std::runtime_error("--datasets wants A:B,A:B,...");
                o.datasets.push_back({ab[0], ab[1]});
            }
        } else if (k == "--out") o.out = val();
        else if (k == "--pairs") o.pairs = std::stol(val());
        else if (k == "--split-mode") {
            const std::string v = val();
            if (v != "random" && v != "tiles") throw std::runtime_error("--split-mode is random or tiles");
            o.tiles = v == "tiles";
        } else if (k == "--tile-mm") {
            o.tile_mm = std::stod(val());
            if (!(o.tile_mm > 0)) throw std::runtime_error("--tile-mm must be positive");
        } else if (k == "--seed") o.seed = std::stoull(val());
        else if (k == "--k-rare") o.k_rare = std::stoi(val());
        else if (k == "--store-all") o.store_all = std::stol(val());
        else if (k == "--k-common-mult") o.k_common_mult = std::stoi(val());
        else if (k == "--k-common-min") o.k_common_min = std::stoi(val());
        else if (k == "--chunk") o.chunk = std::stoi(val());
        else if (k == "--subsample") o.subsample = std::stod(val());
        else throw std::runtime_error("unknown option " + k);
    }
    if (o.stores.empty() || o.datasets.empty() || o.out.empty()) throw std::runtime_error("--store, --datasets and --out are required");
    if (o.chunk < 1024 || o.chunk > 49152) throw std::runtime_error("--chunk must be in [1024, 49152]");
    return o;
}

std::string short_name(const std::string& s) {
    if (s == "proton") return "p";
    if (s == "pion") return "pi";
    if (s == "electron") return "e";
    return s;
}

// ------------------------------------------------------------------------------------------------------------- tiles
// The preliminary set of every shower in use: the set of its impact tile (the --tile-mm square holding the unweighted
// centroid of its cells); one map for all species, so showers of different species at the same place share
// a set. The tiles are dealt in a fixed random order, each to the set that brings these shares closest to
// 70 / 15 / 15 %: the showers, and for every dataset the ends of its 40+ candidate pairs, which crowd into a few places
// (each dataset counted on its own, so the rare pairs of every dataset are split 70 / 15 / 15 % as well as possible).
int64_t tile_of(const Species& s, int32_t i, double T) {
    const int64_t tx = static_cast<int64_t>(std::floor(s.cx[i] / T)), ty = static_cast<int64_t>(std::floor(s.cy[i] / T));
    return tx * 4096 + ty;
}

struct TileInfo {
    long tiles[3] = {}, showers[3] = {};
};

TileInfo tile_sets(std::map<std::string, std::unique_ptr<Species>>& species, const std::vector<Dataset*>& ds, double T, uint64_t seed) {
    const size_t M = 1 + ds.size();                     // measures: showers, then the 40+ ends of every dataset
    std::map<int64_t, std::vector<double>> pop;
    for (auto& [n, sp] : species)
        for (int32_t i : sp->used) {
            auto& v = pop[tile_of(*sp, i, T)];
            v.resize(M, 0.0);
            v[0] += 1.0;
        }
    for (size_t di = 0; di < ds.size(); ++di) {
        const Dataset* d = ds[di];
        for (size_t t = 0; t < d->rare.size(); ++t)
            if (d->rare_cls[t] == 4) {
                pop[tile_of(*d->A, d->rare[t].a, T)][1 + di] += 1.0;
                pop[tile_of(*d->B, d->rare[t].b, T)][1 + di] += 1.0;
            }
    }
    std::vector<double> total(M, 0.0);
    for (const auto& [t, v] : pop)
        for (size_t m = 0; m < M; ++m) total[m] += v[m];
    std::vector<int64_t> tiles;
    for (const auto& [t, v] : pop) tiles.push_back(t);
    std::sort(tiles.begin(), tiles.end(), [&](int64_t u, int64_t v) {
        return splitmix64(seed ^ static_cast<uint64_t>(u)) < splitmix64(seed ^ static_cast<uint64_t>(v));
    });
    std::map<int64_t, int8_t> set_of;
    std::vector<std::array<double, 3>> dealt(M, {0.0, 0.0, 0.0});
    std::vector<double> sofar(M, 0.0);
    TileInfo info;
    for (int64_t t : tiles) {
        const auto& v = pop[t];
        for (size_t m = 0; m < M; ++m) sofar[m] += v[m];
        int best = 0;
        double best_cost = 1e300;
        for (int s = 0; s < 3; ++s) {
            double cost = 0.0;
            for (int s2 = 0; s2 < 3; ++s2)
                for (size_t m = 0; m < M; ++m) {
                    if (total[m] <= 0) continue;
                    const double got = dealt[m][s2] + (s2 == s ? v[m] : 0.0);
                    const double dev = (got - SET_FRAC[s2] * sofar[m]) / total[m];
                    cost += dev * dev;
                }
            if (cost < best_cost) {
                best_cost = cost;
                best = s;
            }
        }
        set_of[t] = static_cast<int8_t>(best);
        for (size_t m = 0; m < M; ++m) dealt[m][best] += v[m];
        ++info.tiles[best];
    }
    for (int s = 0; s < 3; ++s) info.showers[s] = std::lround(dealt[0][s]);
    for (auto& [n, sp] : species)
        for (int32_t i : sp->used) sp->pre[i] = set_of[tile_of(*sp, i, T)];
    logf("impact tiles of %.0f x %.0f mm: %zu tiles, %ld / %ld / %ld to train / val / test with %ld / %ld / %ld showers", T, T,
         tiles.size(), info.tiles[0], info.tiles[1], info.tiles[2], info.showers[0], info.showers[1], info.showers[2]);
    for (size_t di = 0; di < ds.size(); ++di)
        if (total[1 + di] > 0)
            logf("  %s: ends of 40+ candidate pairs in train / val / test %.1f / %.1f / %.1f %%", ds[di]->name.c_str(),
                 100.0 * dealt[1 + di][0] / total[1 + di], 100.0 * dealt[1 + di][1] / total[1 + di], 100.0 * dealt[1 + di][2] / total[1 + di]);
    return info;
}

// --------------------------------------------------------------------------------------------------- the rare classes
// All pairs of all events are counted; candidates of class 30 and 40+ are kept: all of them if the dataset has at
// most --store-all pairs of the class, otherwise about --k-rare per combination.
void rare_candidates(Dataset& d, const Options& o) {
    std::vector<unsigned long long> counts;
    MakeQ make_q = [&](const std::vector<unsigned long long>& cnt, double& expect) {
        d.all_avail = by_cell(d, cnt);
        unsigned long long tot[NC5] = {};
        for (int c = 0; c < d.NC; ++c)
            for (int k = 0; k < NC5; ++k) tot[k] += d.all_avail[static_cast<size_t>(c) * NC5 + k];
        for (int k = 3; k < NC5; ++k) d.rare_all[k] = tot[k] <= static_cast<unsigned long long>(o.store_all);
        std::vector<float> q(static_cast<size_t>(NBIN) * NBIN * NCLS, 0.f);
        expect = 0.0;
        for (int i = 0; i < NBIN; ++i)
            for (int j = 0; j < NBIN; ++j) {
                const int c = d.cell_of[i * NBIN + j];
                if (c < 0) continue;
                for (int k = 3; k < NCLS; ++k) {
                    const int k5 = cls5(k);
                    const double av = static_cast<double>(d.all_avail[static_cast<size_t>(c) * NC5 + k5]);
                    const double qq = d.rare_all[k5] ? 1.0 : (av > 0 ? std::min(1.0, o.k_rare / av) : 0.0);
                    const size_t t = (static_cast<size_t>(i) * NBIN + j) * NCLS + k;
                    q[t] = static_cast<float>(qq);
                    expect += cnt[t] * qq;
                }
            }
        return q;
    };
    std::vector<int32_t> rows = d.A->used, cols = d.B->used;
    enumerate(*d.A, *d.B, d.same, rows, cols, o.chunk, d.seed ^ 0x5A5Aull, d.name + " all events", counts, make_q, &d.rare);
    const size_t n = d.rare.size();
    d.rare_cls.resize(n);
    d.rare_cell.resize(n);
    d.rare_taken.assign(n, 0);
    d.rare_stored.assign(static_cast<size_t>(d.NC) * NC5, 0ull);
    for (size_t t = 0; t < n; ++t) {
        const Cand& x = d.rare[t];
        const int k5 = cls5(class_of(x.shared, x.uni));
        if (k5 < 3) throw std::logic_error("a kept candidate below class 30");
        const int c = d.cell_of[d.A->bin[x.a] * NBIN + d.B->bin[x.b]];
        d.rare_cls[t] = static_cast<int8_t>(k5);
        d.rare_cell[t] = c;
        ++d.rare_stored[static_cast<size_t>(c) * NC5 + k5];
    }
    for (int k = 3; k < NC5; ++k) {
        unsigned long long av = 0, st = 0;
        for (int c = 0; c < d.NC; ++c) {
            av += d.all_avail[static_cast<size_t>(c) * NC5 + k];
            st += d.rare_stored[static_cast<size_t>(c) * NC5 + k];
        }
        logf("%s class %d: %llu pairs over all events, %llu kept as candidates (%s)", d.name.c_str(), 10 * k, av, st,
             d.rare_all[k] ? "all" : "sampled per combination");
    }
}

// a candidate goes into the heap of the set of its two showers; pairs across two sets are counted and never used
void build_heaps(Dataset& d) {
    d.heap.assign(static_cast<size_t>(2) * d.NC * 3, {});
    d.dead.assign(static_cast<size_t>(2) * d.NC * 3, 0);
    for (size_t t = 0; t < d.rare.size(); ++t) {
        const Cand& x = d.rare[t];
        const int k5 = d.rare_cls[t], c = d.rare_cell[t];
        const int8_t sa = d.A->pre[x.a], sb = d.B->pre[x.b];
        if (sa != sb) {
            ++d.cross_set[k5];
            continue;
        }
        const uint32_t rnd = static_cast<uint32_t>(splitmix64(d.seed ^ 0xE17ull ^ ((static_cast<uint64_t>(x.a) << 32) | static_cast<uint32_t>(x.b))));
        d.heap[d.hidx(k5, c, sa)].push_back(Entry{0u, 0u, rnd, static_cast<int32_t>(t)});
    }
    for (auto& h : d.heap) std::make_heap(h.begin(), h.end(), after);
    for (int k = 3; k < NC5; ++k) {
        unsigned long long st = 0;
        for (int c = 0; c < d.NC; ++c) st += d.rare_stored[static_cast<size_t>(c) * NC5 + k];
        long per[3] = {};
        for (int c = 0; c < d.NC; ++c)
            for (int s = 0; s < 3; ++s) per[s] += static_cast<long>(d.heap[d.hidx(k, c, s)].size());
        logf("%s class %d: of %llu candidates %ld across two sets (%.1f %%); in train / val / test %ld / %ld / %ld", d.name.c_str(), 10 * k,
             st, d.cross_set[k], st ? 100.0 * d.cross_set[k] / st : 0.0, per[0], per[1], per[2]);
    }
}

bool take_rare(Dataset& d, int k5, int c, int s) {
    auto& h = d.heap[d.hidx(k5, c, s)];
    while (!h.empty()) {
        const Entry top = h.front();
        std::pop_heap(h.begin(), h.end(), after);
        h.pop_back();
        if (d.rare_taken[top.idx]) continue;
        const Cand& x = d.rare[top.idx];
        if (!d.pair_can(x.a, x.b, s)) continue;   // can never qualify for s again: sets are final, quotas only fill
        const uint32_t ua = static_cast<uint32_t>(d.use_a[x.a]), ub = static_cast<uint32_t>(d.use_b[x.b]);
        const Entry now{std::max(ua, ub), ua + ub, top.rnd, top.idx};
        if (after(now, top)) {   // used meanwhile: back with its present key
            h.push_back(now);
            std::push_heap(h.begin(), h.end(), after);
            continue;
        }
        d.rare_taken[top.idx] = 1;
        d.SA->put(x.a, s);
        d.SB->put(x.b, s);
        ++d.use_a[x.a];
        ++d.use_b[x.b];
        d.picks.push_back(Pick{x.a, x.b, x.shared, x.uni, c, static_cast<int8_t>(k5), static_cast<int8_t>(s)});
        ++d.chosen[k5][s];
        return true;
    }
    return false;
}

void select_rare(std::vector<Dataset*>& ds, int k5, const Options& o) {
    std::vector<std::vector<int>> order;
    for (Dataset* d : ds) {
        long done = 0;
        for (int k = k5 + 1; k < NC5; ++k)
            for (int s = 0; s < 3; ++s) done += d->chosen[k][s];
        const long share = (o.pairs - done) / (k5 + 1);
        unsigned long long av = 0;
        for (int c = 0; c < d->NC; ++c) av += d->all_avail[static_cast<size_t>(c) * NC5 + k5];
        d->class_target[k5] = std::min<long>(share, static_cast<long>(av));
        split3(d->class_target[k5], d->target[k5]);
        order.push_back(cell_order(*d, 0x3000ull + k5));
    }
    // every set: round robin over the combinations up to its 70 / 15 / 15 % share; datasets take turns in a rotating
    // order. The sets never compete for a pair: both showers of a candidate are in the candidate's set.
    long rounds = 0;
    for (bool progress = true; progress; ++rounds) {
        progress = false;
        for (size_t r = 0; r < ds.size(); ++r) {
            const size_t di = (r + rounds) % ds.size();
            Dataset& d = *ds[di];
            for (int s = 0; s < 3; ++s)
                for (int c : order[di]) {
                    if (d.chosen[k5][s] >= d.target[k5][s]) break;
                    char& dd = d.dead[d.hidx(k5, c, s)];
                    if (dd) continue;
                    if (take_rare(d, k5, c, s)) progress = true;
                    else dd = 1;
                }
        }
    }
    // a set that ran out of pairs: the others continue up to the class target (the set furthest below its share first)
    long extra = 0;
    for (bool progress = true; progress;) {
        progress = false;
        for (size_t r = 0; r < ds.size(); ++r) {
            const size_t di = (r + rounds + extra) % ds.size();
            Dataset& d = *ds[di];
            for (int c : order[di]) {
                const long tot = d.chosen[k5][0] + d.chosen[k5][1] + d.chosen[k5][2];
                if (tot >= d.class_target[k5]) break;
                int so[3] = {0, 1, 2};
                std::stable_sort(so, so + 3, [&](int u, int v) {
                    return SET_FRAC[u] * (tot + 1) - d.chosen[k5][u] > SET_FRAC[v] * (tot + 1) - d.chosen[k5][v];
                });
                for (int s : so) {
                    char& dd = d.dead[d.hidx(k5, c, s)];
                    if (dd) continue;
                    if (take_rare(d, k5, c, s)) {
                        progress = true;
                        break;
                    }
                    dd = 1;
                }
            }
        }
        extra += progress;
    }
    for (Dataset* d : ds) {
        logf("%s class %d: target %ld (70/15/15: %ld / %ld / %ld), chosen %ld / %ld / %ld; %ld rounds, %ld extra rounds",
             d->name.c_str(), 10 * k5, d->class_target[k5], d->target[k5][0], d->target[k5][1], d->target[k5][2], d->chosen[k5][0],
             d->chosen[k5][1], d->chosen[k5][2], rounds, extra);
    }
}

// connected components of a pair graph (nodes: showers, by species offset): how strongly the pairs share events
void graph_stats(const std::string& what, size_t n_nodes, const std::vector<std::pair<int64_t, int64_t>>& edges) {
    std::vector<int64_t> parent(n_nodes);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int64_t(int64_t)> find = [&](int64_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (const auto& [u, v] : edges) {
        const int64_t a = find(u), b = find(v);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
    std::map<int64_t, std::pair<long, long>> comp;   // root -> (nodes, edges)
    std::vector<char> seen(n_nodes, 0);
    for (const auto& [u, v] : edges) {
        auto& c = comp[find(u)];
        ++c.second;
        for (int64_t x : {u, v})
            if (!seen[x]) {
                seen[x] = 1;
                ++c.first;
            }
    }
    long big_nodes = 0, big_edges = 0, small_edges = 0, nodes = 0;
    for (const auto& [r, c] : comp) {
        nodes += c.first;
        if (c.second > big_edges) {
            big_edges = c.second;
            big_nodes = c.first;
        }
        if (c.second <= 3) small_edges += c.second;
    }
    logf("graph %s: %zu pairs on %ld showers, %zu components; largest %ld pairs on %ld showers; %.1f %% of the pairs in components "
         "of at most 3 pairs",
         what.c_str(), edges.size(), nodes, comp.size(), big_edges, big_nodes, edges.empty() ? 0.0 : 100.0 * small_edges / edges.size());
}

// the stored rare candidates with both showers in one set that were not chosen: still usable (the class target was
// reached), or blocked because a bin quota of the set is full
void rare_leftovers(Dataset& d) {
    for (size_t t = 0; t < d.rare.size(); ++t) {
        if (d.rare_taken[t]) continue;
        const Cand& x = d.rare[t];
        const int s = d.A->pre[x.a];
        if (s != d.B->pre[x.b]) continue;
        (d.pair_can(x.a, x.b, s) ? d.rare_left_ok : d.rare_left_conflict)[d.rare_cls[t]]++;
    }
}

// the showers in no rare pair: their tile's set while the bin's quota has room, the rest (in a fixed hash order)
// where room is left
void fill_split(SplitState& st, uint64_t seed) {
    std::vector<std::vector<int32_t>> free_by_bin(NBIN);
    for (int32_t e : st.sp->used)
        if (st.set[e] < 0) free_by_bin[st.sp->bin[e]].push_back(e);
    long rare_assigned = 0;
    st.moved = 0;
    for (int b = 0; b < NBIN; ++b) {
        auto& v = free_by_bin[b];
        std::sort(v.begin(), v.end(), [&](int32_t x, int32_t y) {
            return splitmix64(seed ^ static_cast<uint64_t>(st.sp->event[x])) < splitmix64(seed ^ static_cast<uint64_t>(st.sp->event[y]));
        });
        rare_assigned += st.assigned[b][0] + st.assigned[b][1] + st.assigned[b][2];
        long room = 0;
        for (int s = 0; s < 3; ++s) {
            if (st.assigned[b][s] > st.quota[b][s]) throw std::logic_error("quota exceeded in " + st.label);
            room += st.quota[b][s] - st.assigned[b][s];
        }
        if (room != static_cast<long>(v.size())) throw std::logic_error("quota bookkeeping broken in " + st.label);
        std::vector<int32_t> rest;
        for (int32_t e : v) {
            const int s = st.sp->pre[e];
            if (st.assigned[b][s] < st.quota[b][s]) st.put(e, s);
            else rest.push_back(e);
        }
        size_t r = 0;
        for (int s : {1, 2, 0})
            while (st.assigned[b][s] < st.quota[b][s]) st.put(rest[r++], s);
        st.moved += static_cast<long>(rest.size());
    }
    logf("split %s: %ld showers got their set through rare pairs, %ld moved away from their tile's set to meet the bin quotas, "
         "%zu in all", st.label.c_str(), rare_assigned, st.moved, st.sp->used.size());
}

// -------------------------------------------------------------------------------------------------- the common classes
// targets per combination: min(qs, available); the deficit goes round robin to combinations below
// min(floor(1.5 qs), available)
void fill_targets(Dataset& d, int k5, int s, long qs, const std::vector<int>& order) {
    auto& tg = d.set_target[s];
    const auto& av = d.set_avail[s];
    long def = 0;
    for (int c = 0; c < d.NC; ++c) {
        const long a = static_cast<long>(av[static_cast<size_t>(c) * NC5 + k5]);
        tg[static_cast<size_t>(c) * NC5 + k5] = std::min(qs, a);
        if (a < qs) {
            ++d.short_cells[k5][s];
            def += qs - a;
        }
    }
    d.deficit[k5][s] = def;
    const long cap = static_cast<long>(std::floor(1.5 * static_cast<double>(qs)));
    for (bool progress = true; def > 0 && progress;) {
        progress = false;
        for (int c : order) {
            if (def == 0) break;
            const size_t t = static_cast<size_t>(c) * NC5 + k5;
            if (tg[t] < std::min<long>(cap, static_cast<long>(av[t]))) {
                ++tg[t];
                --def;
                ++d.moved[k5][s];
                progress = true;
            }
        }
    }
    d.unfilled[k5][s] = def;
}

void common_classes(Dataset& d, const Options& o) {
    long rare_total = 0;
    for (int k = 3; k < NC5; ++k)
        for (int s = 0; s < 3; ++s) rare_total += d.chosen[k][s];
    const long rest = o.pairs - rare_total;
    d.q = rest > 0 ? (rest + 3L * d.NC - 1) / (3L * d.NC) : 0;
    split3(d.q, d.qs);
    logf("%s: rare classes %ld pairs; q = %ld per combination (%ld / %ld / %ld)", d.name.c_str(), rare_total, d.q, d.qs[0], d.qs[1], d.qs[2]);
    std::vector<Cand> cand[3];
    for (int s = 0; s < 3; ++s) {
        std::vector<int32_t> rows, cols;
        for (int32_t e : d.A->used)
            if (d.SA->set[e] == s) rows.push_back(e);
        for (int32_t e : d.B->used)
            if (d.SB->set[e] == s) cols.push_back(e);
        const long K = std::max<long>(o.k_common_min, static_cast<long>(o.k_common_mult) * d.qs[s]);
        MakeQ make_q = [&](const std::vector<unsigned long long>& cnt, double& expect) {
            d.set_avail[s] = by_cell(d, cnt);
            std::vector<float> q(static_cast<size_t>(NBIN) * NBIN * NCLS, 0.f);
            expect = 0.0;
            for (int i = 0; i < NBIN; ++i)
                for (int j = 0; j < NBIN; ++j) {
                    const int c = d.cell_of[i * NBIN + j];
                    if (c < 0) continue;
                    for (int k = 0; k < 3; ++k) {
                        const double av = static_cast<double>(d.set_avail[s][static_cast<size_t>(c) * NC5 + k]);
                        const double qq = av > 0 ? std::min(1.0, K / av) : 0.0;
                        const size_t t = (static_cast<size_t>(i) * NBIN + j) * NCLS + k;
                        q[t] = static_cast<float>(qq);
                        expect += cnt[t] * qq;
                    }
                }
            return q;
        };
        std::vector<unsigned long long> counts;
        enumerate(*d.A, *d.B, d.same, rows, cols, o.chunk, d.seed ^ (0xC0ull + s), d.name + " " + SET_NAME[s], counts, make_q, &cand[s]);
        d.set_stored[s].assign(static_cast<size_t>(d.NC) * NC5, 0ull);
        for (const Cand& x : cand[s]) {
            const int c = d.cell_of[d.A->bin[x.a] * NBIN + d.B->bin[x.b]];
            ++d.set_stored[s][static_cast<size_t>(c) * NC5 + cls5(class_of(x.shared, x.uni))];
        }
    }
    // targets: 20 %, 10 %, 0 % with the shortage rule, then the exact total from class 0
    long total = rare_total;
    for (int s = 0; s < 3; ++s) {
        d.set_target[s].assign(static_cast<size_t>(d.NC) * NC5, 0);
        for (int k5 : {2, 1, 0}) {
            fill_targets(d, k5, s, d.qs[s], cell_order(d, 0x4000ull + 16 * k5 + s));
            for (int c = 0; c < d.NC; ++c) total += d.set_target[s][static_cast<size_t>(c) * NC5 + k5];
        }
    }
    d.surplus = total - o.pairs;
    split3(d.surplus, d.surplus_s);
    for (int s = 0; s < 3; ++s) {
        // spread over the combinations: every combination changes by floor(|surplus| / NC), the first remainder ones
        // of a random order by one more
        const long m = std::labs(d.surplus_s[s]);
        const int sign = d.surplus_s[s] > 0 ? -1 : 1;
        const auto ord = cell_order(d, 0x5000ull + s);
        long left = m;
        for (int pass = 0; left > 0 && pass < 1000; ++pass)
            for (int c : ord) {
                if (left == 0) break;
                long& t = d.set_target[s][static_cast<size_t>(c) * NC5 + 0];
                const long a = static_cast<long>(d.set_avail[s][static_cast<size_t>(c) * NC5 + 0]);
                if (sign < 0 ? t > 0 : t < a) {
                    t += sign;
                    --left;
                }
            }
        if (left) throw std::runtime_error("class 0 cannot absorb the surplus");
    }
    // selection: per set and class, round robin over the combinations, the least-used pair first
    for (int s = 0; s < 3; ++s) {
        d.set_chosen[s].assign(static_cast<size_t>(d.NC) * NC5, 0);
        std::vector<std::vector<Entry>> heap(static_cast<size_t>(d.NC) * 3);
        for (size_t t = 0; t < cand[s].size(); ++t) {
            const Cand& x = cand[s][t];
            const int c = d.cell_of[d.A->bin[x.a] * NBIN + d.B->bin[x.b]];
            const int k5 = cls5(class_of(x.shared, x.uni));
            const uint32_t rnd = static_cast<uint32_t>(splitmix64(d.seed ^ 0xF00ull ^ ((static_cast<uint64_t>(x.a) << 32) | static_cast<uint32_t>(x.b))));
            heap[static_cast<size_t>(c) * 3 + k5].push_back(Entry{0u, 0u, rnd, static_cast<int32_t>(t)});
        }
        for (auto& h : heap) std::make_heap(h.begin(), h.end(), after);
        for (int k5 : {2, 1, 0}) {
            const auto ord = cell_order(d, 0x6000ull + 16 * k5 + s);
            for (bool progress = true; progress;) {
                progress = false;
                for (int c : ord) {
                    const size_t t = static_cast<size_t>(c) * NC5 + k5;
                    if (d.set_chosen[s][t] >= d.set_target[s][t]) continue;
                    auto& h = heap[static_cast<size_t>(c) * 3 + k5];
                    while (!h.empty()) {
                        const Entry top = h.front();
                        std::pop_heap(h.begin(), h.end(), after);
                        h.pop_back();
                        const Cand& x = cand[s][top.idx];
                        const uint32_t ua = static_cast<uint32_t>(d.use_a[x.a]), ub = static_cast<uint32_t>(d.use_b[x.b]);
                        const Entry now{std::max(ua, ub), ua + ub, top.rnd, top.idx};
                        if (after(now, top)) {
                            h.push_back(now);
                            std::push_heap(h.begin(), h.end(), after);
                            continue;
                        }
                        ++d.use_a[x.a];
                        ++d.use_b[x.b];
                        d.picks.push_back(Pick{x.a, x.b, x.shared, x.uni, c, static_cast<int8_t>(k5), static_cast<int8_t>(s)});
                        ++d.set_chosen[s][t];
                        ++d.chosen[k5][s];
                        progress = true;
                        break;
                    }
                }
            }
            for (int c = 0; c < d.NC; ++c) {
                const size_t t = static_cast<size_t>(c) * NC5 + k5;
                if (d.set_chosen[s][t] != d.set_target[s][t])
                    throw std::logic_error("too few stored candidates for a target (raise --k-common-mult)");
            }
        }
    }
    for (int s = 0; s < 3; ++s)
        logf("%s %s: 20 %% short in %ld combinations (deficit %ld, moved %ld, unfilled %ld); 10 %% short in %ld; 0 %% short in %ld; "
             "surplus %ld taken from class 0",
             d.name.c_str(), SET_NAME[s], d.short_cells[2][s], d.deficit[2][s], d.moved[2][s], d.unfilled[2][s], d.short_cells[1][s],
             d.short_cells[0][s], d.surplus_s[s]);
}

// ------------------------------------------------------------------------------------------------------------ outputs
std::string join_longs(const long* v, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s;
}

std::vector<long> reuse_histogram(const Dataset& d, const SplitState& st, const int32_t* use, int s) {
    std::vector<long> h;
    for (int32_t e : st.sp->used) {
        if (st.set[e] != s) continue;
        const int u = use[e];
        if (static_cast<int>(h.size()) <= u) h.resize(u + 1, 0);
        ++h[u];
    }
    return h;
}

void write_dataset(const Dataset& d, const Options& o) {
    const std::string dir = o.out + "/" + d.name;
    if (std::system(("mkdir -p '" + dir + "'").c_str()) != 0) throw std::runtime_error("cannot create " + dir);
    // pairs: by set, then in a fixed random order; A/B order random for one species
    std::vector<size_t> ord(d.picks.size());
    std::iota(ord.begin(), ord.end(), 0);
    auto rkey = [&](size_t r) { return pair_uniform(d.seed ^ 0xC0FFEEull, d.picks[r].a, d.picks[r].b); };
    std::sort(ord.begin(), ord.end(), [&](size_t u, size_t v) {
        if (d.picks[u].set != d.picks[v].set) return d.picks[u].set < d.picks[v].set;
        return rkey(u) < rkey(v);
    });
    std::FILE* f = std::fopen((dir + "/pairs.csv").c_str(), "w");
    std::fprintf(f, "split,pair,event_a,event_b,bin_a,bin_b,cells_a,cells_b,shared,overlap\n");
    long id = 0;
    for (size_t r : ord) {
        Pick p = d.picks[r];
        if (d.same && (splitmix64(d.seed ^ 0xAB0ull ^ ((static_cast<uint64_t>(p.a) << 32) | static_cast<uint32_t>(p.b))) & 1ull)) std::swap(p.a, p.b);
        std::fprintf(f, "%s,%ld,%lld,%lld,%d,%d,%d,%d,%d,%d\n", SET_NAME[p.set], id++, static_cast<long long>(d.A->event[p.a]),
                     static_cast<long long>(d.B->event[p.b]), d.A->bin[p.a], d.B->bin[p.b], d.A->ncell[p.a], d.B->ncell[p.b], p.shared,
                     10 * p.cls);
    }
    std::fclose(f);
    // allocation per (set, combination, class)
    std::vector<long> sel(static_cast<size_t>(3) * d.NC * NC5, 0);
    for (const Pick& p : d.picks) ++sel[(static_cast<size_t>(p.set) * d.NC + p.cell) * NC5 + p.cls];
    f = std::fopen((dir + "/allocation.csv").c_str(), "w");
    std::fprintf(f, "split,bin_a,bin_b,overlap,available_all_events,available_in_split,stored,target,selected\n");
    for (int s = 0; s < 3; ++s)
        for (int c = 0; c < d.NC; ++c)
            for (int k = 0; k < NC5; ++k) {
                const size_t t = static_cast<size_t>(c) * NC5 + k;
                const long stored = k >= 3 ? static_cast<long>(d.rare_stored[t]) : static_cast<long>(d.set_stored[s][t]);
                const long target = k >= 3 ? -1 : d.set_target[s][t];
                std::fprintf(f, "%s,%d,%d,%d,%llu,%llu,%ld,%ld,%ld\n", SET_NAME[s], d.cells[c].i, d.cells[c].j, 10 * k, d.all_avail[t],
                             d.set_avail[s][t], stored, target, sel[(static_cast<size_t>(s) * d.NC + c) * NC5 + k]);
            }
    std::fclose(f);
    // summary
    f = std::fopen((dir + "/summary.json").c_str(), "w");
    unsigned long long avail_all[NC5] = {}, stored_rare[NC5] = {};
    for (int c = 0; c < d.NC; ++c)
        for (int k = 0; k < NC5; ++k) {
            avail_all[k] += d.all_avail[static_cast<size_t>(c) * NC5 + k];
            stored_rare[k] += d.rare_stored[static_cast<size_t>(c) * NC5 + k];
        }
    std::fprintf(f, "{\n \"dataset\": \"%s\", \"species_a\": \"%s\", \"species_b\": \"%s\", \"combinations\": %d, \"pairs\": %zu,"
                    " \"pairs_requested\": %ld,\n \"event_split\": \"one per species, %s\","
                    " \"showers_moved_from_tile_set\": [%ld, %ld], \"seed\": %llu,"
                    " \"subsample\": %g, \"k_rare\": %d, \"store_all\": %ld, \"k_common_mult\": %d, \"k_common_min\": %d,\n",
                 d.name.c_str(), d.A->name.c_str(), d.B->name.c_str(), d.NC, d.picks.size(), o.pairs, o.tiles ? ("by impact tiles of " + std::to_string(static_cast<int>(o.tile_mm)) + " mm").c_str() : "random per momentum bin", d.SA->moved,
                 d.SB->moved, static_cast<unsigned long long>(o.seed), o.subsample, o.k_rare, o.store_all, o.k_common_mult, o.k_common_min);
    std::fprintf(f, " \"q\": %ld, \"q_per_split\": [%s], \"surplus\": %ld, \"surplus_per_split\": [%s],\n", d.q, join_longs(d.qs, 3).c_str(),
                 d.surplus, join_longs(d.surplus_s, 3).c_str());
    std::fprintf(f, " \"classes\": {\n");
    for (int k = 0; k < NC5; ++k) {
        std::fprintf(f, "  \"%d\": {\"available_all_events\": %llu, \"selected\": [%s]", 10 * k, avail_all[k], join_longs(d.chosen[k], 3).c_str());
        if (k >= 3)
            std::fprintf(f, ", \"class_target\": %ld, \"split_targets\": [%s], \"candidates_kept\": %llu, \"kept_all\": %s,"
                            " \"candidates_across_two_sets\": %ld, \"left_unused_in_one_set\": %ld, \"left_blocked_by_quota\": %ld",
                         d.class_target[k], join_longs(d.target[k], 3).c_str(), stored_rare[k], d.rare_all[k] ? "true" : "false", d.cross_set[k],
                         d.rare_left_ok[k], d.rare_left_conflict[k]);
        else
            std::fprintf(f, ", \"short_combinations\": [%s], \"deficit\": [%s], \"moved\": [%s], \"unfilled\": [%s]",
                         join_longs(d.short_cells[k], 3).c_str(), join_longs(d.deficit[k], 3).c_str(), join_longs(d.moved[k], 3).c_str(),
                         join_longs(d.unfilled[k], 3).c_str());
        std::fprintf(f, "}%s\n", k < NC5 - 1 ? "," : "");
    }
    std::fprintf(f, " },\n \"uses_per_event\": {\n");
    for (int s = 0; s < 3; ++s) {
        const auto ha = reuse_histogram(d, *d.SA, d.use_a, s);
        std::fprintf(f, "  \"%s\": {\"a\": [%s]", SET_NAME[s], join_longs(ha.data(), static_cast<int>(ha.size())).c_str());
        if (!d.same) {
            const auto hb = reuse_histogram(d, *d.SB, d.use_b, s);
            std::fprintf(f, ", \"b\": [%s]", join_longs(hb.data(), static_cast<int>(hb.size())).c_str());
        }
        std::fprintf(f, "}%s\n", s < 2 ? "," : "");
    }
    std::fprintf(f, " }\n}\n");
    std::fclose(f);
}

void write_split(const SplitState& st, const Options& o) {
    std::FILE* f = std::fopen((o.out + "/events_" + st.label + ".csv").c_str(), "w");
    std::fprintf(f, "event_number,bin,split\n");
    for (int32_t e : st.sp->used) std::fprintf(f, "%lld,%d,%s\n", static_cast<long long>(st.sp->event[e]), st.sp->bin[e], SET_NAME[st.set[e]]);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    try {
        o = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    try {
        if (std::system(("mkdir -p '" + o.out + "'").c_str()) != 0) throw std::runtime_error("cannot create " + o.out);
        std::map<std::string, std::unique_ptr<Species>> species;
        for (const auto& [name, dir] : o.stores) {
            species[name] = std::make_unique<Species>();
            load_species(*species[name], name, dir, o.subsample);
        }
        std::map<std::string, std::unique_ptr<SplitState>> states;
        auto state = [&](const std::string& label, Species* sp) {
            auto& p = states[label];
            if (!p) {
                p = std::make_unique<SplitState>();
                p->init(label, sp);
            }
            return p.get();
        };
        std::vector<std::unique_ptr<Dataset>> owned;
        std::vector<Dataset*> ds;
        for (const auto& [a, b] : o.datasets) {
            if (!species.count(a) || !species.count(b)) throw std::runtime_error("no store for " + a + ":" + b);
            auto d = std::make_unique<Dataset>();
            d->A = species[a].get();
            d->B = species[b].get();
            d->same = a == b;
            d->name = short_name(a) + short_name(b);
            d->seed = o.seed ^ name_hash(d->name);
            d->SA = state(a, d->A);
            d->SB = state(b, d->B);
            setup_cells(*d);
            d->use_a_own.assign(d->A->event.size(), 0);
            d->use_a = d->use_a_own.data();
            if (d->same) {
                d->use_b = d->use_a;
            } else {
                d->use_b_own.assign(d->B->event.size(), 0);
                d->use_b = d->use_b_own.data();
            }
            ds.push_back(d.get());
            owned.push_back(std::move(d));
        }
        logf("%zu datasets, %ld pairs each; one event split per species", ds.size(), o.pairs);
        std::map<const Species*, int64_t> offset;
        size_t n_nodes = 0;
        for (auto& [name, sp] : species) {
            offset[sp.get()] = static_cast<int64_t>(n_nodes);
            n_nodes += sp->event.size();
        }
        for (Dataset* d : ds) {
            rare_candidates(*d, o);
            if (d->rare_all[4]) {   // all 40+ pairs of the dataset: their own structure
                std::vector<std::pair<int64_t, int64_t>> e;
                for (size_t t = 0; t < d->rare.size(); ++t)
                    if (d->rare_cls[t] == 4) e.push_back({offset[d->A] + d->rare[t].a, offset[d->B] + d->rare[t].b});
                graph_stats(d->name + " all 40+ pairs", n_nodes, e);
            }
        }
        if (o.tiles) tile_sets(species, ds, o.tile_mm, o.seed ^ 0x711Eull);
        else random_sets(species, o.seed ^ 0x5D1Full);
        for (Dataset* d : ds) build_heaps(*d);
        for (int k5 : {4, 3}) select_rare(ds, k5, o);
        {
            std::vector<std::pair<int64_t, int64_t>> all;
            for (Dataset* d : ds) {
                std::vector<std::pair<int64_t, int64_t>> e;
                for (const Pick& p : d->picks) e.push_back({offset[d->A] + p.a, offset[d->B] + p.b});
                graph_stats(d->name + " chosen 30 + 40+", n_nodes, e);
                all.insert(all.end(), e.begin(), e.end());
            }
            graph_stats("all datasets, chosen 30 + 40+", n_nodes, all);
        }
        for (Dataset* d : ds) rare_leftovers(*d);
        for (Dataset* d : ds) d->heap.clear();
        for (auto& [label, st] : states) fill_split(*st, o.seed ^ 0x5EEDull ^ name_hash(label));
        for (Dataset* d : ds) {
            common_classes(*d, o);
            // invariants: both events of every pair in the pair's set, exact total
            for (const Pick& p : d->picks)
                if (d->SA->set[p.a] != p.set || d->SB->set[p.b] != p.set) throw std::logic_error("a pair across two sets");
            logf("%s: %zu pairs (requested %ld)", d->name.c_str(), d->picks.size(), o.pairs);
            write_dataset(*d, o);
        }
        for (auto& [label, st] : states) {
            for (int b = 0; b < NBIN; ++b)
                for (int s = 0; s < 3; ++s)
                    if (st->assigned[b][s] != st->quota[b][s]) throw std::logic_error("a bin quota is not met in " + label);
            write_split(*st, o);
        }
        logf("written to %s", o.out.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return 0;
}
