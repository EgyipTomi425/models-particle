// C++ inference of a v3 momentum network compiled ahead of time (lib/scripts/v3_export_aoti.py, AOTInductor .pt2).
//
// Reads the test batch written by v3_export_aoti.py (cells of 4096 test showers, the lattice positions (2, L, L), the true momenta
// and the Python outputs of the same package), runs the package in batches of showers, and reports
//   - the largest difference to the Python outputs,
//   - sigma68 of p_hat/p - 1 against the true momenta (as v3_train.py: half the 16-84 % interval),
//   - showers per second (median of 5 passes over the batch, after a warm-up pass), from the cells on the GPU to the
//     network output.
//
//   v3_infer <package.pt2> <test dir> [showers per batch = 2048]

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/cuda.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

template <class T>
std::vector<T> read(const std::string& path, std::size_t n) {
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (static_cast<std::size_t>(f.gcount()) != n * sizeof(T)) throw std::runtime_error("short file " + path);
    return v;
}

template <class T>
torch::Tensor to_gpu(std::vector<T>& v, torch::Dtype dt, std::vector<int64_t> shape) {
    return torch::from_blob(v.data(), shape, torch::TensorOptions().dtype(dt)).to(torch::kCUDA);
}

double quantile(std::vector<double> x, double q) {
    std::sort(x.begin(), x.end());
    double pos = q * (x.size() - 1);
    std::size_t i = static_cast<std::size_t>(pos);
    double f = pos - i;
    return i + 1 < x.size() ? x[i] * (1 - f) + x[i + 1] * f : x[i];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <package.pt2> <test dir> [showers per batch]\n", argv[0]);
        return 2;
    }
    const std::string pkg = argv[1], dir = std::string(argv[2]) + "/";
    const int64_t bs = argc > 3 ? std::stoll(argv[3]) : 2048;
    torch::NoGradGuard no_grad;

    int64_t n_showers = 0, n_rows = 0;
    std::ifstream(dir + "meta.txt") >> n_showers >> n_rows;
    auto b_h = read<int64_t>(dir + "b.bin", n_rows), ix_h = read<int64_t>(dir + "ix.bin", n_rows);
    auto iy_h = read<int64_t>(dir + "iy.bin", n_rows), k_h = read<int64_t>(dir + "k.bin", n_rows);
    auto e_h = read<double>(dir + "e.bin", n_rows);
    std::ifstream pf(dir + "pos.bin", std::ios::binary | std::ios::ate);
    const int64_t lattice = static_cast<int64_t>(std::sqrt(static_cast<double>(pf.tellg()) / (2 * sizeof(float))) + 0.5);
    auto pos_h = read<float>(dir + "pos.bin", 2 * lattice * lattice);
    auto truth = read<double>(dir + "truth_energy.bin", n_showers);
    auto expected = read<float>(dir + "expected_energy.bin", n_showers);

    auto b = to_gpu(b_h, torch::kInt64, {n_rows}), ix = to_gpu(ix_h, torch::kInt64, {n_rows});
    auto iy = to_gpu(iy_h, torch::kInt64, {n_rows}), k = to_gpu(k_h, torch::kInt64, {n_rows});
    auto e = to_gpu(e_h, torch::kFloat64, {n_rows});
    auto pos = to_gpu(pos_h, torch::kFloat32, {2, lattice, lattice});

    // first row of every shower (the rows are sorted by shower), to cut the cells into batches of showers
    std::vector<int64_t> first(n_showers + 1, n_rows);
    for (int64_t r = n_rows - 1; r >= 0; --r) first[b_h[r]] = r;
    struct Batch { std::vector<torch::Tensor> in; };
    std::vector<Batch> batches;
    for (int64_t s = 0; s < n_showers; s += bs) {
        int64_t t = std::min(s + bs, n_showers), r0 = first[s], r1 = first[t];
        batches.push_back({{b.slice(0, r0, r1) - s, ix.slice(0, r0, r1), iy.slice(0, r0, r1), k.slice(0, r0, r1),
                            e.slice(0, r0, r1), pos, torch::zeros({t - s}, torch::dtype(torch::kInt64).device(torch::kCUDA))}});
    }

    torch::inductor::AOTIModelPackageLoader model(pkg);
    auto run_all = [&]() {
        std::vector<torch::Tensor> outs;
        for (auto& bt : batches) outs.push_back(model.run(bt.in)[0]);
        return torch::cat(outs);
    };
    auto out = run_all().to(torch::kCPU).to(torch::kFloat64);   // warm-up and the outputs
    torch::cuda::synchronize();

    double max_diff = 0;
    std::vector<double> rel(n_showers);
    auto o = out.accessor<double, 1>();
    for (int64_t i = 0; i < n_showers; ++i) {
        max_diff = std::max(max_diff, std::abs(o[i] - static_cast<double>(expected[i])));
        rel[i] = std::exp(o[i]) / truth[i] - 1;
    }
    double s68 = (quantile(rel, 0.84) - quantile(rel, 0.16)) / 2;

    std::vector<double> rates;
    for (int rep = 0; rep < 5; ++rep) {
        torch::cuda::synchronize();
        auto t0 = std::chrono::steady_clock::now();
        run_all();
        torch::cuda::synchronize();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        rates.push_back(n_showers / dt);
    }
    std::sort(rates.begin(), rates.end());
    std::printf("%s: %lld showers, %lld cells, batches of %lld\n", pkg.c_str(), (long long)n_showers, (long long)n_rows, (long long)bs);
    std::printf("  max |C++ - Python| (ln p): %.2e\n", max_diff);
    std::printf("  sigma68(p_hat/p - 1) vs truth: %.3f %%\n", 100 * s68);
    std::printf("  showers per second (median of 5): %.0f  [%.0f .. %.0f]\n", rates[2], rates[0], rates[4]);
    return 0;
}
