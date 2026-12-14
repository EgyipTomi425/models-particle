// C++ TensorRT run of a v3 momentum network body (lib/scripts/v3_export_trt.py: everything after the token building and
// the neighbour search, as a TensorRT engine).
//
// Reads the engine and the batches written by v3_export_trt.py (the body's inputs for a fixed random sample of test
// showers: cell features, neighbour gather index, channel and shower of every cell), keeps every batch on the GPU, and
// reports
//   - the largest difference to the outputs of the same engine run from Python,
//   - sigma68 of p_hat/p - 1 against the true momenta (half the 16-84 % interval, as v3_train.py),
//   - showers per second of the engine alone (median of 5 passes, after a warm-up pass); the token building and the
//     neighbour search are not included (they ran in PyTorch when the batches were written).
//
//   v3_trt <engine> <batch dir>

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kERROR) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
} logger;

std::vector<char> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

template <class T>
void* upload(const T* host, std::size_t n) {
    void* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemcpy(d, host, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

double quantile(std::vector<double> x, double q) {
    std::sort(x.begin(), x.end());
    double pos = q * (x.size() - 1);
    std::size_t i = static_cast<std::size_t>(pos);
    double f = pos - i;
    return i + 1 < x.size() ? x[i] * (1 - f) + x[i + 1] * f : x[i];
}

struct Batch {
    int64_t T, B;
    void *feats, *gidx, *tok_c, *tok_b, *nshow, *out;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <engine> <batch dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = std::string(argv[2]) + "/";
    int64_t n = 0, bs = 0, C = 0;
    std::ifstream(dir + "meta.txt") >> n >> bs >> C;

    initLibNvInferPlugins(&logger, "");                 // the scatter reductions run as TensorRT plugins
    auto blob = slurp(argv[1]);
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) throw std::runtime_error("cannot deserialise the engine");
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->createExecutionContext());

    auto geo = slurp(dir + "geo_c.bin");
    void* geo_d = upload(geo.data(), geo.size());
    auto raw = slurp(dir + "batches.bin");
    std::vector<Batch> batches;
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) { const char* p = raw.data() + off; off += bytes; return p; };
    while (off < raw.size()) {
        Batch b{};
        const int64_t* hdr = reinterpret_cast<const int64_t*>(take(2 * sizeof(int64_t)));
        b.T = hdr[0];
        b.B = hdr[1];
        b.feats = upload(reinterpret_cast<const float*>(take(b.T * 6 * sizeof(float))), b.T * 6);
        b.gidx = upload(reinterpret_cast<const int64_t*>(take(b.T * 9 * sizeof(int64_t))), b.T * 9);
        b.tok_c = upload(reinterpret_cast<const int64_t*>(take(b.T * sizeof(int64_t))), b.T);
        b.tok_b = upload(reinterpret_cast<const int64_t*>(take(b.T * sizeof(int64_t))), b.T);
        std::vector<int64_t> zeros(b.B, 0);
        b.nshow = upload(zeros.data(), b.B);
        CK(cudaMalloc(&b.out, b.B * sizeof(float)));
        batches.push_back(b);
    }

    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    auto run = [&](Batch& b) {
        using nvinfer1::Dims;
        auto dims = [](std::initializer_list<int64_t> v) {
            Dims d{};
            d.nbDims = static_cast<int32_t>(v.size());
            int i = 0;
            for (auto x : v) d.d[i++] = x;
            return d;
        };
        bool ok = ctx->setInputShape("feats", dims({b.T, 6})) && ctx->setInputShape("gidx", dims({b.T * 9})) &&
                  ctx->setInputShape("tok_c", dims({b.T})) && ctx->setInputShape("tok_b", dims({b.T})) &&
                  ctx->setInputShape("geo_c", dims({C, 2})) && ctx->setInputShape("nshow", dims({b.B}));
        ok = ok && ctx->setTensorAddress("feats", b.feats) && ctx->setTensorAddress("gidx", b.gidx) &&
             ctx->setTensorAddress("tok_c", b.tok_c) && ctx->setTensorAddress("tok_b", b.tok_b) &&
             ctx->setTensorAddress("geo_c", geo_d) && ctx->setTensorAddress("nshow", b.nshow) &&
             ctx->setTensorAddress("out", b.out);
        if (!ok || !ctx->enqueueV3(stream)) throw std::runtime_error("enqueue failed");
    };
    auto pass = [&]() {
        for (auto& b : batches) {
            run(b);
            CK(cudaStreamSynchronize(stream));          // one batch at a time, as the Python measurements
        }
    };

    pass();                                             // warm-up and the outputs
    std::vector<float> out;
    for (auto& b : batches) {
        std::vector<float> h(b.B);
        CK(cudaMemcpy(h.data(), b.out, b.B * sizeof(float), cudaMemcpyDeviceToHost));
        out.insert(out.end(), h.begin(), h.end());
    }
    auto expected_raw = slurp(dir + "expected.bin");
    auto truth_raw = slurp(dir + "truth.bin");
    const float* expected = reinterpret_cast<const float*>(expected_raw.data());
    const double* truth = reinterpret_cast<const double*>(truth_raw.data());
    double max_diff = 0;
    std::vector<double> rel(out.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        max_diff = std::max(max_diff, static_cast<double>(std::abs(out[i] - expected[i])));
        rel[i] = std::exp(static_cast<double>(out[i])) / truth[i] - 1;
    }
    double s68 = (quantile(rel, 0.84) - quantile(rel, 0.16)) / 2;

    std::vector<double> rates;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        pass();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        rates.push_back(out.size() / dt);
    }
    std::sort(rates.begin(), rates.end());
    std::printf("%s: %zu showers in %zu batches of %lld\n", argv[1], out.size(), batches.size(), (long long)bs);
    std::printf("  max |C++ - Python| (ln p): %.2e\n", max_diff);
    std::printf("  sigma68(p_hat/p - 1) vs truth: %.3f %%\n", 100 * s68);
    std::printf("  showers per second, engine only (median of 5): %.0f  [%.0f .. %.0f]\n", rates[2], rates[0], rates[4]);
    return 0;
}
