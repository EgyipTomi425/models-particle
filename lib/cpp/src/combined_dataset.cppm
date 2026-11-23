module;

#include <cstddef>
#include <cstdint>
#include <filesystem>

export module combined_dataset;

export namespace combined_dataset {

struct Options {
    std::filesystem::path input;
    std::filesystem::path output{
        "proton_standalone_N20000_M0_20GeV_reg_2combined_s1_v3.csv"};
    std::uint64_t seed{42};
    std::size_t sample_per_bin{5000};
    std::size_t zero_samples{5000};
    std::size_t max_combined_events{0};
};

int run(const Options& options);

}
