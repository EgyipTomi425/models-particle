#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>
#include <stdexcept>
#include <string>

import combined_dataset;

namespace {

void print_usage(std::ostream& out)
{
    out << "Usage: combined_dataset_builder --input INPUT.csv [--output OUTPUT.csv]"
           " [--seed N] [--sample-per-bin N] [--zero-samples N]"
           " [--max-combined-events N]\n";
}

}

int main(int argc, char** argv)
{
    combined_dataset::Options options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg{argv[i]};
            if (arg == "--help" || arg == "-h") {
                print_usage(std::cout);
                return EXIT_SUCCESS;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + std::string{arg});
            }
            const std::string_view value{argv[++i]};
            if (arg == "--input") {
                options.input = value;
            } else if (arg == "--output") {
                options.output = value;
            } else if (arg == "--seed") {
                options.seed = std::stoull(std::string{value});
            } else if (arg == "--sample-per-bin") {
                options.sample_per_bin = std::stoull(std::string{value});
            } else if (arg == "--zero-samples") {
                options.zero_samples = std::stoull(std::string{value});
            } else if (arg == "--max-combined-events") {
                options.max_combined_events = std::stoull(std::string{value});
            } else {
                throw std::invalid_argument("Unknown option: " + std::string{arg});
            }
        }
        if (options.input.empty()) {
            print_usage(std::cerr);
            return EXIT_FAILURE;
        }
        return combined_dataset::run(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
