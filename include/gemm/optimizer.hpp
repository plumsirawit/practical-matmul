#pragma once

#include "gemm/benchmark.hpp"

namespace gemm {
struct SavedPlan {
    Shape shape{};
    Candidate candidate{};
    std::string device_identity, compiler_version, target, cache_key;
    static SavedPlan load(const fs::path& path);
    void save(const fs::path& path) const;
};

class Optimizer {
public:
    Optimizer(const Device& device, const Compiler& compiler, const Settings& settings)
        : device_(device), compiler_(compiler), settings_(settings) {}
    Trial compile(Experiment& experiment, const fs::path& save_to) const;
private:
    const Device& device_;
    const Compiler& compiler_;
    const Settings& settings_;
};
}
