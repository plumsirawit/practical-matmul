#pragma once

#include "gemm/benchmark.hpp"
#include "gemm/autoresearch.hpp"

namespace gemm {
struct SavedPlan {
    Shape shape{};
    Candidate candidate{};
    std::string device_identity, compiler_version, target, cache_key;
    static SavedPlan load(const fs::path& path);
    void save(const fs::path& path) const;
};

struct ResearchOptions {
    bool adaptive = false;
    std::optional<SavedPlan> incumbent;
    std::vector<Candidate> recipes;
    bool active() const { return adaptive || !recipes.empty() || incumbent.has_value(); }
};

class Optimizer {
public:
    Optimizer(const Device& device, const Compiler& compiler, const Settings& settings)
        : device_(device), compiler_(compiler), settings_(settings) {}
    Trial compile(Experiment& experiment, const fs::path& save_to, const ResearchOptions& research = {}) const;
private:
    const Device& device_;
    const Compiler& compiler_;
    const Settings& settings_;
};
}
