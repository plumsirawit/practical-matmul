#pragma once

#include "gemm/plan.hpp"

namespace gemm {
struct Proposal {
    Candidate candidate;
    std::string_view origin;
    std::optional<Candidate> parent;
    std::string json() const;
};

Candidate parse_recipe(std::string_view line);
std::vector<Candidate> load_recipes(const fs::path& path);

class AdaptiveSearch {
public:
    AdaptiveSearch(Shape shape, uint64_t seed, bool adaptive, std::optional<Candidate> incumbent,
                   std::span<const Candidate> recipes);
    std::optional<Proposal> next();
    void observe(Candidate candidate, double relative_latency);
private:
    Random random_;
    bool mutate_;
    size_t cursor_{};
    std::vector<Proposal> queue_;
    std::vector<Candidate> visited_;
    std::vector<std::pair<Candidate, double>> leaders_;
};

void autoresearch_selftest();
}
