#pragma once

#include "gemm/plan.hpp"

#include <fstream>
#include <memory>

namespace gemm {
struct Settings {
    uint64_t seed = 20261209;
    std::optional<uint64_t> validation_seed;
    fs::path feedback;
    size_t warmups = 5, repeats = 30;
    size_t max_candidates = 12;
    unsigned budget_seconds = 120;
    size_t device_limit = 512 * 1024 * 1024;
    size_t host_limit = 512 * 1024 * 1024;
    size_t scratch_limit = 0;
    bool timestamps = true;
    bool explore_register_tiles = false;
    bool explore_advanced_tiles = false;
    bool shared_allocations = false;
    std::optional<Pattern> stress_zeros;
};

enum class Measurement { preliminary, ranking, final, interleaved_screen };

struct CaseResult {
    uint64_t seed{};
    Pattern pattern{};
    Stage dataset{};
    Verification correctness{};
    double resident_ns{};
    bool passed() const { return correctness.passed; }
    std::string json() const;
};

struct Trial {
    explicit Trial(Candidate candidate_) : candidate(candidate_) {}
    Candidate candidate;
    BuildMetrics build;
    std::unique_ptr<ExecutionPlan> plan;
    std::string failure;
    std::vector<CaseResult> cases;
    std::vector<double> resident, end_to_end, profile_host, profile_global, profile_context;
    std::vector<double> screen_control;
    std::vector<double> plan_span, plan_transforms, plan_products, plan_recombine;
    std::string profile_issue;
    std::string proposal = "null";
    bool passed() const { return failure.empty() && plan != nullptr; }
    void clear_measurements();
};

double median(std::span<const double> samples);
std::string distribution(std::span<const double> samples);
struct Environment {
    std::string json;
    size_t available_memory{};
};
Environment environment(uint32_t device_id);

class Experiment {
public:
    Experiment(const Runtime& runtime, const Compiler& compiler, const Settings& settings,
               Shape shape, const fs::path& results, bool searching = false);
    void build(Trial& trial, Deadline deadline = Deadline::max()) const;
    void validate(Trial& trial, const TestCase& test, Stage dataset = Stage::validation) const;
    void validate_final(std::span<Trial*> trials) const;
    void prepare_comparison(std::span<Trial*> trials, const TestCase& test) const;
    void final_benchmark(std::span<Trial*> trials) const;
    void measure(std::span<Trial*> trials, Measurement mode, Deadline deadline = Deadline::max()) const;
    void screen(Trial& trial, Trial* control, Deadline deadline) const;
    void log(const Trial& trial, std::string_view stage, double search_ns = 0,
             std::string selection = "null") const;
    Trial bench(Candidate candidate, std::string_view required_cache_key = {},
                std::string_view required_leaf_key = {});
    const std::string& run_id() const { return run_id_; }
    const Shape shape;
private:
    const Runtime& runtime_;
    const Compiler& compiler_;
    Settings settings_;
    Sizes sizes_;
    Environment environment_;
    Workspace workspace_;
    size_t scratch_limit_{};
    std::string run_id_, device_json_, settings_json_;
    mutable std::ofstream log_, feedback_;
};

std::vector<Shape> suite(std::string_view name);
void reference_selftest();
}
