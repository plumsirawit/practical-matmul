#include "gemm/optimizer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>
#include <unistd.h>

namespace gemm {
namespace {
constexpr std::string_view plan_version = "GEMM_PLAN_1";

void reject(Experiment& experiment, Trial& trial, std::string_view stage,
            Deadline start, std::string_view error) {
    trial.failure = error;
    experiment.log(trial, stage, elapsed_ns(start));
}

std::vector<Candidate> grid() {
    std::vector<Candidate> candidates{{}};
    for (const uint32_t unroll : {1, 4})
        for (const uint32_t tile : {8, 16, 32})
            candidates.push_back(Candidate::tiled(tile, unroll));
    return candidates;
}

bool faster(const Trial* first, const Trial* second) {
    return median(first->resident) < median(second->resident);
}
}

SavedPlan SavedPlan::load(const fs::path& path) {
    std::istringstream input(read_file(path));
    SavedPlan plan;
    std::string version, shape;
    if (!(input >> version >> shape >> plan.candidate.group_x >> plan.candidate.group_y >>
          plan.candidate.tile >> plan.candidate.unroll >> std::quoted(plan.device_identity) >>
          std::quoted(plan.compiler_version) >> std::quoted(plan.target) >> std::quoted(plan.cache_key)) ||
        version != plan_version || !(input >> std::ws).eof())
        throw std::invalid_argument("invalid saved plan: " + path.string());
    plan.shape = Shape::parse(shape);
    const auto& c = plan.candidate;
    if (c != (c.tile ? Candidate::tiled(c.tile, c.unroll) : Candidate{}) ||
        plan.device_identity.empty() || plan.compiler_version.empty() || plan.target.empty() || plan.cache_key.empty())
        throw std::invalid_argument("invalid saved plan configuration: " + path.string());
    return plan;
}

void SavedPlan::save(const fs::path& path) const {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    auto temporary = path.string() + ".tmp-XXXXXX";
    const int fd = mkstemp(temporary.data());
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "mkstemp for saved plan");
    ::close(fd);
    try {
        std::ostringstream out;
        out << plan_version << '\n' << shape.text() << '\n' << candidate.group_x << ' '
            << candidate.group_y << ' ' << candidate.tile << ' ' << candidate.unroll << '\n'
            << std::quoted(device_identity) << '\n' << std::quoted(compiler_version) << '\n'
            << std::quoted(target) << '\n' << std::quoted(cache_key) << '\n';
        write_file(temporary, out.str());
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

Trial Optimizer::compile(Experiment& experiment, const fs::path& save_to) const {
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::seconds(settings_.budget_seconds);
    const auto candidates = grid();
    std::vector<Trial> trials;
    trials.reserve(candidates.size());
    std::vector<Trial*> screened;
    std::vector<Trial*> finalists;
    Trial* baseline = nullptr;
    bool budget_expired = false;
    std::vector<double> preliminary_medians;

    try {
        const auto exact = reference(experiment.shape, Pattern::exact, case_seed(settings_.seed, Stage::tuning, 0), deadline);
        const auto dense = reference(experiment.shape, Pattern::dense, case_seed(settings_.seed, Stage::tuning, 1), deadline);
        for (size_t i = 0; i < std::min(candidates.size(), settings_.max_candidates); ++i) {
            if (Clock::now() >= deadline) throw BudgetExpired();
            Trial& trial = trials.emplace_back(candidates[i]);
            try {
                experiment.build(trial, deadline);
                if (Clock::now() >= deadline) throw BudgetExpired();
                experiment.validate(trial, exact, Stage::tuning);
                if (Clock::now() >= deadline) throw BudgetExpired();
                experiment.validate(trial, dense, Stage::tuning);
                if (trial.passed()) {
                    screened.push_back(&trial);
                    if (!trial.candidate.tile) baseline = &trial;
                    std::array comparison{&trial};
                    experiment.measure(comparison, Measurement::preliminary, deadline);
                }
            } catch (const BudgetExpired& error) {
                if (std::ranges::find(screened, &trial) == screened.end())
                    reject(experiment, trial, "tuning_preliminary", start, error.what());
                else
                    experiment.log(trial, "tuning_preliminary", elapsed_ns(start),
                        json::object({{"deadline_interrupted_samples", "true"}}));
                throw;
            } catch (const std::exception& error) {
                reject(experiment, trial, "tuning_preliminary", start, error.what());
                throw;
            }
            experiment.log(trial, "tuning_preliminary", elapsed_ns(start));
        }
        // Shortlist up to three tiled candidates plus the baseline; ties retain grid order.
        std::ranges::stable_sort(screened, faster);
        for (auto trial : screened)
            if (trial->candidate.tile && finalists.size() < 3) finalists.push_back(trial);
        if (baseline) finalists.push_back(baseline);
        preliminary_medians.reserve(finalists.size());
        for (auto trial : finalists) {
            preliminary_medians.push_back(median(trial->resident));
            trial->resident.clear();
        }
        experiment.prepare_comparison(finalists, dense);
        experiment.measure(finalists, Measurement::ranking, deadline);
        for (auto trial : finalists)
            experiment.log(*trial, "tuning_ranking", elapsed_ns(start));
        std::ranges::stable_sort(finalists, faster);
    } catch (const BudgetExpired&) {
        budget_expired = true;
        if (!finalists.empty()) {
            for (size_t i = 0; i < finalists.size(); ++i) {
                experiment.log(*finalists[i], "tuning_ranking", elapsed_ns(start),
                    json::object({{"deadline_interrupted_samples", "true"}}));
                finalists[i]->resident = {preliminary_medians[i]};
            }
            std::ranges::stable_sort(finalists, faster);
        } else {
            // At this point the last screened candidate may have only a partial sample set.
            for (auto trial : screened)
                if (trial->resident.size() == std::min<size_t>(settings_.repeats, 5)) finalists.push_back(trial);
            std::ranges::stable_sort(finalists, faster);
            if (finalists.size() > 3) finalists.resize(3);
            if (baseline && std::ranges::find(finalists, baseline) == finalists.end()) finalists.push_back(baseline);
            if (finalists.empty() && !screened.empty()) finalists.push_back(screened.front());
        }
    }
    const double search_ns = elapsed_ns(start);
    if (finalists.empty()) {
        Trial failed({});
        failed.failure = budget_expired ? "search budget elapsed before a candidate passed screening" :
                                          "no candidate passed compilation and tuning verification";
        experiment.log(failed, "selection", search_ns);
        return failed;
    }

    for (auto& trial : trials) {
        if (std::ranges::find(finalists, &trial) == finalists.end()) trial.plan.reset();
        trial.clear_measurements();
    }
    try {
        experiment.final_benchmark(finalists);
    } catch (const std::exception& error) {
        for (auto trial : finalists)
            if (trial->passed()) reject(experiment, *trial, "validation", start, error.what());
        throw;
    }
    for (auto trial : finalists) experiment.log(*trial, "validation", search_ns);
    auto selected = std::ranges::find_if(finalists, [](const auto trial) { return trial->passed(); });
    if (selected == finalists.end()) {
        Trial failed({});
        failed.failure = "no finalist passed held-out and performance-data verification";
        experiment.log(failed, "selection", search_ns);
        return failed;
    }
    auto& winner = **selected;
    const bool fallback = !winner.candidate.tile && std::ranges::none_of(finalists, [](const auto trial) {
        return trial->candidate.tile && trial->passed();
    });
    const auto baseline_ns = baseline && baseline->passed() ? median(baseline->resident) : INFINITY;
    const auto validation_speedup = baseline_ns / median(winner.resident);
    const SavedPlan saved{experiment.shape, winner.candidate, device_.identity(), compiler_.version(),
                         compiler_.target(), winner.build.build.key};
    saved.save(save_to);
    experiment.log(winner, "selection", search_ns, json::object({
        {"reason", json::quote(fallback ? "verified_naive_fallback" :
            budget_expired ? "best_completed_preliminary_that_passed_validation" :
                             "fastest_tuning_rank_that_passed_validation")},
        {"budget_expired", json::boolean(budget_expired)}, {"attempted_candidates", std::to_string(trials.size())},
        {"finalists", std::to_string(finalists.size())}, {"saved_plan", json::quote(save_to.string())},
        {"baseline_validation_median_ns", json::number(baseline_ns)},
        {"validation_speedup_vs_naive", json::number(validation_speedup)}}));
    std::cout << "saved " << save_to.string();
    if (fallback) std::cout << " (verified naive fallback)";
    if (budget_expired) std::cout << " (search budget reached)";
    std::cout << '\n';
    return std::move(winner);
}
}
