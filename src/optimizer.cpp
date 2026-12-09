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
constexpr std::string_view plan_v1 = "GEMM_PLAN_1";
constexpr std::string_view plan_v2 = "GEMM_PLAN_2";
constexpr std::string_view plan_v3 = "GEMM_PLAN_3";
constexpr std::string_view plan_v4 = "GEMM_PLAN_4";
constexpr std::string_view plan_v5 = "GEMM_PLAN_5";
constexpr std::string_view plan_v6 = "GEMM_PLAN_6";
constexpr std::string_view plan_v7 = "GEMM_PLAN_7";
constexpr std::string_view plan_v8 = "GEMM_PLAN_8";
constexpr std::string_view plan_v9 = "GEMM_PLAN_9";
constexpr std::string_view plan_v10 = "GEMM_PLAN_10";
constexpr std::string_view plan_v11 = "GEMM_PLAN_11";

void reject(Experiment& experiment, Trial& trial, std::string_view stage,
            Deadline start, std::string_view error) {
    trial.failure = error;
    experiment.log(trial, stage, elapsed_ns(start));
}

std::vector<Candidate> grid(Shape shape, const Settings& settings) {
    std::vector<Candidate> candidates{{}};
    for (const uint32_t unroll : {1, 4})
        for (const uint32_t tile : {8, 16, 32})
            candidates.push_back(Candidate::tiled(tile, unroll));
    if (settings.explore_advanced_tiles) {
        if (shape.n <= 16 || shape.p <= 16) {
            for (const uint32_t partitions : {8, 16, 4, 32, 2})
                for (const uint32_t cols : {2, 1, 4})
                    candidates.push_back(Candidate::split_k(partitions, cols));
        }
        if (shape.n < 4 || shape.m < 16 || shape.p < 16) return candidates;
        struct Layout { uint32_t group_y, rows, cols; };
        constexpr std::array layouts{Layout{1, 8, 2}, Layout{4, 16, 1}, Layout{2, 8, 1},
            Layout{4, 8, 2}, Layout{2, 8, 2}, Layout{2, 4, 2}, Layout{4, 8, 4}, Layout{8, 16, 1}};
        for (const auto& layout : layouts) {
            const auto kernel = shape.m % 4 == 0 && shape.p % 4 != 0 ? RegisterKernel::block_io :
                                                                 RegisterKernel::block_io_store;
            candidates.push_back(Candidate::register_tile(kernel, 16, layout.group_y, 16, layout.rows, layout.cols, 16));
        }
        for (auto schedule : {OperandSchedule::serial, OperandSchedule::prefetch,
                              OperandSchedule::pipeline, OperandSchedule::prefetch_two})
            for (const auto& layout : layouts)
                for (const uint32_t k : {16, 32})
                    candidates.push_back(Candidate::advanced_tile(layout.group_y, k, layout.rows, layout.cols, schedule));
        for (const auto& layout : layouts) {
            candidates.push_back(Candidate::advanced_tile(layout.group_y, 8, layout.rows, layout.cols, OperandSchedule::serial));
            for (const uint32_t grf : {128, 256}) {
                candidates.push_back(Candidate::advanced_tile(layout.group_y, 16, layout.rows, layout.cols, OperandSchedule::pipeline, grf));
                candidates.push_back(Candidate::advanced_tile(layout.group_y, 32, layout.rows, layout.cols, OperandSchedule::pipeline, grf));
            }
        }
        return candidates;
    }
    if (settings.explore_register_tiles) {
        using Kernel = RegisterKernel;
        for (const auto kernel : {Kernel::block_io_store, Kernel::block_io}) {
            if (shape.n < 4 || shape.m < 16 || shape.p < 16) continue;
            if (kernel == Kernel::block_io_store && shape.m % 4 == 0 && shape.p % 4 != 0) continue;
            for (const uint32_t y : {4, 2, 8, 1})
                for (const uint32_t k : {8, 16})
                    for (const uint32_t rows : {8, 16, 4})
                        for (const uint32_t cols : {2, 4, 1})
                            candidates.push_back(Candidate::register_tile(kernel, 16, y, k, rows, cols, k));
        }
        for (const uint32_t y : {2, 4})
            for (const uint32_t rows : {4, 8, 16})
                for (const uint32_t cols : {1, 2, 4})
                    candidates.push_back(Candidate::register_tile(Kernel::subgroup, 16, y, 16, rows, cols, 4));
        for (const uint32_t x : {8, 16})
            for (const uint32_t y : {2, 4, 8})
                for (const uint32_t k : {8, 16, 32})
                    for (const uint32_t rows : {4, 8})
                        for (const uint32_t cols : {2, 4})
                            candidates.push_back(Candidate::register_tile(Kernel::blocked, x, y, k, rows, cols, 4));
    }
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
    auto invalid = [&] { return std::invalid_argument("invalid saved plan: " + path.string()); };
    auto& c = plan.candidate;
    if (!(input >> version >> shape >> c.group_x >> c.group_y >> c.tile >> c.unroll))
        throw invalid();
    const bool grid_panel = version == plan_v8;
    const bool padded_panel = version == plan_v9;
    const bool panel = version == plan_v7 || grid_panel || padded_panel;
    const bool aligned_scratch = version == plan_v11;
    const bool packed = version == plan_v10 || aligned_scratch;
    const bool algebraic = version == plan_v4 || version == plan_v6 || panel || packed;
    const bool grouped = version == plan_v5 || version == plan_v6;
    if (version == plan_v2 || version == plan_v3 || algebraic || grouped) {
        uint32_t kernel = 0;
        if (!(input >> kernel >> c.rows_per_item >> c.cols_per_item))
            throw invalid();
        c.registers = static_cast<RegisterKernel>(kernel);
        if (version != plan_v2) {
            uint32_t schedule = 0;
            if (!(input >> schedule >> c.grf) ||
                (version != plan_v4 && c.registers != RegisterKernel::block_advanced))
                throw invalid();
            c.schedule = static_cast<OperandSchedule>(schedule);
        } else if (c.registers == RegisterKernel::block_advanced) {
            throw invalid();
        }
    } else if (version != plan_v1) {
        throw invalid();
    }
    if (algebraic) {
        uint32_t kind = 0;
        if (!(input >> kind) || kind == 0) throw invalid();
        c.kind = static_cast<PlanKind>(kind);
    }
    if (grouped && (!(input >> c.row_group) || !c.row_group)) throw invalid();
    if (panel && (!c.product_panels() || !(input >> c.row_group >> c.panel_rows))) throw invalid();
    if (grid_panel && (c.kind != PlanKind::strassen_panel_grid || !(input >> c.panel_cols))) throw invalid();
    if (padded_panel && (!(input >> c.panel_cols >> c.plane_pad_lines) || !c.plane_pad_lines)) throw invalid();
    if (packed && (!c.packed_gemm() || !(input >> c.row_group >> c.pitch_pad_lines))) throw invalid();
    if (aligned_scratch && (!(input >> c.scratch_alignment) || !c.scratch_alignment)) throw invalid();
    if (!(input >> std::quoted(plan.device_identity) >> std::quoted(plan.compiler_version) >>
          std::quoted(plan.target) >> std::quoted(plan.cache_key)) || !(input >> std::ws).eof() ||
        plan.device_identity.empty() || plan.compiler_version.empty() || plan.target.empty() || plan.cache_key.empty())
        throw invalid();
    plan.shape = Shape::parse(shape);
    c.validate();
    if (c.decomposed()) static_cast<void>(c.subproblem(plan.shape));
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
        const auto& c = candidate;
        const bool register_tile = c.registers != RegisterKernel::none;
        const bool advanced = c.registers == RegisterKernel::block_advanced;
        const auto grouped_version = c.decomposed() ? plan_v6 : plan_v5;
        const bool grid_panel = c.kind == PlanKind::strassen_panel_grid;
        out << (c.scratch_alignment ? plan_v11 : c.packed_gemm() ? plan_v10 :
                c.plane_pad_lines ? plan_v9 : grid_panel ? plan_v8 : c.product_panels() ? plan_v7 :
                c.row_group ? grouped_version : c.decomposed() ? plan_v4 : advanced ? plan_v3 :
                register_tile ? plan_v2 : plan_v1) << '\n' << shape.text() << '\n'
            << c.group_x << ' ' << c.group_y << ' ' << c.tile << ' ' << c.unroll;
        if (register_tile || c.decomposed())
            out << ' ' << static_cast<uint32_t>(c.registers) << ' ' << c.rows_per_item << ' ' << c.cols_per_item;
        if (advanced || c.decomposed())
            out << ' ' << static_cast<uint32_t>(c.schedule) << ' ' << c.grf;
        if (c.decomposed()) out << ' ' << static_cast<uint32_t>(c.kind);
        if (c.row_group || c.product_panels() || c.packed_gemm()) out << ' ' << c.row_group;
        if (c.product_panels()) out << ' ' << c.panel_rows;
        if (grid_panel || c.plane_pad_lines) out << ' ' << c.panel_cols;
        if (c.plane_pad_lines) out << ' ' << c.plane_pad_lines;
        if (c.packed_gemm()) out << ' ' << c.pitch_pad_lines;
        if (c.scratch_alignment) out << ' ' << c.scratch_alignment;
        out << '\n'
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

Trial Optimizer::compile(Experiment& experiment, const fs::path& save_to, const ResearchOptions& research) const {
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::seconds(settings_.budget_seconds);
    const auto candidates = research.active() ? std::vector<Candidate>{} : grid(experiment.shape, settings_);
    AdaptiveSearch search(experiment.shape, settings_.seed, research.adaptive,
                          research.incumbent ? std::optional{research.incumbent->candidate} : std::nullopt,
                          research.recipes);
    std::vector<Trial> trials;
    trials.reserve(settings_.max_candidates);
    std::vector<Trial*> screened;
    std::vector<Trial*> finalists;
    Trial* baseline = nullptr;
    Trial* incumbent = nullptr;
    bool budget_expired = false;
    std::vector<double> preliminary_medians;

    try {
        const auto exact = reference(experiment.shape, Pattern::exact, case_seed(settings_.seed, Stage::tuning, 0), deadline);
        const auto dense = reference(experiment.shape, Pattern::dense, case_seed(settings_.seed, Stage::tuning, 1), deadline);
        for (size_t i = 0; i < settings_.max_candidates; ++i) {
            if (Clock::now() >= deadline) throw BudgetExpired();
            const auto proposal = research.active() ? search.next() :
                i < candidates.size() ? std::optional{Proposal{candidates[i], "grid", {}}} : std::nullopt;
            if (!proposal) break;
            Trial& trial = trials.emplace_back(proposal->candidate);
            if (research.active()) trial.proposal = proposal->json();
            try {
                experiment.build(trial, deadline);
                if (Clock::now() >= deadline) throw BudgetExpired();
                if (research.incumbent && trial.candidate == research.incumbent->candidate &&
                    (!trial.passed() || trial.build.key() != research.incumbent->cache_key))
                    throw std::runtime_error("incumbent plan failed to reproduce its compiled cache key");
                experiment.validate(trial, exact, Stage::tuning);
                if (Clock::now() >= deadline) throw BudgetExpired();
                experiment.validate(trial, dense, Stage::tuning);
                if (trial.passed()) {
                    screened.push_back(&trial);
                    if (!trial.candidate.tile) baseline = &trial;
                    const auto control = research.active() ? (incumbent ? incumbent : baseline) : nullptr;
                    experiment.screen(trial, control != &trial ? control : nullptr, deadline);
                    if (research.incumbent && trial.candidate == research.incumbent->candidate) {
                        incumbent = &trial;
                        search.observe(trial.candidate, 1.0);
                    } else if (!trial.screen_control.empty()) {
                        search.observe(trial.candidate, median(trial.resident) / median(trial.screen_control));
                    } else if (research.active()) {
                        search.observe(trial.candidate, median(trial.resident));
                    }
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
        if ((settings_.explore_register_tiles || settings_.explore_advanced_tiles || research.active()) && !screened.empty()) {
            // Compiling many variants can bias short consecutive samples as GPU clocks change.
            std::vector<std::vector<double>> preliminary;
            preliminary.reserve(screened.size());
            for (auto trial : screened) preliminary.emplace_back(std::move(trial->resident));
            try {
                experiment.prepare_comparison(screened, dense);
                experiment.measure(screened, Measurement::interleaved_screen, deadline);
            } catch (const BudgetExpired&) {
                for (size_t i = 0; i < screened.size(); ++i) {
                    experiment.log(*screened[i], "tuning_interleaved", elapsed_ns(start),
                        json::object({{"deadline_interrupted_samples", "true"}}));
                    screened[i]->resident = std::move(preliminary[i]);
                }
                throw;
            }
            for (auto trial : screened) experiment.log(*trial, "tuning_interleaved", elapsed_ns(start));
        }
        // Shortlist up to three optimized candidates plus the baseline; ties retain grid order.
        std::ranges::stable_sort(screened, faster);
        for (auto trial : screened)
            if (trial->candidate.tile && finalists.size() < 3) finalists.push_back(trial);
        if (incumbent && incumbent != baseline && std::ranges::find(finalists, incumbent) == finalists.end())
            finalists.push_back(incumbent);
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
            if (incumbent && std::ranges::find(finalists, incumbent) == finalists.end()) finalists.push_back(incumbent);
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
    const auto incumbent_ns = incumbent && incumbent->passed() ? median(incumbent->resident) : INFINITY;
    const auto validation_speedup = baseline_ns / median(winner.resident);
    const SavedPlan saved{experiment.shape, winner.candidate, device_.identity(), compiler_.version(),
                         compiler_.target(), std::string(winner.build.key())};
    saved.save(save_to);
    experiment.log(winner, "selection", search_ns, json::object({
        {"reason", json::quote(fallback ? "verified_naive_fallback" :
            budget_expired ? "best_completed_preliminary_that_passed_validation" :
                             "fastest_tuning_rank_that_passed_validation")},
        {"budget_expired", json::boolean(budget_expired)}, {"attempted_candidates", std::to_string(trials.size())},
        {"finalists", std::to_string(finalists.size())}, {"saved_plan", json::quote(save_to.string())},
        {"baseline_validation_median_ns", json::number(baseline_ns)},
        {"incumbent_validation_median_ns", json::number(incumbent_ns)},
        {"validation_speedup_vs_naive", json::number(validation_speedup)}}));
    std::cout << "saved " << save_to.string();
    if (fallback) std::cout << " (verified naive fallback)";
    if (budget_expired) std::cout << " (search budget reached)";
    std::cout << '\n';
    return std::move(winner);
}
}
