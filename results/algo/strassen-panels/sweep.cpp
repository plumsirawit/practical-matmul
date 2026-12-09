#include "gemm/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
int prepare_large(const gemm::SavedPlan& leaf, gemm::Shape shape, const gemm::Runtime& runtime,
                  const gemm::Compiler& compiler, const gemm::fs::path& out, gemm::Settings settings) {
    using namespace gemm;
    if (leaf.candidate.decomposed() || leaf.shape != Shape{2048, 2048, 2048})
        throw std::invalid_argument("large preparation requires the verified 2048 cubed classical leaf");
    settings.host_limit = 1280ULL * 1024 * 1024;
    const Experiment experiment(runtime, compiler, settings, shape, out / "builds.jsonl");
    auto grouped = leaf.candidate;
    grouped.kind = PlanKind::strassen_grouped;
    auto rows512 = grouped;
    rows512.kind = PlanKind::strassen_panel_batch;
    rows512.panel_rows = 512;
    auto rows256 = rows512;
    rows256.panel_rows = 256;
    auto grid = rows512;
    grid.kind = PlanKind::strassen_panel_grid;
    grid.panel_cols = 512;
    const auto& device = runtime.device();
    std::vector<std::pair<std::string_view, Candidate>> candidates{
        {"grouped", grouped}, {"batch-512", rows512}, {"batch-256", rows256}, {"grid-512x512", grid}
    };
    auto classical_grouped = leaf.candidate;
    classical_grouped.row_group = 4;
    if (shape.n == 3072) {
        auto classical_prefetch = leaf.candidate;
        classical_prefetch.tile = classical_prefetch.unroll = 32;
        classical_prefetch.schedule = OperandSchedule::prefetch;
        auto rows384 = rows512;
        rows384.panel_rows = 384;
        auto block_io = rows384;
        block_io.kind = PlanKind::strassen_panel_block_io;
        auto rows192 = block_io;
        rows192.panel_rows = 192;
        rows192.group_y = 4;
        candidates = {{"grouped", grouped}, {"classical", leaf.candidate},
                      {"classical-prefetch", classical_prefetch}, {"classical-band4", classical_grouped},
                      {"batch-384", rows384}, {"block-io-384", block_io}, {"block-io-192", rows192}};
    } else {
        candidates.emplace_back("classical-band4", classical_grouped);
        classical_grouped.row_group = 8;
        candidates.emplace_back("classical-band8", classical_grouped);
    }
    for (const auto& [label, c] : candidates) {
        auto trial = Trial(c);
        experiment.build(trial, Clock::now() + std::chrono::minutes(2));
        experiment.log(trial, "candidate_build");
        if (!trial.passed()) throw std::runtime_error(std::string(label) + ": " + trial.failure);
        const SavedPlan plan{shape, c, device.identity(), compiler.version(), compiler.target(),
                             std::string(trial.build.key())};
        plan.save(out / (std::string(label) + ".plan"));
    }
    return 0;
}
}

int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 5 && argc != 6 && argc != 7)
            throw std::invalid_argument("usage: sweep-panels PLAN OUTPUT_DIR CACHE_DIR SEED "
                                        "[--grid BEST_ROW_PANEL_PLAN | --layout ROW_PANEL_PLAN | "
                                        "--prepare-large | --prepare-nearby]");
        const bool nearby = argc == 6 && std::string_view(argv[5]) == "--prepare-nearby";
        const bool build_large = nearby || (argc == 6 && std::string_view(argv[5]) == "--prepare-large");
        const std::string_view mode = argc == 7 ? argv[5] : "";
        const bool grid_search = mode == "--grid";
        const bool layout_search = mode == "--layout";
        if ((argc == 6 && !build_large) || (argc == 7 && !grid_search && !layout_search))
            throw std::invalid_argument("unknown screening mode");
        install_signal_handlers();
        const auto control_plan = SavedPlan::load(argv[1]);
        const auto full = control_plan.shape;
        const auto half = control_plan.candidate.subproblem(full);
        if (!build_large && control_plan.candidate.kind != PlanKind::strassen_grouped)
            throw std::invalid_argument("screening requires a grouped Strassen control");
        const fs::path out = argv[2];
        fs::create_directories(out);
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[3], control_plan.target, device.identity());
        Settings settings;
        settings.seed = integer(argv[4], UINT64_MAX);
        settings.warmups = 8;
        settings.repeats = 22;
        settings.scratch_limit = 384ULL * 1024 * 1024;
        settings.device_limit = settings.host_limit = 1024ULL * 1024 * 1024;
        if (build_large) {
            const uint32_t size = nearby ? 3072 : 4096;
            return prepare_large(control_plan, {size, size, size}, runtime, compiler, out, settings);
        }
        const auto deadline = Clock::now() + std::chrono::minutes(9);
        const Experiment experiment(runtime, compiler, settings, full, out / "screening.jsonl", true);
        auto control = Trial(control_plan.candidate);
        experiment.build(control, deadline);
        if (!control.passed() || control.build.key() != control_plan.cache_key)
            throw std::runtime_error("failed to replay the grouped Strassen control");
        const auto exact = reference(full, Pattern::exact, case_seed(settings.seed, Stage::tuning, 0), deadline);
        const auto dense = reference(full, Pattern::dense, case_seed(settings.seed, Stage::tuning, 1), deadline);
        experiment.validate(control, exact, Stage::tuning);
        experiment.validate(control, dense, Stage::tuning);
        if (!control.passed()) throw std::runtime_error("grouped control failed screening verification");

        struct Scored {
            SavedPlan plan;
            double ratio;
        };
        std::vector<Scored> screened;
        const auto screen = [&](Candidate c, const std::string& id, std::string_view origin) {
            if (std::ranges::any_of(screened, [&](const auto& prior) { return c == prior.plan.candidate; })) return;
            auto trial = Trial(c);
            experiment.build(trial, deadline);
            experiment.validate(trial, exact, Stage::tuning);
            experiment.validate(trial, dense, Stage::tuning);
            if (trial.passed()) experiment.screen(trial, &control, deadline);
            if (trial.passed() && (grid_search || layout_search)) {
                for (const auto& sample : trial.plan->profile_plan(9)) {
                    check_cancelled();
                    trial.profile_host.push_back(sample.host_ns);
                    trial.plan_span.push_back(sample.span_ns);
                    trial.plan_transforms.push_back(sample.transform_ns);
                    trial.plan_products.push_back(sample.products_ns);
                    trial.plan_recombine.push_back(sample.recombine_ns);
                    if (sample.span_ns <= 0 || sample.span_ns > sample.host_ns ||
                        std::abs(sample.span_ns - sample.transform_ns - sample.products_ns - sample.recombine_ns) > 1.0)
                        trial.profile_issue = "device timeline failed the profiling sanity bounds";
                }
            }
            const double ratio = trial.passed() ? median(trial.resident) / median(trial.screen_control) : 0;
            experiment.log(trial, "tuning_preliminary", 0, json::object({
                {"candidate_id", json::quote(id)}, {"origin", json::quote(origin)},
                {"ratio_to_grouped", trial.passed() ? json::number(ratio) : "null"}}));
            if (!trial.passed()) {
                std::cout << id << " failed " << trial.failure << '\n' << std::flush;
                return;
            }
            SavedPlan saved{full, c, device.identity(), compiler.version(), compiler.target(), std::string(trial.build.key())};
            saved.save(out / (id + ".plan"));
            screened.push_back({std::move(saved), ratio});
            std::cout << full.text() << ' ' << id << ' ' << median(trial.resident) / 1000.0
                      << " us, ratio " << ratio << '\n' << std::flush;
        };
        const auto fastest = [&](auto predicate) -> std::optional<Scored> {
            std::optional<Scored> winner;
            for (const auto& scored : screened)
                if (predicate(scored.plan.candidate) && (!winner || scored.ratio < winner->ratio))
                    winner = scored;
            return winner;
        };
        const auto save_best = [&](std::string_view label, const auto& predicate) {
            const auto winner = fastest(predicate);
            if (!winner) throw std::runtime_error("no verified candidate for " + std::string(label));
            winner->plan.save(out / (std::string(label) + ".plan"));
            std::cout << label << ' ' << winner->ratio << ' ' << winner->plan.candidate.json() << '\n';
        };
        if (grid_search) {
            const auto primary = SavedPlan::load(argv[6]);
            if (primary.shape != full || !primary.candidate.product_panels() || !primary.candidate.panel_rows)
                throw std::invalid_argument("grid screening requires a bounded row-panel plan of the same shape");
            screen(control.candidate, "grouped-phase", "phase_control");
            screen(primary.candidate, "row-phase", "phase_control");
            auto grid = primary.candidate;
            grid.kind = PlanKind::strassen_panel_grid;
            for (const uint32_t split : {1, 2, 4, 8, 16}) {
                grid.panel_cols = split == 1 ? 0 : ceil_div(half.p, split);
                if (grid.panel_cols && grid.panel_cols < 16) continue;
                screen(grid, "grid-col" + std::to_string(split), "fixed_row_geometry");
            }
            const auto is_grid = [](const Candidate& c) { return c.kind == PlanKind::strassen_panel_grid; };
            const auto winner = fastest(is_grid);
            if (!winner) throw std::runtime_error("no grid candidate passed screening");
            auto c = winner->plan.candidate;
            c.panel_rows = std::min(half.n, 2 * c.panel_rows);
            screen(c, "grid-taller", "best_geometry_neighbor");
            c = winner->plan.candidate;
            c.panel_rows = std::max(4U, c.panel_rows / 2);
            screen(c, "grid-shorter", "best_geometry_neighbor");
            c = winner->plan.candidate;
            c.row_group = c.row_group ? 0 : 4;
            screen(c, "grid-band", "best_geometry_neighbor");
            save_best("best-grid", is_grid);
            save_best("best-grid-bounded", [&](const Candidate& c) { return is_grid(c) && c.panel_cols; });
            return 0;
        }
        if (layout_search) {
            const auto primary = SavedPlan::load(argv[6]);
            if (primary.shape != full || !primary.candidate.product_panels() || primary.candidate.panel_cols)
                throw std::invalid_argument("layout screening requires a row-panel plan of the same shape");
            auto base = primary.candidate;
            screen(control.candidate, "grouped-phase", "phase_control");
            base.kind = PlanKind::strassen_panel_batch;
            for (const uint32_t lines : {0, 1, 4, 16, 64}) {
                base.plane_pad_lines = lines;
                screen(base, "strassen-pad" + std::to_string(lines), "fixed_geometry");
            }
            const auto padded = [](const Candidate& c) { return c.plane_pad_lines != 0; };
            const auto best = fastest(padded);
            if (!best) throw std::runtime_error("no padded plan passed screening");
            save_best("best-padded", padded);
            auto winograd = best->plan.candidate;
            winograd.kind = PlanKind::winograd_panel_batch;
            screen(winograd, "winograd-padded", "matched_formula");
            winograd.plane_pad_lines = 0;
            screen(winograd, "winograd", "matched_formula");
            save_best("best-winograd", [](const Candidate& c) { return c.kind == PlanKind::winograd_panel_batch; });
            auto block_io = best->plan.candidate;
            block_io.kind = PlanKind::strassen_panel_block_io;
            screen(block_io, "block-io-padded", "matched_transform_io");
            block_io.plane_pad_lines = 0;
            screen(block_io, "block-io", "matched_transform_io");
            if (full.n >= 3072) {
                auto neighbor = block_io;
                neighbor.panel_rows = std::max(4U, base.panel_rows / 2);
                screen(neighbor, "block-io-shorter", "best_geometry_neighbor");
                neighbor.panel_rows = std::min(half.n, 2 * base.panel_rows);
                screen(neighbor, "block-io-taller", "best_geometry_neighbor");
            }
            save_best("best-block-io", [](const Candidate& c) { return c.kind == PlanKind::strassen_panel_block_io; });
            return 0;
        }
        for (const auto kind : {PlanKind::strassen_panel, PlanKind::strassen_panel_batch}) {
            auto seed = control_plan.candidate;
            seed.kind = kind;
            const auto label = kind == PlanKind::strassen_panel ? "multi-" : "batch-";
            for (const uint32_t split : {1, 2, 4, 8}) {
                seed.panel_rows = split == 1 ? 0 : ceil_div(half.n, split);
                screen(seed, label + std::to_string(split), "fixed_geometry");
            }
        }
        const auto batched = [](const Candidate& c) { return c.kind == PlanKind::strassen_panel_batch; };
        const auto bounded = [](const Candidate& c) { return c.panel_rows != 0; };
        for (const auto& selected : {fastest(batched), fastest(bounded)}) {
            if (!selected) continue;
            const auto base = selected->plan.candidate;
            auto c = base;
            c.row_group = 4;
            const std::string prefix = base.algorithm() == "strassen_panel_batch" ? "batch" : "multi";
            const auto suffix = "-" + std::to_string(base.panel_rows);
            screen(c, prefix + "-band4" + suffix, "best_geometry_neighbor");
            c = base;
            c.group_y = c.group_y == 2 ? 4 : std::max(2U, c.group_y / 2);
            screen(c, prefix + "-group" + std::to_string(c.group_y) + suffix, "best_geometry_neighbor");
            c = base;
            c.schedule = c.schedule == OperandSchedule::pipeline ? OperandSchedule::prefetch : OperandSchedule::pipeline;
            screen(c, prefix + "-" + std::string(name(c.schedule)) + suffix, "best_geometry_neighbor");
        }
        save_best("best", [](const Candidate&) { return true; });
        save_best("best-bounded", bounded);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
