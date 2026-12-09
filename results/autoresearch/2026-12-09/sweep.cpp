#include "gemm/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
using namespace gemm;

struct RankedPlan {
    SavedPlan plan;
    double ratio, median_ns;
};

std::string label(PlanKind kind) {
    switch (kind) {
    case PlanKind::classical: return "raw";
    case PlanKind::packed_fp32: return "packed";
    case PlanKind::packed_b_fp32: return "packed-b";
    case PlanKind::xmx_bf16x6: return "xmx6";
    case PlanKind::xmx_fp16x3: return "xmx3";
    case PlanKind::xmx_fp16x3_guarded: return "guarded";
    case PlanKind::xmx_fp16x3_tileguard: return "tileguard";
    default: throw std::logic_error("unexpected GEMM search family");
    }
}

Candidate variant(Candidate base, PlanKind kind, uint32_t gap = 0) {
    base.kind = kind;
    base.pitch_pad_lines = gap;
    return base;
}

std::vector<Candidate> seeds(const SavedPlan& base) {
    using S = OperandSchedule;
    using K = PlanKind;
    const auto n = base.shape.n;
    const auto build = Candidate::advanced_tile;
    const auto pipe = build(4, 16, 16, 1, S::pipeline, 0, 0);
    const auto prefetch = build(4, 32, 16, 1, S::prefetch, 0, 0);
    const auto wide = build(2, 16, 8, 2, S::pipeline, 0, 0);
    std::vector<Candidate> candidates{base.candidate, pipe, prefetch, wide,
        build(8, 16, 16, 1, S::pipeline, 0, 0), build(8, 16, 16, 1, S::pipeline, 0, 4),
        build(3, 16, 16, 1, S::pipeline, 256, 2), build(4, 32, 8, 2, S::prefetch_two, 0, 8),
        build(2, 32, 16, 1, S::prefetch, 0, 4), build(2, 16, 16, 2, S::pipeline, 256, 0)};
    for (auto kind : {K::packed_fp32, K::packed_b_fp32}) {
        if (kind == K::packed_b_fp32 && base.shape.m % 16) continue;
        for (auto geometry : {base.candidate, pipe, prefetch, wide})
            for (uint32_t pad : {0U, 1U, 2U})
                candidates.push_back(variant(geometry, kind, pad));
    }
    for (auto kind : {K::xmx_fp16x3, K::xmx_bf16x6}) {
        for (uint32_t y : {2U, 4U, 8U})
            for (const auto geometry : {std::pair{8U, 2U}, {16U, 2U}, {16U, 4U}, {8U, 1U}})
                candidates.push_back(variant(build(y, 16, geometry.first, geometry.second, S::serial, 0, 0), kind));
        candidates.push_back(variant(build(4, 16, 16, 2, S::prefetch, 0, 4), kind, 1));
        candidates.push_back(variant(build(4, 16, 16, 4, S::prefetch, 256, 0), kind, n >= 2048 ? 1 : 0));
    }
    return candidates;
}

std::vector<Candidate> large_seeds(Candidate base) {
    using S = OperandSchedule;
    std::vector<Candidate> candidates;
    for (auto kind : {PlanKind::xmx_fp16x3_guarded, PlanKind::xmx_fp16x3_tileguard}) {
        base.kind = kind;
        for (const uint32_t gap : {0U, 1U, 2U, 4U}) candidates.push_back(variant(base, kind, gap));
        for (const uint32_t band : {0U, 8U, 16U}) {
            auto c = base;
            c.row_group = band;
            candidates.push_back(c);
        }
        auto c = base;
        c.group_y = 2;
        candidates.push_back(c);
        c = base;
        c.group_y = 8;
        c.cols_per_item = 2;
        candidates.push_back(c);
        c = base;
        c.schedule = S::prefetch_two;
        candidates.push_back(c);
        c = base;
        c.scratch_alignment = 2097152;
        candidates.push_back(c);
    }
    return candidates;
}
}

int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 6 && argc != 7)
            throw std::invalid_argument("usage: sweep INCUMBENT_PLAN OUTPUT_DIR CACHE_DIR SEED BUDGET_SECONDS [XMX_PLAN]");
        install_signal_handlers();
        const auto incumbent = SavedPlan::load(argv[1]);
        std::optional<Candidate> large_base;
        if (argc == 7) {
            large_base = SavedPlan::load(argv[6]).candidate;
            if (!large_base->xmx_gemm() || large_base->kind == PlanKind::xmx_bf16x6)
                throw std::invalid_argument("large refinement requires a three-product XMX plan");
        }
        if (incumbent.candidate.registers != RegisterKernel::block_advanced || incumbent.candidate.decomposed())
            throw std::invalid_argument("search requires a saved advanced classical incumbent");
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[3], incumbent.target, device.identity());
        Settings settings;
        settings.seed = integer(argv[4], UINT64_MAX);
        settings.budget_seconds = static_cast<unsigned>(integer(argv[5], 900));
        settings.max_candidates = 100;
        settings.warmups = incumbent.shape.n >= 4096 ? 4 : 7;
        settings.repeats = incumbent.shape.n >= 4096 ? 10 : 20;
        settings.host_limit = 1280ULL * 1024 * 1024;
        settings.device_limit = 1024ULL * 1024 * 1024;
        settings.scratch_limit = 288ULL * 1024 * 1024;
        const auto deadline = Clock::now() + std::chrono::seconds(settings.budget_seconds);
        const fs::path out = argv[2];
        const Experiment experiment(runtime, compiler, settings, incumbent.shape, out / "screening.jsonl", true);
        Trial control(incumbent.candidate);
        experiment.build(control, deadline);
        if (!control.passed() || control.build.key() != incumbent.cache_key)
            throw std::runtime_error("failed to replay the incumbent");
        const auto exact = reference(incumbent.shape, Pattern::exact, case_seed(settings.seed, Stage::tuning, 0), deadline);
        const auto dense = reference(incumbent.shape, Pattern::dense, case_seed(settings.seed, Stage::tuning, 1), deadline);
        experiment.validate(control, exact, Stage::tuning);
        experiment.validate(control, dense, Stage::tuning);
        if (!control.passed()) throw std::runtime_error("incumbent failed the screening references");

        std::vector<RankedPlan> ranking;
        std::vector<Candidate> tried;
        const auto measure = [&](Candidate c, std::string_view origin) {
            check_cancelled();
            if (Clock::now() >= deadline) throw BudgetExpired();
            if (std::ranges::find(tried, c) != tried.end() || tried.size() >= settings.max_candidates) return;
            tried.push_back(c);
            Trial trial(c);
            experiment.build(trial, deadline);
            experiment.validate(trial, exact, Stage::tuning);
            experiment.validate(trial, dense, Stage::tuning);
            if (trial.passed()) {
                control.resident.clear();
                std::array pair{&trial, &control};
                experiment.measure(pair, Measurement::ranking, deadline);
                trial.screen_control = control.resident;
            }
            const double ratio = trial.passed() ? median(trial.resident) / median(trial.screen_control) : INFINITY;
            experiment.log(trial, "tuning_paired", 0, json::object({{"origin", json::quote(origin)},
                           {"ratio_to_incumbent", std::isfinite(ratio) ? json::number(ratio) : "null"}}));
            if (!std::isfinite(ratio)) return;
            const SavedPlan plan{incumbent.shape, c, device.identity(), compiler.version(), compiler.target(),
                                 std::string(trial.build.key())};
            ranking.push_back({plan, ratio, median(trial.resident)});
        };
        const auto family_best = [&](PlanKind kind) -> std::optional<RankedPlan> {
            std::optional<RankedPlan> result;
            const auto score = [&](const RankedPlan& r) { return large_base ? r.median_ns : r.ratio; };
            for (const auto& r : ranking)
                if (r.plan.candidate.kind == kind && (!result || score(*result) > score(r))) result = r;
            return result;
        };
        using K = PlanKind;
        using S = OperandSchedule;
        const auto families = large_base ? std::vector{K::xmx_fp16x3_guarded, K::xmx_fp16x3_tileguard} :
            std::vector{K::classical, K::packed_fp32, K::packed_b_fp32, K::xmx_bf16x6, K::xmx_fp16x3};
        try {
            for (const auto c : large_base ? large_seeds(*large_base) : seeds(incumbent)) measure(c, "fixed_grid");
            for (const auto kind : families) {
                const auto leader = family_best(kind);
                if (!leader) continue;
                const auto c = leader->plan.candidate;
                auto next = c;
                next.group_y = c.group_y <= 4 ? c.group_y + 1 : c.group_y / 2;
                measure(next, "leader_group_size");
                next = c;
                next.row_group = c.row_group ? 0 : 4;
                measure(next, "leader_traversal");
                next = c;
                next.schedule = c.schedule == S::prefetch ? S::serial : S::prefetch;
                measure(next, "leader_prefetch");
                next = c;
                next.grf = c.grf == 256 ? 128 : 256;
                measure(next, "leader_grf");
                if (c.packed_gemm()) measure(variant(c, c.kind, c.pitch_pad_lines == 1 ? 3 : 1), "leader_pitch");
            }
        } catch (const BudgetExpired&) {
            std::cout << "Screen deadline reached, retaining completed comparisons\n";
        }
        for (const auto kind : families) {
            const auto best = family_best(kind);
            if (!best) continue;
            best->plan.save(out / (label(kind) + ".plan"));
            std::cout << label(kind) << " ratio " << best->ratio << ' ' << best->plan.candidate.json() << '\n';
            if (!large_base || Clock::now() >= deadline) continue;
            Trial profiled(best->plan.candidate);
            experiment.build(profiled, deadline);
            experiment.validate(profiled, dense, Stage::tuning);
            if (!profiled.passed()) continue;
            for (const auto& sample : profiled.plan->profile_plan(6)) {
                profiled.profile_host.push_back(sample.host_ns);
                profiled.plan_span.push_back(sample.span_ns);
                profiled.plan_transforms.push_back(sample.transform_ns);
                profiled.plan_products.push_back(sample.products_ns);
                profiled.plan_recombine.push_back(sample.recombine_ns);
                if (sample.span_ns <= 0 || sample.span_ns > sample.host_ns)
                    profiled.profile_issue = "device timeline failed the profiling sanity bounds";
            }
            experiment.log(profiled, "tuning_profiled_winner");
        }
        return ranking.empty() ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
