#include "gemm/optimizer.hpp"

#include <iostream>

int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 5) throw std::invalid_argument("usage: prepare INCUMBENT_PLAN XMX3_PLAN OUTPUT_DIR CACHE_DIR");
        install_signal_handlers();
        const auto incumbent = SavedPlan::load(argv[1]);
        const auto base = SavedPlan::load(argv[2]);
        if (incumbent.candidate.decomposed() || base.candidate.kind != PlanKind::xmx_fp16x3)
            throw std::invalid_argument("prepare requires a classical incumbent and an FP16 three-product geometry");
        const auto shape = incumbent.shape;
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[4], incumbent.target, device.identity());
        const fs::path out = argv[3];
        Settings settings;
        settings.host_limit = 1120ULL * 1024 * 1024;
        settings.device_limit = 1024ULL * 1024 * 1024;
        settings.scratch_limit = 288ULL * 1024 * 1024;
        const Experiment experiment(runtime, compiler, settings, shape, out / "builds.jsonl");
        auto c = base.candidate;
        auto guard = c;
        guard.kind = PlanKind::xmx_fp16x3_guarded;
        auto compact = guard;
        compact.cols_per_item = guard.cols_per_item > 2 ? 2 : guard.cols_per_item;
        compact.group_y = guard.group_y > 4 ? 4 : guard.group_y;
        if (compact == guard) compact.row_group = guard.row_group ? 0 : 4;
        auto tile = guard;
        tile.kind = PlanKind::xmx_fp16x3_tileguard;
        auto tile_compact = compact;
        tile_compact.kind = PlanKind::xmx_fp16x3_tileguard;
        std::vector<std::pair<std::string_view, Candidate>> candidates{
            {"xmx3", c}, {"guarded", guard}, {"guarded-compact", compact},
            {"tileguard", tile}, {"tileguard-compact", tile_compact}
        };
        if (shape.n >= 2048) {
            auto page = guard;
            page.scratch_alignment = 4096;
            auto large = guard;
            large.scratch_alignment = 2097152;
            candidates.emplace_back("guarded-4k", page);
            candidates.emplace_back("guarded-2m", large);
            large.kind = PlanKind::xmx_fp16x3_tileguard;
            candidates.emplace_back("tileguard-2m", large);
        }
        for (const auto& [name, candidate] : candidates) {
            Trial trial(candidate);
            experiment.build(trial, Clock::now() + std::chrono::seconds(60));
            experiment.log(trial, "candidate_build");
            if (!trial.passed()) {
                if (!candidate.scratch_alignment) throw std::runtime_error(std::string(name) + ": " + trial.failure);
                continue;
            }
            const SavedPlan plan{shape, candidate, device.identity(), compiler.version(), compiler.target(),
                                 std::string(trial.build.key())};
            plan.save(out / (std::string(name) + ".plan"));
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
