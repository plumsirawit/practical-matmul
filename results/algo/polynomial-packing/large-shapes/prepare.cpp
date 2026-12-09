#include "gemm/optimizer.hpp"

#include <array>
#include <iostream>

// Build experimental configurations without repeating the expensive CPU
// reference for each one. The matched comparator verifies all outputs before
// reporting timings, and the generated files are inputs to that evaluator.
int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 4) throw std::invalid_argument("usage: prepare-packing SHAPE OUTPUT_DIR CACHE_DIR");
        const auto shape = Shape::parse(argv[1]);
        const fs::path out = argv[2];
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[3],
                                std::to_string(device.ip_version), device.identity());
        Settings settings;
        settings.device_limit = settings.host_limit = 1024ULL * 1024 * 1024;
        settings.scratch_limit = 512ULL * 1024 * 1024;
        const Experiment experiment(runtime, compiler, settings, shape, out / "builds.jsonl");

        using Schedule = OperandSchedule;
        const auto pipeline = Candidate::advanced_tile(8, 16, 16, 1, Schedule::pipeline);
        const auto prefetch4 = Candidate::advanced_tile(4, 32, 16, 1, Schedule::prefetch);
        const auto prefetch8 = Candidate::advanced_tile(8, 32, 16, 1, Schedule::prefetch);
        const auto wide_tile = Candidate::advanced_tile(4, 16, 8, 4, Schedule::prefetch);
        const auto with_kind = [](Candidate leaf, PlanKind kind) {
            leaf.kind = kind;
            return leaf;
        };
        const std::array configs{
            std::pair{"classical-pipeline", pipeline},
            std::pair{"classical-prefetch", prefetch8},
            std::pair{"classical-wide-tile", wide_tile},
            std::pair{"pass2-y4", with_kind(prefetch4, PlanKind::pass_middle2)},
            std::pair{"pass2-y8", with_kind(prefetch8, PlanKind::pass_middle2)},
            std::pair{"direct2-y8", with_kind(prefetch8, PlanKind::split_coeff2)},
            std::pair{"pass4-y8", with_kind(prefetch8, PlanKind::pass_middle4)}
        };
        for (const auto& [name, candidate] : configs) {
            Trial trial(candidate);
            experiment.build(trial, Clock::now() + std::chrono::seconds(45));
            experiment.log(trial, "candidate_build");
            if (!trial.passed()) throw std::runtime_error(std::string(name) + ": " + trial.failure);
            const SavedPlan plan{shape, candidate, device.identity(), compiler.version(),
                                 compiler.target(), std::string(trial.build.key())};
            plan.save(out / (std::string(name) + ".plan"));
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
