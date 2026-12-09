#include "gemm/optimizer.hpp"

#include <iostream>
#include <vector>

// The matched comparator validates every saved configuration against a shared
// FP64 reference. This utility only compiles the fixed ablation grid.
int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 5 && argc != 7)
            throw std::invalid_argument("usage: prepare-local CLASSICAL_PLAN HALF_K_PLAN OUTPUT_DIR CACHE_DIR "
                                        "[--follow-up STRASSEN_PLAN | --pitch N,M,P]");
        const auto full = SavedPlan::load(argv[1]);
        const auto half = SavedPlan::load(argv[2]);
        const std::string_view mode = argc == 7 ? argv[5] : "";
        if (!mode.empty() && mode != "--follow-up" && mode != "--pitch")
            throw std::invalid_argument("unknown preparation mode");
        const auto shape = mode == "--pitch" ? Shape::parse(argv[6]) : full.shape;
        if (half.shape != Shape{full.shape.n, full.shape.m / 2, full.shape.p})
            throw std::invalid_argument("leaf plan must have the same N and P and half the K");
        const fs::path out = argv[3];
        fs::create_directories(out);
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[4], full.target, device.identity());
        Settings settings;
        settings.scratch_limit = 256ULL * 1024 * 1024;
        const Experiment experiment(runtime, compiler, settings, shape, out / "builds.jsonl");
        const auto configured = [](Candidate candidate, PlanKind kind, uint32_t band) {
            candidate.kind = kind;
            candidate.row_group = band;
            return candidate;
        };
        using enum PlanKind;
        const auto& leaf = half.candidate;
        const auto alternate = Candidate::advanced_tile(2, 16, 8, 2, OperandSchedule::pipeline);
        std::vector<std::pair<std::string_view, Candidate>> configs{
            std::pair{"classical-band4", configured(full.candidate, classical, 4)},
            std::pair{"direct", configured(leaf, split_coeff2_local, 0)},
            std::pair{"direct-band4", configured(leaf, split_coeff2_local, 4)},
            std::pair{"direct-alt", configured(alternate, split_coeff2_local, 0)},
            std::pair{"pass", configured(leaf, pass_middle2_local, 0)},
            std::pair{"pass-band4", configured(leaf, pass_middle2_local, 4)},
            std::pair{"pass-alt", configured(alternate, pass_middle2_local, 0)}
        };
        if (mode == "--follow-up") {
            const auto strassen = SavedPlan::load(argv[6]);
            if (strassen.shape != shape || strassen.candidate.kind != strassen_grouped)
                throw std::invalid_argument("follow-up requires a matched grouped Strassen plan");
            auto base_grf = configured(leaf, pass_middle2_local, 0);
            auto alt_grf = configured(alternate, pass_middle2_local, 0);
            base_grf.grf = alt_grf.grf = 256;
            configs = {{"pass-grf256", base_grf}, {"pass-alt-grf256", alt_grf},
                       {"strassen-band4", configured(strassen.candidate, strassen_grouped, 4)}};
        }
        if (mode == "--pitch") {
            configs = {{"classical", full.candidate}, {"direct", configured(leaf, split_coeff2_local, 0)},
                       {"pass", configured(leaf, pass_middle2_local, 0)},
                       {"direct-packed", configured(leaf, split_coeff2, 0)},
                       {"pass-packed", configured(leaf, pass_middle2, 0)}};
        }
        for (const auto& [name, candidate] : configs) {
            Trial trial(candidate);
            experiment.build(trial, Clock::now() + std::chrono::seconds(45));
            experiment.log(trial, "candidate_build");
            if (!trial.passed()) throw std::runtime_error(std::string(name) + ": " + trial.failure);
            const SavedPlan plan{shape, candidate, device.identity(), compiler.version(),
                                 compiler.target(), std::string(trial.build.key())};
            plan.save(out / (std::string(name) + ".plan"));
        }
        uint32_t count = 0;
        check(zeDeviceGetCacheProperties(device.handle, &count, nullptr), "query cache count");
        std::vector<ze_device_cache_properties_t> caches(count);
        for (auto& cache : caches) cache.stype = ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES;
        check(zeDeviceGetCacheProperties(device.handle, &count, caches.data()), "query cache properties");
        for (size_t i = 0; i < count; ++i)
            std::cout << "Level Zero cache " << i << " bytes " << caches[i].cacheSize
                      << " flags " << caches[i].flags << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
