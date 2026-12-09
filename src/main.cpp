#include "gemm/optimizer.hpp"
#include "gemm/compiler.hpp"
#include "gemm/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>

namespace gemm {
void selftest() {
    if (ceil_div(UINT32_MAX, 16) != 268435456 ||
        timestamp_ns(254, 2, 8, 1'000'000'000) != 4 ||
        timestamp_ns(UINT64_MAX - 1, 2, 64, 1'000'000'000) != 4 ||
        timestamp_ns(0, 192, 32, 19'200'000) != 10'000)
        throw std::runtime_error("core arithmetic test failed");
    try { multiply(SIZE_MAX, 2); }
    catch (const std::overflow_error&) { return; }
    throw std::runtime_error("overflow test failed");
}

void vector_add(const Runtime& runtime, const Compiler& compiler) {
    const auto source = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels/vector_add.cl");
    Build build;
    compiler.build(source, "vector_add", "", Clock::now() + std::chrono::seconds(30), build);
    std::string log;
    auto module = runtime.module(build.binary, log);
    auto kernel = create_kernel(module, "vector_add");
    constexpr uint32_t count = 1009;
    constexpr uint32_t group = 64;
    constexpr size_t bytes = sizeof(float) * count;
    auto a = runtime.allocate(bytes);
    auto b = runtime.allocate(bytes);
    auto c = runtime.allocate(bytes);
    auto ha = runtime.allocate(bytes, AllocationKind::host);
    auto hb = runtime.allocate(bytes, AllocationKind::host);
    auto hc = runtime.allocate(bytes, AllocationKind::host);
    argument(kernel, 0, a.data());
    argument(kernel, 1, b.data());
    argument(kernel, 2, c.data());
    argument(kernel, 3, count);
    check(zeKernelSetGroupSize(kernel.get(), group, 1, 1), "zeKernelSetGroupSize(vector_add)");
    const ze_group_count_t groups{ceil_div(count, group), 1, 1};
    auto upload = runtime.list();
    copy(upload, a, ha);
    barrier(upload);
    copy(upload, b, hb);
    barrier(upload);
    copy(upload, c, hc);
    barrier(upload);
    close(upload);
    auto download = runtime.list();
    barrier(download);
    copy(download, hc, c);
    close(download);
    auto ordinary = runtime.list();
    launch(ordinary, kernel, groups);
    barrier(ordinary);
    close(ordinary);
    const auto* xa = static_cast<float*>(ha.data());
    const auto* xb = static_cast<float*>(hb.data());
    auto* xc = static_cast<float*>(hc.data());
    auto prepare = [&](int pass) {
        for (uint32_t i = 0; i < count; ++i) {
            static_cast<float*>(ha.data())[i] = static_cast<float>(i) - 7 * pass;
            static_cast<float*>(hb.data())[i] = 3 * pass - static_cast<float>(i) / 2;
            xc[i] = std::numeric_limits<float>::quiet_NaN();
        }
        runtime.submit(upload);
    };
    auto verify = [&] {
        runtime.submit(download);
        for (uint32_t i = 0; i < count; ++i)
            if (xc[i] != xa[i] + xb[i]) throw std::runtime_error("vector-add mismatch at index " + std::to_string(i));
    };
    auto result = std::string("null");
    for (int pass = 0; pass < 2; ++pass) {
        prepare(pass);
        runtime.submit(ordinary);
        verify();
    }
    if (runtime.device().timer_hz && runtime.device().properties.kernelTimestampValidBits) {
        Timestamp timestamp(runtime);
        auto profiled = runtime.list();
        launch(profiled, kernel, groups, timestamp.event());
        barrier(profiled);
        close(profiled);
        std::vector<double> host, global, context;
        for (int pass = 2; pass < 5; ++pass) {
            prepare(pass);
            const auto time = timestamp.measure(runtime, profiled);
            verify();
            if (!(time.global_ns > 0 && time.context_ns > 0 && time.global_ns <= time.host_ns &&
                  time.context_ns <= time.host_ns))
                throw std::runtime_error("vector-add timestamps failed the duration sanity check");
            host.push_back(time.host_ns);
            global.push_back(time.global_ns);
            context.push_back(time.context_ns);
        }
        result = json::object({{"host_ns", json::samples(host)}, {"kernel_global_ns", json::samples(global)},
                               {"kernel_context_ns", json::samples(context)}});
    }
    std::cout << json::object({{"test", json::quote("vector_add")}, {"status", json::quote("pass")},
        {"count", std::to_string(count)}, {"cache_key", json::quote(build.key)},
        {"cache_hit", json::boolean(build.cache_hit)}, {"offline_ns", json::number(build.offline_ns)},
        {"ocloc_version", json::quote(compiler.version())}, {"flags", json::quote(build.flags)},
        {"compiler_log", json::quote(build.compiler_log)}, {"module_log", json::quote(log)}, {"timestamps", result}}) << '\n';
}
void xmx_probe(const Runtime& runtime, const Compiler& compiler) {
    const auto& limits = runtime.device().compute;
    const std::span subgroups(limits.subGroupSizes,
        std::min(limits.numSubGroupSizes, uint32_t{ZE_SUBGROUPSIZE_COUNT}));
    if (subgroups.empty() || *std::ranges::min_element(subgroups) != 16)
        throw Unavailable("the XMX probe requires the SIMD16 matrix intrinsic ABI");
    const auto source = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels/xmx_probe.cl");
    Build build;
    compiler.build(source, "xmx_probe:fp16_fp32", "", Clock::now() + std::chrono::seconds(30), build);
    std::string module_log;
    auto module = runtime.module(build.binary, module_log);
    auto kernel = create_kernel(module, "xmx_probe");
    constexpr Shape shape{8, 16, 16};
    constexpr size_t a_bytes = size_t{shape.n} * shape.m * sizeof(uint16_t);
    constexpr size_t b_bytes = size_t{shape.m} * shape.p * sizeof(uint16_t);
    constexpr size_t c_bytes = size_t{shape.n} * shape.p * sizeof(float);
    const auto a = runtime.allocate(a_bytes), b = runtime.allocate(b_bytes), c = runtime.allocate(c_bytes);
    const auto ha = runtime.allocate(a_bytes, AllocationKind::host);
    const auto hb = runtime.allocate(b_bytes, AllocationKind::host);
    const auto hc = runtime.allocate(c_bytes, AllocationKind::host);
    argument(kernel, 0, a.data());
    argument(kernel, 1, b.data());
    argument(kernel, 2, c.data());
    check(zeKernelSetGroupSize(kernel.get(), 16, 1, 1), "zeKernelSetGroupSize(xmx_probe)");
    auto commands = runtime.list();
    copy(commands, a, ha);
    copy(commands, b, hb);
    copy(commands, c, hc);
    barrier(commands);
    launch(commands, kernel, {1, 1, 1});
    barrier(commands);
    copy(commands, hc, c);
    close(commands);

    // These five exact FP16 encodings cover the signed-integer reference domain.
    constexpr std::array<uint16_t, 5> half_bits{0xc000, 0xbc00, 0, 0x3c00, 0x4000};
    auto encode = [&](const std::vector<float>& input, const Buffer& destination) {
        std::ranges::transform(input, static_cast<uint16_t*>(destination.data()), [&](float x) {
            return half_bits.at(static_cast<int>(x) + 2);
        });
    };
    for (size_t i = 0; i < 3; ++i) {
        const auto test = reference(shape, Pattern::exact, case_seed(20261209, Stage::validation, i));
        encode(test.a, ha);
        encode(test.b, hb);
        auto* output = static_cast<float*>(hc.data());
        std::fill_n(output, test.expected.size(), std::numeric_limits<float>::quiet_NaN());
        runtime.submit(commands);
        if (!verify(test, std::span<const float>(output, test.expected.size())).passed)
            throw std::runtime_error("XMX FP16-to-FP32 capability probe failed verification");
    }
    std::cout << json::object({{"test", json::quote("xmx_probe")},
        {"contract", json::quote("fp16_inputs_fp32_accumulation")}, {"status", json::quote("pass")},
        {"shape_nmp", shape.json()}, {"verified_inputs", "3"}, {"cache_key", json::quote(build.key)},
        {"ocloc_version", json::quote(compiler.version())}, {"compiler_log", json::quote(build.compiler_log)},
        {"module_log", json::quote(module_log)}}) << '\n';
}

}

int main(int argc, char** argv) {
    using namespace gemm;
    bool skip = false;
    try {
        install_signal_handlers();
        const std::string_view command = argc > 1 ? argv[1] : "--help";
        Settings settings;
        ResearchOptions research;
        uint32_t device_id = 0x64a0;
        std::string uuid, target, suite_name;
        std::string algorithm = "naive";
        fs::path ocloc = GEMM_OCLOC;
        fs::path cache = GEMM_CACHE_DIR;
        fs::path results = "results/experiments.jsonl";
        fs::path load_plan, save_plan, leaf_plan, incumbent_plan, recipe_file;
        uint32_t tile = 16, unroll = 4, grf = 0, row_group = 0;
        std::optional<uint32_t> panel_rows, panel_cols, plane_pad_lines, pitch_pad_lines, scratch_alignment;
        std::optional<Shape> geometry;
        OperandSchedule schedule = OperandSchedule::pipeline;
        std::vector<Shape> shapes;
        bool help = command == "--help" || command == "help";
        bool candidate_limit_given = false, scratch_limit_given = false, schedule_given = false;
        for (int i = 2; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--help") { help = true; continue; }
            if (option == "--stress-zeros") { settings.diagnostic = Pattern::structural_zeros; continue; }
            if (option == "--stress-packing") { settings.diagnostic = Pattern::coefficient_imbalance; continue; }
            if (option == "--stress-operand-range") { settings.diagnostic = Pattern::operand_range; continue; }
            if (option == "--stress-coherent-rounding") { settings.diagnostic = Pattern::coherent_rounding; continue; }
            if (option == "--stress-localized-range") { settings.diagnostic = Pattern::localized_range; continue; }
            if (option == "--advanced-tiles") { settings.explore_advanced_tiles = true; continue; }
            if (option == "--adaptive") { research.adaptive = true; continue; }
            if (option == "--explore-register-tiles") { settings.explore_register_tiles = true; continue; }
            if (option == "--skip-unavailable") { skip = true; continue; }
            if (option == "--no-timestamps") { settings.timestamps = false; continue; }
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(option));
            const std::string_view value = argv[++i];
            if (option == "--device") device_id = static_cast<uint32_t>(integer(value.starts_with("0x") ? value.substr(2) : value, 0xffff, 16));
            else if (option == "--uuid") uuid = value;
            else if (option == "--target") target = value;
            else if (option == "--ocloc") ocloc = value;
            else if (option == "--cache") cache = value;
            else if (option == "--shape") shapes.push_back(Shape::parse(value));
            else if (option == "--suite") suite_name = value;
            else if (option == "--algorithm") algorithm = value;
            else if (option == "--results") results = value;
            else if (option == "--plan") load_plan = value;
            else if (option == "--leaf-plan") leaf_plan = value;
            else if (option == "--save-plan") save_plan = value;
            else if (option == "--incumbent") incumbent_plan = value;
            else if (option == "--recipe-file") recipe_file = value;
            else if (option == "--feedback") settings.feedback = value;
            else if (option == "--row-group") row_group = static_cast<uint32_t>(integer(value, 16));
            else if (option == "--panel-rows") panel_rows = static_cast<uint32_t>(integer(value, UINT32_MAX));
            else if (option == "--panel-cols") panel_cols = static_cast<uint32_t>(integer(value, UINT32_MAX));
            else if (option == "--plane-pad-lines") plane_pad_lines = static_cast<uint32_t>(integer(value, UINT32_MAX));
            else if (option == "--pitch-pad-lines") pitch_pad_lines = static_cast<uint32_t>(integer(value, 4));
            else if (option == "--scratch-alignment") scratch_alignment = static_cast<uint32_t>(integer(value, 2097152));
            else if (option == "--tile") tile = static_cast<uint32_t>(integer(value, 32));
            else if (option == "--geometry") geometry = Shape::parse(value);
            else if (option == "--stress-quadrant") {
                if (value == "11") settings.diagnostic = Pattern::structural_zeros;
                else if (value == "12") settings.diagnostic = Pattern::structural_zeros_12;
                else if (value == "21") settings.diagnostic = Pattern::structural_zeros_21;
                else if (value == "22") settings.diagnostic = Pattern::structural_zeros_22;
                else throw std::invalid_argument("stress quadrant must be 11, 12, 21, or 22");
            }
            else if (option == "--schedule") { schedule = parse_schedule(value); schedule_given = true; }
            else if (option == "--memory") {
                if (value != "device" && value != "shared") throw std::invalid_argument("memory must be device or shared");
                settings.shared_allocations = value == "shared";
            } else if (option == "--grf") grf = static_cast<uint32_t>(integer(value, 256));
            else if (option == "--unroll") unroll = static_cast<uint32_t>(integer(value, 4));
            else if (option == "--max-candidates") {
                settings.max_candidates = integer(value, 1000);
                candidate_limit_given = true;
            }
            else if (option == "--budget-seconds") settings.budget_seconds = static_cast<unsigned>(integer(value, 86400));
            else if (option == "--scratch-limit-bytes") {
                settings.scratch_limit = integer(value, SIZE_MAX);
                scratch_limit_given = true;
            }
            else if (option == "--seed") settings.seed = integer(value, UINT64_MAX);
            else if (option == "--validation-seed") settings.validation_seed = integer(value, UINT64_MAX);
            else if (option == "--repeats") settings.repeats = integer(value, 100000);
            else if (option == "--warmups") settings.warmups = integer(value, 100000);
            else if (option == "--gpu-limit-mib") settings.device_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else if (option == "--host-limit-mib") settings.host_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else throw std::invalid_argument("unknown option " + std::string(option));
        }
        if (help) {
            std::cout << "gemm probe|smoke|xmx-probe|selftest|bench|tune\n"
                "Device: --device HEX_ID --uuid HEX_UUID --ocloc PATH --target OCLOC_IP --cache DIR\n"
                "Bench: (--shape N,M,P | --suite smoke|quick|research|opt-in) --algorithm naive|tiled|block_io|block_io_store|block_advanced|split_k|best\n"
                "       --tile 8|16|32 --unroll 1|4   or   bench --plan PATH\n"
                "       block_advanced: --schedule serial|prefetch|prefetch_two|pipeline --grf 0|128|256 [--geometry Y,MR,NR] [--row-group 0|2|4|8|16]\n"
                "Tune:  (--shape N,M,P | --suite NAME) --max-candidates N --budget-seconds N --save-plan PATH [--explore-register-tiles | --advanced-tiles]\n"
                "       [--adaptive] [--recipe-file PATH] [--incumbent PATH] [--feedback PATH] [--validation-seed UINT64]\n"
                "       Algebraic plans: strassen|strassen_batched|strassen_grouped|strassen_vector|winograd\n"
                "                        strassen_fused|strassen_local|strassen_hybrid|strassen_local_packed\n"
                "                        strassen_panel|strassen_panel_batch|strassen_panel_block_io [--panel-rows N]\n"
                "                        strassen_panel_grid [--panel-rows N] [--panel-cols P]\n"
                "                        winograd_panel_batch [--panel-rows N]\n"
                "                        packed_fp32|packed_b_fp32|xmx_bf16x6|xmx_fp16x3 [--pitch-pad-lines 0..4]\n"
                "                        xmx_fp16x3_guarded|xmx_fp16x3_tileguard [--pitch-pad-lines 0..4]\n"
                "                        xmx_fp16x3_tileguard_io [--pitch-pad-lines 0..4]\n"
                "       Packed GEMM: --scratch-alignment 4096|2097152 requests a device buffer alignment\n"
                "       Panel algorithms: --plane-pad-lines N adds 64-byte units between product planes\n"
                "                        pass_middle2|pass_middle4|split_coeff2|split_coeff4|pass_middle2_local|split_coeff2_local\n"
                "       [--leaf-plan PATH] [--save-plan PATH] [--stress-quadrant 11|12|21|22 | --stress-packing | --stress-operand-range]\n"
                "       --stress-coherent-rounding checks same-sign products near FP16 rounding boundaries\n"
                "       --stress-localized-range puts out-of-range values in one row and column\n"
                "       --seed UINT64 --warmups N --repeats N --results PATH --no-timestamps\n"
                "       --gpu-limit-mib N --host-limit-mib N --scratch-limit-bytes N --memory device|shared\n";
            return 0;
        }
        if (command == "selftest") { selftest(); reference_selftest(); autoresearch_selftest(); return 0; }
        const bool searching = command == "tune" || (command == "bench" && algorithm == "best");
        const bool research_requested = research.adaptive || !recipe_file.empty() || !incumbent_plan.empty();
        if ((research_requested || !settings.feedback.empty()) && !searching)
            throw std::invalid_argument("autoresearch options require tuning");
        if (research_requested && (settings.explore_register_tiles || settings.explore_advanced_tiles))
            throw std::invalid_argument("choose an autoresearch strategy or an exploration grid");
        if (research.adaptive && !candidate_limit_given) settings.max_candidates = 40;
        if (!recipe_file.empty()) research.recipes = load_recipes(recipe_file);
        if ((settings.explore_register_tiles || settings.explore_advanced_tiles) && !searching)
            throw std::invalid_argument("an exploration grid requires tuning");
        if (settings.explore_advanced_tiles && !candidate_limit_given)
            settings.max_candidates = 150;
        std::optional<SavedPlan> saved, leaf;
        Candidate candidate;
        const auto advanced = [&](uint32_t default_y) {
            const auto g = geometry.value_or(Shape{default_y, 8, 2});
            return Candidate::advanced_tile(g.n, tile, g.m, g.p, schedule, grf, row_group);
        };
        if (command == "bench" || command == "tune") {
            if (!suite_name.empty() && !shapes.empty()) throw std::invalid_argument("choose --shape or --suite");
            if (!suite_name.empty()) shapes = suite(suite_name);
            if (!load_plan.empty()) {
                if (command != "bench" || searching || !shapes.empty() || !leaf_plan.empty())
                    throw std::invalid_argument("--plan is a standalone bench input");
                saved = SavedPlan::load(load_plan);
                shapes.push_back(saved->shape);
                candidate = saved->candidate;
                if (target.empty()) target = saved->target;
            } else {
                if (algorithm == "tiled") candidate = Candidate::tiled(tile, unroll);
                else if (algorithm == "block_io" || algorithm == "block_io_store") {
                    const auto kernel = algorithm == "block_io" ? RegisterKernel::block_io : RegisterKernel::block_io_store;
                    candidate = Candidate::register_tile(kernel, 16, 4, tile, 8, 2, tile);
                } else if (algorithm == "block_advanced") {
                    candidate = advanced(4);
                } else if (algorithm == "split_k") {
                    candidate = Candidate::split_k(8, 2);
                } else if (const auto kind = algebraic_plan(algorithm)) {
                    if (command != "bench") throw std::invalid_argument("algebraic plans are explicit benchmarks");
                    if (!leaf_plan.empty()) {
                        leaf = SavedPlan::load(leaf_plan);
                        if (leaf->candidate.decomposed())
                            throw std::invalid_argument("an algebraic plan requires a classical leaf");
                        candidate = leaf->candidate;
                        if (target.empty()) target = leaf->target;
                    } else {
                        candidate.kind = *kind;
                        if (candidate.xmx_gemm() && !schedule_given) schedule = OperandSchedule::serial;
                        candidate = candidate.combined_products() || candidate.local_coefficients() ||
                            candidate.product_panels() || candidate.packed_gemm() || geometry || row_group
                            ? advanced(1) : Candidate::tiled(tile, unroll);
                    }
                    candidate.kind = *kind;
                } else if (algorithm != "naive" && algorithm != "best")
                    throw std::invalid_argument("unknown algorithm " + algorithm);
            }
            if (settings.explore_register_tiles && settings.explore_advanced_tiles)
                throw std::invalid_argument("choose one exploration grid");
            if (shapes.empty()) throw std::invalid_argument("provide --shape or --suite");
            if (panel_rows) {
                if (command != "bench" || saved || !candidate.product_panels())
                    throw std::invalid_argument("--panel-rows applies to a new panel algorithm benchmark");
                candidate.panel_rows = *panel_rows;
            }
            if (panel_cols) {
                if (command != "bench" || saved || candidate.kind != PlanKind::strassen_panel_grid)
                    throw std::invalid_argument("--panel-cols applies to a new grid Strassen benchmark");
                candidate.panel_cols = *panel_cols;
            }
            if (plane_pad_lines) {
                if (command != "bench" || saved || !candidate.product_panels())
                    throw std::invalid_argument("--plane-pad-lines applies to a new panel algorithm benchmark");
                candidate.plane_pad_lines = *plane_pad_lines;
            }
            if (pitch_pad_lines) {
                if (command != "bench" || saved || !candidate.packed_gemm())
                    throw std::invalid_argument("--pitch-pad-lines applies to a new packed GEMM benchmark");
                candidate.pitch_pad_lines = *pitch_pad_lines;
            }
            if (scratch_alignment) {
                if (command != "bench" || saved || !candidate.packed_gemm())
                    throw std::invalid_argument("--scratch-alignment applies to a new packed GEMM benchmark");
                candidate.scratch_alignment = *scratch_alignment;
            }
            if (row_group && (command != "bench" || saved || leaf ||
                (algorithm != "block_advanced" && (!candidate.decomposed() || candidate.combined_products()))))
                throw std::invalid_argument("--row-group applies to a new advanced benchmark with a 2D product grid");
            if (!incumbent_plan.empty()) {
                research.incumbent = SavedPlan::load(incumbent_plan);
                if (shapes.size() != 1 || shapes.front() != research.incumbent->shape ||
                    research.incumbent->candidate.decomposed() || settings.max_candidates < 2)
                    throw std::invalid_argument("incumbent requires its original shape, a classical plan, and room for two candidates");
                if (target.empty()) target = research.incumbent->target;
            }
            if (geometry && (saved || leaf ||
                (algorithm != "block_advanced" && !candidate.decomposed())))
                throw std::invalid_argument("--geometry applies to a new block_advanced or algebraic plan");
            if (!leaf_plan.empty() && !leaf)
                throw std::invalid_argument("--leaf-plan requires an explicit algebraic benchmark");
            if (candidate.decomposed()) {
                if (!scratch_limit_given) settings.scratch_limit = 256 * 1024 * 1024;
                for (auto shape : shapes) {
                    const auto half = candidate.subproblem(shape);
                    if (leaf && leaf->shape != half)
                        throw std::invalid_argument("saved leaf shape must match the algebraic subproblem");
                }
            }
            if (!save_plan.empty() && (shapes.size() != 1 || (!searching && !candidate.decomposed())))
                throw std::invalid_argument("--save-plan requires one shape and tuning or an algebraic benchmark");
            const auto aliases = [](const fs::path& a, const fs::path& b) {
                if (a.empty() || b.empty()) return false;
                std::error_code ignored;
                return fs::weakly_canonical(a) == fs::weakly_canonical(b) || fs::equivalent(a, b, ignored);
            };
            if (aliases(save_plan, results) || aliases(settings.feedback, results) ||
                aliases(settings.feedback, save_plan) || aliases(save_plan, incumbent_plan) ||
                aliases(results, incumbent_plan) || aliases(settings.feedback, incumbent_plan) ||
                aliases(save_plan, recipe_file) || aliases(results, recipe_file) || aliases(settings.feedback, recipe_file))
                throw std::invalid_argument("research inputs and benchmark outputs must use distinct paths");
            if (!settings.repeats || !settings.max_candidates || !settings.budget_seconds)
                throw std::invalid_argument("repeat count, candidate count, and search budget must be positive");
        } else if (command != "probe" && command != "smoke" && command != "xmx-probe") {
            throw std::invalid_argument("unknown command " + std::string(command));
        }
        const auto device = select_device(device_id, uuid);
        if (command == "probe") { std::cout << device.json() << '\n'; return 0; }
        const Runtime runtime(device);
        if (target.empty()) {
            if (!device.ip_version) throw std::runtime_error("device does not report an IP version; specify --target");
            target = std::to_string(device.ip_version);
        }
        const Compiler compiler(ocloc, cache, target, device.identity());
        if (command == "smoke") {
            vector_add(runtime, compiler);
            return 0;
        }
        if (command == "xmx-probe") {
            xmx_probe(runtime, compiler);
            return 0;
        }
        if (saved && (saved->device_identity != device.identity() ||
                      saved->compiler_version != compiler.version() || saved->target != compiler.target()))
            throw std::runtime_error("saved plan requires the original device, driver, compiler and target");
        if (leaf && (leaf->device_identity != device.identity() ||
                     leaf->compiler_version != compiler.version() || leaf->target != compiler.target()))
            throw std::runtime_error("saved leaf requires the original device, driver, compiler and target");
        if (research.incumbent && (research.incumbent->device_identity != device.identity() ||
            research.incumbent->compiler_version != compiler.version() || research.incumbent->target != compiler.target()))
            throw std::runtime_error("incumbent plan requires the original device, driver, compiler and target");
        bool passed = true;
        for (auto shape : shapes) {
            Experiment experiment(runtime, compiler, settings, shape, results, searching);
            bool shape_passed;
            if (searching) {
                const auto path = save_plan.empty()
                    ? results.parent_path() / "plans" / (shape.text() + "-" + experiment.run_id() + ".plan")
                    : save_plan;
                const Optimizer optimizer(device, compiler, settings);
                const auto winner = optimizer.compile(experiment, path, research);
                shape_passed = winner.passed();
            } else {
                const auto trial = experiment.bench(candidate, saved ? std::string_view(saved->cache_key) : std::string_view{},
                                                    leaf ? std::string_view(leaf->cache_key) : std::string_view{});
                shape_passed = trial.passed();
                if (shape_passed && !save_plan.empty()) {
                    const SavedPlan record{shape, candidate, device.identity(), compiler.version(),
                                           compiler.target(), std::string(trial.build.key())};
                    record.save(save_plan);
                    std::cout << "saved " << save_plan.string() << '\n';
                }
            }
            passed = passed && shape_passed;
        }
        return passed ? 0 : 1;
    } catch (const Unavailable& error) {
        std::cerr << (skip ? "SKIP: " : "error: ") << error.what() << '\n';
        return skip ? 77 : 1;
    } catch (const Cancelled& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 130;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
