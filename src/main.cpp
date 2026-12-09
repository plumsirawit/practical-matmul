#include "gemm/optimizer.hpp"
#include "gemm/compiler.hpp"
#include "gemm/runtime.hpp"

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
    auto ha = runtime.allocate(bytes, true);
    auto hb = runtime.allocate(bytes, true);
    auto hc = runtime.allocate(bytes, true);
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
}

int main(int argc, char** argv) {
    using namespace gemm;
    bool skip = false;
    try {
        install_signal_handlers();
        const std::string_view command = argc > 1 ? argv[1] : "--help";
        Settings settings;
        uint32_t device_id = 0x64a0;
        std::string uuid, target, suite_name;
        std::string algorithm = "naive";
        fs::path ocloc = GEMM_OCLOC;
        fs::path cache = GEMM_CACHE_DIR;
        fs::path results = "results/experiments.jsonl";
        fs::path load_plan, save_plan;
        uint32_t tile = 16, unroll = 4;
        std::vector<Shape> shapes;
        bool help = command == "--help" || command == "help";
        for (int i = 2; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--help") { help = true; continue; }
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
            else if (option == "--save-plan") save_plan = value;
            else if (option == "--tile") tile = static_cast<uint32_t>(integer(value, 32));
            else if (option == "--unroll") unroll = static_cast<uint32_t>(integer(value, 4));
            else if (option == "--max-candidates") settings.max_candidates = integer(value, 1000);
            else if (option == "--budget-seconds") settings.budget_seconds = static_cast<unsigned>(integer(value, 86400));
            else if (option == "--scratch-limit-bytes") settings.scratch_limit = integer(value, SIZE_MAX);
            else if (option == "--seed") settings.seed = integer(value, UINT64_MAX);
            else if (option == "--repeats") settings.repeats = integer(value, 100000);
            else if (option == "--warmups") settings.warmups = integer(value, 100000);
            else if (option == "--gpu-limit-mib") settings.device_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else if (option == "--host-limit-mib") settings.host_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else throw std::invalid_argument("unknown option " + std::string(option));
        }
        if (help) {
            std::cout << "gemm probe|smoke|selftest|bench|tune\n"
                "Device: --device HEX_ID --uuid HEX_UUID --ocloc PATH --target OCLOC_IP --cache DIR\n"
                "Bench: (--shape N,M,P | --suite smoke|quick|research|opt-in) --algorithm naive|tiled|block_io|block_io_store|best\n"
                "       --tile 8|16|32 --unroll 1|4   or   bench --plan PATH\n"
                "Tune:  (--shape N,M,P | --suite NAME) --max-candidates N --budget-seconds N --save-plan PATH --explore-register-tiles\n"
                "       --seed UINT64 --warmups N --repeats N --results PATH --no-timestamps\n"
                "       --gpu-limit-mib N --host-limit-mib N --scratch-limit-bytes N\n";
            return 0;
        }
        if (command == "selftest") { selftest(); reference_selftest(); return 0; }
        const bool searching = command == "tune" || (command == "bench" && algorithm == "best");
        std::optional<SavedPlan> saved;
        Candidate candidate;
        if (command == "bench" || command == "tune") {
            if (!suite_name.empty() && !shapes.empty()) throw std::invalid_argument("choose --shape or --suite");
            if (!suite_name.empty()) shapes = suite(suite_name);
            if (!load_plan.empty()) {
                if (command != "bench" || searching || !shapes.empty())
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
                } else if (algorithm != "naive" && algorithm != "best")
                    throw std::invalid_argument("unknown algorithm " + algorithm);
            }
            if (shapes.empty()) throw std::invalid_argument("provide --shape or --suite");
            if (!save_plan.empty() && (!searching || shapes.size() != 1))
                throw std::invalid_argument("--save-plan requires one shape and tuning");
            if (!save_plan.empty() && fs::absolute(save_plan).lexically_normal() == fs::absolute(results).lexically_normal())
                throw std::invalid_argument("saved plan and experiment log must have different paths");
            if (!settings.repeats || !settings.max_candidates || !settings.budget_seconds)
                throw std::invalid_argument("repeat count, candidate count, and search budget must be positive");
        } else if (command != "probe" && command != "smoke") {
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
        if (saved && (saved->device_identity != device.identity() ||
                      saved->compiler_version != compiler.version() || saved->target != compiler.target()))
            throw std::runtime_error("saved plan requires the original device, driver, compiler and target");
        bool passed = true;
        for (auto shape : shapes) {
            Experiment experiment(runtime, compiler, settings, shape, results, searching);
            bool shape_passed;
            if (searching) {
                const auto path = save_plan.empty()
                    ? results.parent_path() / "plans" / (shape.text() + "-" + experiment.run_id() + ".plan")
                    : save_plan;
                const Optimizer optimizer(device, compiler, settings);
                const auto winner = optimizer.compile(experiment, path);
                shape_passed = winner.passed();
            } else {
                shape_passed = experiment.bench(candidate, saved ? std::string_view(saved->cache_key) : std::string_view{});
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
