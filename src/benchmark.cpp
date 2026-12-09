#include "gemm/benchmark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <sstream>
#include <sys/utsname.h>
#include <unistd.h>

namespace gemm {
namespace {
using json::number;
using json::object;
using json::quote;
using std::to_string;

std::string sysread(const fs::path& path) {
    std::ifstream in(path);
    std::string text;
    std::getline(in, text);
    return text;
}
std::string text_field(const fs::path& path) {
    const auto value = sysread(path);
    return value.empty() ? "null" : quote(value);
}

double percentile(const std::vector<double>& sorted, double p) {
    const double position = p * static_cast<double>(sorted.size() - 1);
    const auto index = static_cast<size_t>(position);
    return sorted[index] + (sorted[std::min(index + 1, sorted.size() - 1)] - sorted[index]) *
           (position - static_cast<double>(index));
}
size_t host_reservation(Shape shape, const Sizes& sizes, const Settings& settings, bool searching) {
    const auto staging = settings.shared_allocations ? 0 : sizes.device_bytes();
    const auto reference = add(multiply(sizes.case_bytes(), searching ? 2 : 1), multiply(shape.p, sizeof(int64_t)));
    return add(staging, reference);
}

Sizes checked_workspace(Shape shape, const Device& device, const Settings& settings, const Environment& env, bool searching) {
    const Sizes sizes(shape);
    const auto device_bytes = sizes.device_bytes();
    const auto host_bytes = host_reservation(shape, sizes, settings, searching);
    if (device_bytes > settings.device_limit || host_bytes > settings.host_limit)
        throw std::invalid_argument("shape " + shape.text() + " exceeds configured GPU or host memory budget");
    if (env.available_memory && add(device_bytes, host_bytes) > env.available_memory / 2)
        throw std::invalid_argument("shape exceeds half of current system MemAvailable");
    if (multiply(std::max({sizes.a, sizes.b, sizes.c}), sizeof(float)) > device.properties.maxMemAllocSize)
        throw std::invalid_argument("shape exceeds Level Zero single allocation limit");
    if (uint64_t{4} * shape.m > (uint64_t{1} << 24))
        throw std::invalid_argument("reduction too long for the exact FP32 test contract");
    return sizes;
}

std::string settings_json(const Settings& settings) {
    return object({{"seed", quote(to_string(settings.seed))}, {"warmups", to_string(settings.warmups)},
        {"repeats", to_string(settings.repeats)}, {"gpu_limit_bytes", to_string(settings.device_limit)},
        {"host_limit_bytes", to_string(settings.host_limit)}, {"scratch_limit_bytes", to_string(settings.scratch_limit)},
        {"max_candidates", to_string(settings.max_candidates)}, {"search_budget_seconds", to_string(settings.budget_seconds)},
        {"timestamps", json::boolean(settings.timestamps)},
        {"explore_register_tiles", json::boolean(settings.explore_register_tiles)},
        {"explore_advanced_tiles", json::boolean(settings.explore_advanced_tiles)},
        {"stress_zeros", json::boolean(settings.diagnostic && *settings.diagnostic >= Pattern::structural_zeros &&
                                      *settings.diagnostic <= Pattern::structural_zeros_22)},
        {"stress_pattern", settings.diagnostic ? quote(name(*settings.diagnostic)) : "null"}});
}

void check_deadline(Deadline deadline) {
    check_cancelled();
    if (Clock::now() >= deadline) throw BudgetExpired();
}

size_t warmup_count(const Settings& settings, Measurement mode) {
    if (mode == Measurement::preliminary || mode == Measurement::interleaved_screen)
        return std::min<size_t>(settings.warmups, 2);
    return settings.warmups;
}
size_t sample_count(const Settings& settings, Measurement mode) {
    if (mode == Measurement::preliminary) return std::min<size_t>(settings.repeats, 5);
    if (mode == Measurement::interleaved_screen) return std::min<size_t>(settings.repeats, 12);
    return settings.repeats;
}
void shuffle(std::span<Trial*> trials, Random& random) {
    for (size_t n = trials.size(); n > 1; --n)
        std::swap(trials[n - 1], trials[random.next() % n]);
}
}

std::string distribution(std::span<const double> samples) {
    if (samples.empty()) return "null";
    std::vector<double> sorted(samples.begin(), samples.end());
    std::ranges::sort(sorted);
    return object({{"samples_ns", json::samples(samples)}, {"min_ns", number(sorted.front())},
        {"p10_ns", number(percentile(sorted, 0.1))}, {"median_ns", number(percentile(sorted, 0.5))},
        {"p90_ns", number(percentile(sorted, 0.9))}});
}

double median(std::span<const double> samples) {
    if (samples.empty()) return INFINITY;
    std::vector<double> sorted(samples.begin(), samples.end());
    std::ranges::sort(sorted);
    return percentile(sorted, 0.5);
}

Environment environment(uint32_t device_id) {
    utsname system{};
    uname(&system);
    std::vector<std::string> power, thermal, gpu;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator("/sys/class/power_supply", error))
        power.push_back(object({{"supply", quote(entry.path().filename().string())},
            {"type", text_field(entry.path() / "type")}, {"online", text_field(entry.path() / "online")},
            {"status", text_field(entry.path() / "status")}}));
    for (const auto& entry : fs::directory_iterator("/sys/class/thermal", error)) {
        if (!entry.path().filename().string().starts_with("thermal_zone")) continue;
        thermal.push_back(object({{"type", text_field(entry.path() / "type")},
            {"temperature_millicelsius", text_field(entry.path() / "temp")}}));
    }
    for (const auto& entry : fs::directory_iterator("/sys/class/drm", error)) {
        if (!entry.path().filename().string().starts_with("renderD")) continue;
        const auto device_path = entry.path() / "device";
        if (sysread(device_path / "vendor") != "0x8086" || sysread(device_path / "device") != "0x" + hex(device_id))
            continue;
        const auto freq = device_path / "tile0/gt0/freq0";
        gpu.push_back(object({{"render_node", quote(entry.path().filename().string())},
            {"pci_revision", text_field(device_path / "revision")}, {"profile", text_field(freq / "power_profile")},
            {"actual_mhz", text_field(freq / "act_freq")}, {"requested_mhz", text_field(freq / "cur_freq")},
            {"min_mhz", text_field(freq / "min_freq")}, {"max_mhz", text_field(freq / "max_freq")},
            {"throttle_reasons", text_field(freq / "throttle/reasons")}}));
    }
    std::ifstream mem("/proc/meminfo");
    size_t available = 0;
    for (std::string line; std::getline(mem, line);) {
        if (!line.starts_with("MemAvailable:")) continue;
        std::istringstream values(line.substr(13));
        size_t kib = 0;
        if (values >> kib) available = multiply(kib, 1024);
        break;
    }
    return {object({{"kernel", quote(system.release)}, {"architecture", quote(system.machine)},
        {"loadavg", text_field("/proc/loadavg")}, {"platform_profile", text_field("/sys/firmware/acpi/platform_profile")},
        {"power", json::array(power)}, {"thermal_zones", json::array(thermal)}, {"gpu_sysfs", json::array(gpu)},
        {"mem_available_bytes", available ? to_string(available) : "null"}}), available};
}

Experiment::Experiment(const Runtime& runtime, const Compiler& compiler, const Settings& settings,
                       Shape shape_, const fs::path& results, bool searching)
    : shape(shape_), runtime_(runtime), compiler_(compiler), settings_(settings), sizes_(shape),
      environment_(environment(runtime.device().properties.deviceId)),
      workspace_(runtime, checked_workspace(shape, runtime.device(), settings, environment_, searching), settings.shared_allocations),
      run_id_(utc_now() + "-" + to_string(getpid()) + "-" + hex(Clock::now().time_since_epoch().count())),
      device_json_(runtime.device().json()), settings_json_(settings_json(settings)) {
    scratch_limit_ = std::min({settings_.scratch_limit, settings_.device_limit - sizes_.device_bytes(),
                              static_cast<size_t>(runtime_.device().properties.maxMemAllocSize)});
    if (environment_.available_memory) {
        const auto reserved = add(sizes_.device_bytes(), host_reservation(shape, sizes_, settings_, searching));
        scratch_limit_ = std::min(scratch_limit_, environment_.available_memory / 2 - reserved);
    }
    const auto open_log = [](std::ofstream& output, const fs::path& path) {
        if (path.empty()) return;
        if (path.has_parent_path()) fs::create_directories(path.parent_path());
        output.open(path, std::ios::app);
        if (!output) throw std::runtime_error("cannot append to " + path.string());
    };
    open_log(log_, results);
    open_log(feedback_, settings_.feedback);
}

void Experiment::build(Trial& trial, Deadline deadline) const {
    try {
        trial.plan = std::make_unique<ExecutionPlan>(runtime_, workspace_, compiler_, shape, trial.candidate, deadline, trial.build, scratch_limit_);
    } catch (const Cancelled& error) {
        trial.failure = error.what();
        throw;
    } catch (const ZeError& error) {
        trial.failure = error.what();
        if (error.fatal()) throw;
    } catch (const std::bad_alloc&) {
        trial.failure = "host memory allocation failed";
        throw;
    } catch (const std::exception& error) {
        trial.failure = error.what();
    }
}

void Experiment::validate(Trial& trial, const TestCase& test, Stage dataset) const {
    if (!trial.passed()) return;
    workspace_.stage(test.a, test.b);
    workspace_.upload(true);
    const double ns = trial.plan->resident();
    workspace_.download();
    auto result = verify(test, workspace_.output());
    trial.cases.push_back({test.seed, test.pattern, dataset, result, ns});
    if (!result.passed)
        trial.failure = "incorrect " + std::string(name(test.pattern)) + " output at flat index " + to_string(result.first_failure);
}

void Experiment::validate_final(std::span<Trial*> trials) const {
    const auto seed = settings_.validation_seed.value_or(settings_.seed);
    for (size_t i = 0; i < validation_patterns.size(); ++i) {
        if (std::ranges::none_of(trials, [](auto trial) { return trial->passed(); })) break;
        const auto test = reference(shape, validation_patterns[i], case_seed(seed, Stage::validation, i));
        for (auto trial : trials) validate(*trial, test);
    }
    if (settings_.diagnostic && std::ranges::any_of(trials, [](auto trial) { return trial->passed(); })) {
        const auto test = reference(shape, *settings_.diagnostic,
                                    case_seed(seed, Stage::validation, validation_patterns.size()));
        for (auto trial : trials) validate(*trial, test);
    }
}

void Trial::clear_measurements() {
    cases.clear();
    resident.clear();
    screen_control.clear();
    end_to_end.clear();
    profile_host.clear();
    profile_global.clear();
    profile_context.clear();
    plan_span.clear();
    plan_transforms.clear();
    plan_products.clear();
    plan_recombine.clear();
    profile_issue.clear();
}

void Experiment::prepare_comparison(std::span<Trial*> trials, const TestCase& test) const {
    if (std::ranges::none_of(trials, [](auto trial) { return trial->passed(); })) return;
    workspace_.stage(test.a, test.b);
    workspace_.upload();
}

void Experiment::final_benchmark(std::span<Trial*> trials) const {
    validate_final(trials);
    if (std::ranges::none_of(trials, [](auto trial) { return trial->passed(); })) return;
    const auto seed = settings_.validation_seed.value_or(settings_.seed);
    const auto performance = reference(shape, Pattern::dense, case_seed(seed, Stage::performance, 0));
    for (auto trial : trials) validate(*trial, performance, Stage::performance);
    measure(trials, Measurement::final);
}

void Experiment::screen(Trial& trial, Trial* control, Deadline deadline) const {
    std::array pair{&trial, control};
    if (!control) {
        measure(std::span(pair).first(1), Measurement::preliminary, deadline);
        return;
    }
    auto saved = std::move(control->resident);
    control->resident.clear();
    try {
        measure(pair, Measurement::preliminary, deadline);
    } catch (...) {
        trial.screen_control = std::exchange(control->resident, std::move(saved));
        throw;
    }
    trial.screen_control = std::exchange(control->resident, std::move(saved));
}

void Experiment::measure(std::span<Trial*> trials, Measurement mode, Deadline deadline) const {
    std::vector<Trial*> order;
    for (auto trial : trials)
        if (trial->passed()) order.push_back(trial);
    if (order.empty()) return;
    Random random(case_seed(settings_.seed, Stage::ordering, static_cast<size_t>(mode)));
    const auto warmups = warmup_count(settings_, mode);
    const auto repeats = sample_count(settings_, mode);
    for (size_t i = 0; i < warmups; ++i) {
        shuffle(order, random);
        for (auto trial : order) {
            check_deadline(deadline);
            trial->plan->resident();
        }
    }
    for (size_t i = 0; i < repeats; ++i) {
        shuffle(order, random);
        for (auto trial : order) {
            check_deadline(deadline);
            trial->resident.push_back(trial->plan->resident());
        }
    }
    if (mode != Measurement::final) return;

    if (!workspace_.shared()) {
        for (size_t i = 0; i < warmups; ++i) {
            shuffle(order, random);
            for (auto trial : order) trial->plan->end_to_end();
        }
        for (size_t i = 0; i < repeats; ++i) {
            shuffle(order, random);
            for (auto trial : order) trial->end_to_end.push_back(trial->plan->end_to_end());
        }
    }
    if (!settings_.timestamps) return;
    for (auto trial : order) {
        const auto& device = runtime_.device();
        const auto bits = trial->candidate.decomposed() ? device.properties.timestampValidBits :
                                                             device.properties.kernelTimestampValidBits;
        if (!device.timer_hz || !bits) {
            trial->profile_issue = "device reports no timestamp capability for the plan";
            continue;
        }
        try {
            if (trial->candidate.decomposed()) {
                for (const auto& sample : trial->plan->profile_plan(repeats)) {
                    trial->profile_host.push_back(sample.host_ns);
                    trial->plan_span.push_back(sample.span_ns);
                    trial->plan_transforms.push_back(sample.transform_ns);
                    trial->plan_products.push_back(sample.products_ns);
                    trial->plan_recombine.push_back(sample.recombine_ns);
                    if (sample.span_ns <= 0 || sample.span_ns > sample.host_ns ||
                        std::abs(sample.span_ns - sample.transform_ns - sample.products_ns - sample.recombine_ns) > 1.0)
                        trial->profile_issue = "device timeline failed the profiling sanity bounds";
                }
                continue;
            }
            for (const auto sample : trial->plan->profile(repeats)) {
                trial->profile_host.push_back(sample.host_ns);
                trial->profile_global.push_back(sample.global_ns);
                trial->profile_context.push_back(sample.context_ns);
                if (!(sample.global_ns > 0 && sample.context_ns > 0 &&
                      sample.global_ns <= sample.host_ns && sample.context_ns <= sample.host_ns))
                    trial->profile_issue = "profile sample outside host-duration sanity bounds";
            }
        } catch (const ZeError& error) {
            if (error.fatal()) throw;
            trial->profile_issue = error.what();
        }
    }
}

std::string CaseResult::json() const {
    return object({{"seed", quote(to_string(seed))}, {"pattern", quote(name(pattern))},
        {"dataset", quote(dataset == Stage::tuning ? "tuning" : dataset == Stage::performance ? "performance" : "held_out")},
        {"passed", json::boolean(correctness.passed)}, {"failure_count", to_string(correctness.failures)}, {"nonfinite_count", to_string(correctness.nonfinite)},
        {"first_failure", correctness.passed ? "null" : to_string(correctness.first_failure)},
        {"max_absolute", number(correctness.max_absolute)}, {"max_scaled", number(correctness.max_scaled)},
        {"resident_ns", number(resident_ns)}});
}

void Experiment::log(const Trial& trial, std::string_view stage, double search_ns, std::string selection) const {
    const auto& build = trial.build;
    std::vector<std::string> cases;
    for (const auto& result : trial.cases) cases.push_back(result.json());
    const double ns = median(trial.resident);
    const bool tuning = stage.starts_with("tuning_");
    auto mode = Measurement::final;
    if (stage == "tuning_preliminary") mode = Measurement::preliminary;
    if (stage == "tuning_interleaved") mode = Measurement::interleaved_screen;
    const auto row = object({{"schema_version", "1"}, {"contract_version", quote("fp32-v1")},
        {"run_id", quote(run_id_)}, {"timestamp_utc", quote(utc_now())}, {"git_revision", quote(GEMM_REVISION)},
        {"source_tree_at_configure", quote(GEMM_TREE)}, {"source_sha256_at_configure", quote(GEMM_SOURCE_SHA)},
        {"build_type", quote(GEMM_BUILD_TYPE)}, {"cxx_version", quote(__VERSION__)},
        {"shape_nmp", shape.json()}, {"dtype", quote("fp32")}, {"layout", quote("contiguous_row_major_ab")},
        {"device", device_json_}, {"environment", environment_.json}, {"settings", settings_json_},
        {"candidate", trial.candidate.json()}, {"stage", quote(stage)}, {"selection", selection},
        {"proposal", trial.proposal}, {"passed", json::boolean(trial.passed())},
        {"validation_seed", !tuning && settings_.validation_seed ? quote(to_string(*settings_.validation_seed)) : "null"},
        {"verification", json::array(cases)}, {"failure", trial.failure.empty() ? "null" : quote(trial.failure)},
        {"memory_mode", quote(workspace_.shared() ? "shared_allocations" : "device_buffers_pinned_host_copies")},
        {"peak_requested_level_zero_bytes", to_string(add(multiply(workspace_.shared() ? 1 : 2, sizes_.device_bytes()), build.scratch_bytes))},
        {"device_buffer_bytes", to_string(workspace_.shared() ? 0 : sizes_.device_bytes())},
        {"shared_buffer_bytes", to_string(workspace_.shared() ? sizes_.device_bytes() : 0)},
        {"host_staging_bytes", to_string(workspace_.shared() ? 0 : sizes_.device_bytes())},
        {"global_scratch_bytes", to_string(build.scratch_bytes)}, {"dispatch_count", to_string(build.dispatch_count)},
        {"barrier_count", to_string(build.barrier_count)},
        {"requested_slm_bytes_per_group", to_string(trial.candidate.slm())},
        {"compiled_slm_bytes", to_string(build.local_bytes)}, {"compiled_private_bytes", to_string(build.private_bytes)},
        {"compiled_spill_bytes", to_string(build.spill_bytes)}, {"compiled_max_group_size", to_string(build.kernel_group_limit)}, {"compiler", quote(compiler_.version())},
        {"toolchain_files", compiler_.toolchain()}, {"module_format", quote("native-zebin")}, {"cache_key", quote(build.key())},
        {"leaf_cache_key", trial.candidate.decomposed() ? quote(build.leaf_key()) : "null"},
        {"product_cache_key", trial.candidate.decomposed() ? quote(build.build.key) : "null"},
        {"transform_cache_key", build.transforms.key.empty() ? "null" : quote(build.transforms.key)},
        {"compiler_flags", quote(build.build.flags)}, {"cache_hit", json::boolean(build.cache_hit())},
        {"compiler_log", quote(build.build.compiler_log)}, {"module_log", quote(build.module_log)},
        {"transform_compiler_flags", quote(build.transforms.flags)},
        {"transform_compiler_log", quote(build.transforms.compiler_log)}, {"transform_module_log", quote(build.transforms_module_log)},
        {"offline_compile_ns", number(build.offline_ns())},
        {"module_create_ns", number(build.module_ns + build.transforms_module_ns)},
        {"plan_setup_ns", number(build.setup_ns)}, {"search_ns", number(search_ns)},
        {"measurement_warmups", to_string(warmup_count(settings_, mode))},
        {"measurement_repeats_requested", to_string(sample_count(settings_, mode))},
        {"resident_boundary", quote("closed_list_submit_and_synchronize")},
        {"end_to_end_boundary", workspace_.shared() ? "null" :
            quote("staged_upload_then_plan_then_download_three_synchronized_submissions")},
        {"resident", distribution(trial.resident)}, {"end_to_end", distribution(trial.end_to_end)},
        {"screen_control_resident", stage == "tuning_preliminary" ? distribution(trial.screen_control) : "null"},
        {"profiled_host", distribution(trial.profile_host)}, {"kernel_global", distribution(trial.profile_global)},
        {"kernel_context", distribution(trial.profile_context)}, {"profile_issue", quote(trial.profile_issue)},
        {"device_plan_timeline", trial.plan_span.empty() ? "null" : object({
            {"span", distribution(trial.plan_span)}, {"transforms", distribution(trial.plan_transforms)},
            {"products", distribution(trial.plan_products)}, {"recombine", distribution(trial.plan_recombine)}})},
        {"effective_gflops", std::isfinite(ns) ? number(2.0 * shape.n * shape.m * shape.p / ns) : "null"}});
    if (log_.is_open()) {
        log_ << row << std::endl;
        if (!log_) throw std::runtime_error("failed to append experiment record");
    }
    if (tuning && feedback_.is_open()) {
        feedback_ << row << std::endl;
        if (!feedback_) throw std::runtime_error("failed to append tuning feedback");
    }
    std::cout << stage << " " << shape.text() << " " << trial.candidate.algorithm()
              << " " << trial.candidate.group_x << "x" << trial.candidate.group_y;
    if (trial.candidate.tile) std::cout << " unroll=" << trial.candidate.unroll;
    if (trial.candidate.registers != RegisterKernel::none)
        std::cout << " k=" << trial.candidate.tile << " per-item=" << trial.candidate.rows_per_item
                  << 'x' << trial.candidate.cols_per_item;
    if (trial.candidate.registers == RegisterKernel::block_advanced)
        std::cout << ' ' << name(trial.candidate.schedule) << " grf=" << trial.candidate.grf;
    if (trial.passed() && std::isfinite(ns)) std::cout << " median=" << ns / 1000 << " us";
    if (!trial.passed()) std::cout << " failed: " << trial.failure;
    std::cout << '\n';
}

Trial Experiment::bench(Candidate candidate, std::string_view required_cache_key, std::string_view required_leaf_key) {
    Trial trial(candidate);
    std::array trials{&trial};
    try {
        build(trial);
        if (trial.passed() && !required_cache_key.empty() && trial.build.key() != required_cache_key)
            throw std::runtime_error("saved plan cache key differs; source, compiler, flags, or device changed");
        if (trial.passed() && !required_leaf_key.empty() && trial.build.leaf_key() != required_leaf_key)
            throw std::runtime_error("saved Strassen leaf cache key differs from the compiled leaf");
        final_benchmark(trials);
    } catch (const std::exception& error) {
        trial.failure = error.what();
        log(trial, "validation");
        throw;
    }
    log(trial, "validation");
    return trial;
}

std::vector<Shape> suite(std::string_view wanted) {
    std::ifstream in(fs::path(GEMM_SOURCE_DIR) / "benchmarks/shapes.csv");
    std::vector<Shape> shapes;
    std::string line;
    if (!std::getline(in, line) || line != "suite,n,m,p") throw std::runtime_error("invalid workload suite CSV");
    while (std::getline(in, line)) {
        const auto comma = line.find(',');
        if (std::string_view(line).substr(0, comma) == wanted) shapes.push_back(Shape::parse(line.substr(comma + 1)));
    }
    if (shapes.empty()) throw std::invalid_argument("unknown suite: " + std::string(wanted));
    return shapes;
}

void reference_selftest() {
    const auto seed = case_seed(0, Stage::tuning, 0);
    if (seed != 0xe220a8397b1dcdafULL || seed == case_seed(0, Stage::validation, 0))
        throw std::runtime_error("seed test failed");
    const auto test = reference({3, 5, 7}, Pattern::exact, seed);
    std::vector<float> output(test.expected.begin(), test.expected.end());
    if (!verify(test, output).passed) throw std::runtime_error("exact verifier rejected reference");
    output.back() = NAN;
    if (verify(test, output).passed) throw std::runtime_error("exact verifier accepted poison");
    const auto identity = reference({3, 5, 7}, Pattern::identity, seed);
    output.assign(identity.b.begin(), identity.b.begin() + 21);
    if (!verify(identity, output).passed) throw std::runtime_error("rectangular identity reference test failed");
    output[0] += 0.01f;
    if (verify(identity, output).passed) throw std::runtime_error("FP32 verifier accepted a large error");
    if (median(std::array{5.0, 1.0, 3.0, 2.0}) != 2.5) throw std::runtime_error("median test failed");
}
}
