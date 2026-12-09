#include "gemm/optimizer.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#ifdef GEMM_HAS_ONEMKL
#include <oneapi/mkl/blas.hpp>
#include <mkl_service.h>
#endif
#ifdef GEMM_HAS_ONEDNN
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unistd.h>

namespace {
using namespace gemm;
using json::number;
using json::object;
using json::quote;
using std::to_string;

struct BackendUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

struct Request {
    Shape shape;
    std::optional<SavedPlan> plan;
    std::vector<SavedPlan> references;
};

enum class DnnlMath { strict, tf32, any };

struct Options {
    std::vector<Request> shapes;
    std::vector<SavedPlan> reference_plans;
    fs::path results = "results/external-baselines.jsonl";
    size_t warmups = 5, repeats = 30;
    size_t device_limit = 512 * 1024 * 1024, host_limit = 512 * 1024 * 1024;
    uint64_t seed = 20261209;
    size_t round = 0;
    uint32_t device_id = 0x64a0;
    std::string uuid;
    Pattern performance_pattern = Pattern::dense;
    SubmissionMode raw_submission = SubmissionMode::queued;
    DnnlMath dnnl_math = DnnlMath::strict;
    bool skip = false, require_all = false, compare_shared = false, no_naive = false, fused_raw_transfers = false;
};

[[maybe_unused]] std::optional<sycl::device> find_sycl_device(const Device& raw) {
    std::optional<sycl::device> match;
    for (const auto& candidate : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (candidate.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        const auto handle = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(candidate);
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        check(zeDeviceGetProperties(handle, &props), "zeDeviceGetProperties(SYCL native device)");
        if (props.type != ZE_DEVICE_TYPE_GPU || props.vendorId != raw.properties.vendorId ||
            props.deviceId != raw.properties.deviceId ||
            !std::ranges::equal(props.uuid.id, raw.properties.uuid.id)) continue;
        if (match) throw std::runtime_error("multiple SYCL Level Zero devices match the selected GPU UUID");
        match = candidate;
    }
    return match;
}

class Usm {
public:
    Usm(const sycl::queue& queue, size_t bytes, bool host = false)
        : queue_(queue), data_(bytes ? (host ? sycl::aligned_alloc_host(64, bytes, queue)
                                            : sycl::aligned_alloc_device(64, bytes, queue)) : nullptr) {
        if (bytes && !data_) throw std::bad_alloc();
    }
    ~Usm() {
        if (!data_) return;
        try { sycl::free(data_, queue_); }
        catch (const std::exception& error) { std::cerr << "sycl::free: " << error.what() << '\n'; }
    }
    Usm(const Usm&) = delete;
    Usm& operator=(const Usm&) = delete;
    float* data() const { return static_cast<float*>(data_); }
private:
    const sycl::queue& queue_;
    void* data_;
};

class SyclWorkspace {
public:
    SyclWorkspace(sycl::queue queue, const Sizes& sizes)
        : queue_(std::move(queue)), size_(sizes), a_(queue_, bytes(size_.a)), b_(queue_, bytes(size_.b)),
          c_(queue_, bytes(size_.c)), ha_(queue_, bytes(size_.a), true), hb_(queue_, bytes(size_.b), true),
          hc_(queue_, bytes(size_.c), true) {}
    ~SyclWorkspace() {
        try { queue_.wait_and_throw(); }
        catch (const std::exception& error) { std::cerr << "SYCL cleanup: " << error.what() << '\n'; }
    }
    void stage(std::span<const float> a, std::span<const float> b) const {
        if (a.size() != size_.a || b.size() != size_.b) throw std::logic_error("wrong comparison input size");
        std::memcpy(ha_.data(), a.data(), a.size_bytes());
        std::memcpy(hb_.data(), b.data(), b.size_bytes());
    }
    void upload(bool poison = false) {
        queue_.memcpy(a(), ha_.data(), bytes(size_.a));
        queue_.memcpy(b(), hb_.data(), bytes(size_.b));
        if (poison) {
            std::fill_n(hc_.data(), size_.c, std::numeric_limits<float>::quiet_NaN());
            queue_.memcpy(c(), hc_.data(), bytes(size_.c));
        }
        queue_.wait_and_throw();
    }
    void download() {
        queue_.memcpy(hc_.data(), c(), bytes(size_.c));
        queue_.wait_and_throw();
    }
    std::span<const float> output() const { return {hc_.data(), size_.c}; }
    sycl::queue& queue() { return queue_; }
    float* a() const { return a_.data(); }
    float* b() const { return b_.data(); }
    float* c() const { return c_.data(); }
private:
    static size_t bytes(size_t count) { return multiply(count, sizeof(float)); }
    sycl::queue queue_;
    Sizes size_;
    Usm a_, b_, c_, ha_, hb_, hc_;
};

#ifdef GEMM_HAS_ONEMKL
void mkl_execute(SyclWorkspace& buffers, Shape s) {
    using oneapi::mkl::transpose;
    using oneapi::mkl::blas::compute_mode;
    auto& queue = buffers.queue();
    try {
        oneapi::mkl::blas::row_major::gemm(queue, transpose::nontrans, transpose::nontrans,
            s.n, s.p, s.m, 1.0f, buffers.a(), s.m, buffers.b(), s.p, 0.0f, buffers.c(), s.p,
            compute_mode::standard);
    } catch (const oneapi::mkl::unsupported_device& error) {
        throw BackendUnavailable(error.what());
    } catch (const oneapi::mkl::unimplemented& error) {
        throw BackendUnavailable(error.what());
    }
    queue.wait_and_throw();
}
#endif

#ifdef GEMM_HAS_ONEDNN
class DnnlMatmul {
public:
    DnnlMatmul(SyclWorkspace& buffers, Shape shape, size_t scratch_limit, DnnlMath math)
        : engine_(dnnl::sycl_interop::make_engine(buffers.queue().get_device(), buffers.queue().get_context())),
          stream_(dnnl::sycl_interop::make_stream(engine_, buffers.queue())),
          descriptor_(make_descriptor(engine_, shape, math)),
          scratch_(buffers.queue(), checked_scratch(descriptor_.scratchpad_desc().get_size(), scratch_limit)),
          matmul_(descriptor_) {
        if (engine_.get_kind() != dnnl::engine::kind::gpu)
            throw std::runtime_error("oneDNN engine did not select a GPU");
        using dnnl::sycl_interop::make_memory;
        using dnnl::sycl_interop::memory_kind;
        arguments_.emplace(DNNL_ARG_SRC, make_memory(descriptor_.src_desc(), engine_, memory_kind::usm, buffers.a()));
        arguments_.emplace(DNNL_ARG_WEIGHTS, make_memory(descriptor_.weights_desc(), engine_, memory_kind::usm, buffers.b()));
        arguments_.emplace(DNNL_ARG_DST, make_memory(descriptor_.dst_desc(), engine_, memory_kind::usm, buffers.c()));
        if (scratch_.data())
            arguments_.emplace(DNNL_ARG_SCRATCHPAD,
                make_memory(descriptor_.scratchpad_desc(), engine_, memory_kind::usm, scratch_.data()));
    }
    void execute() {
        try {
            matmul_.execute(stream_, arguments_);
            stream_.wait();
        } catch (const dnnl::error& error) {
            if (error.status != dnnl_unimplemented) throw;
            throw BackendUnavailable(error.what());
        }
    }
    std::string implementation() const { return descriptor_.impl_info_str(); }
    size_t scratch_bytes() const { return descriptor_.scratchpad_desc().get_size(); }
private:
    static size_t checked_scratch(size_t bytes, size_t limit) {
        if (bytes > limit) throw std::runtime_error("oneDNN scratchpad exceeds comparison memory budget");
        return bytes;
    }
    static dnnl::matmul::primitive_desc make_descriptor(const dnnl::engine& engine, Shape s, DnnlMath math) {
        using memory = dnnl::memory;
        auto row_major = [](uint32_t rows, uint32_t columns) {
            return memory::desc({rows, columns}, memory::data_type::f32, memory::format_tag::ab);
        };
        dnnl::primitive_attr attributes;
        attributes.set_fpmath_mode(math == DnnlMath::tf32 ? dnnl::fpmath_mode::tf32 :
                                   math == DnnlMath::any ? dnnl::fpmath_mode::any : dnnl::fpmath_mode::strict);
        attributes.set_accumulation_mode(dnnl::accumulation_mode::strict);
        attributes.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        return {engine, row_major(s.n, s.m), row_major(s.m, s.p), row_major(s.n, s.p), attributes};
    }
    dnnl::engine engine_;
    dnnl::stream stream_;
    dnnl::matmul::primitive_desc descriptor_;
    Usm scratch_;
    dnnl::matmul matmul_;
    std::unordered_map<int, dnnl::memory> arguments_;
};
#endif

struct Method {
    explicit Method(std::string_view name_) : name(name_) {}
    std::string name, issue;
    std::string metadata = "null";
    double setup_ns{};
    bool explicit_copies = true;
    std::function<void(const TestCase&, bool)> prepare;
    std::function<double(bool)> sample;
    std::function<std::span<const float>()> output;
    std::function<Verification(const TestCase&)> verify_fused;
    std::vector<CaseResult> verification;
    std::vector<double> resident, end_to_end;

    bool available() const { return static_cast<bool>(sample); }
    bool passed() const { return available() && issue.empty(); }
};

template<class Buffers, class Execute>
void attach(Method& method, Buffers& buffers, Execute execute) {
    method.prepare = [&buffers](const TestCase& test, bool poison) {
        buffers.stage(test.a, test.b);
        buffers.upload(poison);
    };
    method.sample = [&buffers, execute](bool transfers) {
        check_cancelled();
        const auto start = Clock::now();
        if (transfers) buffers.upload();
        execute();
        if (transfers) buffers.download();
        return elapsed_ns(start);
    };
    method.output = [&buffers] {
        buffers.download();
        return buffers.output();
    };
}

void attach_raw(Method& method, Workspace& buffers, ExecutionPlan& plan, bool fused) {
    attach(method, buffers, [&plan] { plan.execute(); });
    if (!fused) return;
    const auto start = Clock::now();
    plan.prepare_fused_transfers();
    method.setup_ns += elapsed_ns(start);
    method.sample = [&plan](bool transfers) { return transfers ? plan.fused_end_to_end() : plan.resident(); };
    method.verify_fused = [&buffers, &plan](const TestCase& test) {
        buffers.invalidate_staged_inputs();
        buffers.stage(test.a, test.b);
        buffers.poison_output();
        plan.fused_end_to_end();
        return verify(test, buffers.output());
    };
}

void validate(std::span<Method> methods, const TestCase& test, Stage stage) {
    for (auto& method : methods) {
        if (!method.passed()) continue;
        method.prepare(test, true);
        try {
            const auto ns = method.sample(false);
            auto verification = verify(test, method.output());
            if (verification.passed && method.verify_fused) {
                const auto fused = method.verify_fused(test);
                if (!fused.passed) verification = fused;
            }
            method.verification.push_back({test.seed, test.pattern, stage, verification, ns});
            if (!verification.passed)
                method.issue = "incorrect output at flat index " + to_string(verification.first_failure);
        } catch (const BackendUnavailable& error) {
            method.issue = error.what();
            method.sample = {};
        }
    }
}

void measure(std::span<Method> methods, const Options& settings) {
    std::vector<Method*> order;
    for (auto& method : methods)
        if (method.passed()) order.push_back(&method);
    Random random(case_seed(settings.seed, Stage::ordering, 100 + settings.round));
    for (const bool transfers : {false, true}) {
        for (size_t i = 0; i < settings.warmups + settings.repeats; ++i) {
            for (size_t k = order.size(); k > 1; --k) std::swap(order[k - 1], order[random.next() % k]);
            for (auto* method : order) {
                if (transfers && !method->explicit_copies) continue;
                const auto ns = method->sample(transfers);
                if (i >= settings.warmups)
                    (transfers ? method->end_to_end : method->resident).push_back(ns);
            }
        }
    }
}

std::string raw_metadata(const Candidate& candidate, const BuildMetrics& metrics, bool selected) {
    const auto arithmetic = candidate.kind == PlanKind::xmx_bf16x6 ? "bf16_components_fp32_accumulation" :
                            candidate.guarded_xmx() ? "fp16_components_fp32_accumulation_with_fp32_fallback" :
                            candidate.xmx_gemm() ? "fp16_components_fp32_accumulation" : "fp32";
    return object({{"candidate", candidate.json()}, {"selected_plan", json::boolean(selected)},
        {"arithmetic", quote(arithmetic)},
        {"native_cache_key", quote(metrics.key())}, {"native_flags", quote(metrics.build.flags)},
        {"native_cache_hit", json::boolean(metrics.cache_hit())},
        {"leaf_cache_key", candidate.decomposed() ? quote(metrics.leaf_key()) : "null"},
        {"product_cache_key", candidate.decomposed() ? quote(metrics.build.key) : "null"},
        {"transform_cache_key", metrics.transforms.key.empty() ? "null" : quote(metrics.transforms.key)},
        {"offline_compile_ns", number(metrics.offline_ns())},
        {"module_create_ns", number(metrics.module_ns + metrics.transforms_module_ns)},
        {"dispatch_count", to_string(metrics.dispatch_count)}, {"barrier_count", to_string(metrics.barrier_count)},
        {"scratch_bytes", to_string(metrics.scratch_bytes)}});
}

void report(std::ostream& output, const Device& device, const Environment& env, const Options& settings,
            std::string_view run_id, Shape shape, std::span<const Method> methods, bool has_plan) {
    const auto goal = std::ranges::find_if(methods, [](const auto& method) { return method.name == "level-zero-selected"; });
    const auto& selected = goal == methods.end() ? methods.front() : *goal;
    const auto naive_ns = settings.no_naive ? 0.0 : median(methods.front().resident);
    const auto selected_ns = median(selected.resident);
    for (const auto& method : methods) {
        std::vector<std::string> cases;
        for (const auto& entry : method.verification) cases.push_back(entry.json());
        const auto ns = median(method.resident);
        const auto status = !method.available() ? "unavailable" : method.passed() ? "pass" : "fail";
        output << object({{"schema_version", "1"}, {"contract_version", quote("fp32-v1")},
            {"experiment", quote("external-gpu-baselines")}, {"run_id", quote(run_id)}, {"round", to_string(settings.round)},
            {"timestamp_utc", quote(utc_now())}, {"git_revision", quote(GEMM_REVISION)},
            {"source_sha256_at_configure", quote(GEMM_SOURCE_SHA)}, {"source_tree_at_configure", quote(GEMM_TREE)},
            {"cxx_version", quote(__VERSION__)}, {"build_type", quote(GEMM_BUILD_TYPE)},
            {"shape_nmp", shape.json()}, {"dtype", quote("fp32")}, {"layout", quote("contiguous_row_major_ab")},
            {"operation", quote("alpha=1,beta=0,nontrans,nontrans")}, {"method", quote(method.name)},
            {"status", quote(status)}, {"issue", method.issue.empty() ? "null" : quote(method.issue)},
            {"device", device.json()}, {"environment", env.json}, {"backend", method.metadata},
            {"seed", quote(to_string(settings.seed))}, {"warmups", to_string(settings.warmups)},
            {"performance_pattern", quote(name(settings.performance_pattern))},
            {"naive_included", json::boolean(!settings.no_naive)},
            {"repeats", to_string(settings.repeats)}, {"verification", json::array(cases)}, {"setup_ns", number(method.setup_ns)},
            {"memory_mode", quote(method.explicit_copies ? "explicit_device_allocation_and_pinned_host_copies" :
                                                          "shared_allocations")},
            {"native_submit", method.name.starts_with("level-zero-") ?
                quote(settings.raw_submission == SubmissionMode::immediate ? "immediate_append" : "queue_execute") : "null"},
            {"resident_boundary", quote("host_api_submit_through_completion")},
            {"end_to_end_boundary", method.verify_fused ? quote("fused_upload_plan_download_one_submit") :
                method.explicit_copies ? quote("staged_upload_wait_then_plan_wait_then_download_wait") : "null"},
            {"resident", distribution(method.resident)}, {"end_to_end", distribution(method.end_to_end)},
            {"effective_gflops", method.passed() ? number(2.0 * shape.n * shape.m * shape.p / ns) : "null"},
            {"speedup_vs_level_zero_naive", method.passed() && method.explicit_copies && naive_ns > 0
                ? number(naive_ns / ns) : "null"},
            {"speedup_vs_level_zero_selected", method.passed() && method.explicit_copies && has_plan ? number(selected_ns / ns) : "null"}}) << '\n';
        std::cout << shape.text() << ' ' << method.name << ' ' << status;
        if (method.passed()) std::cout << ' ' << ns / 1000 << " us";
        if (!method.issue.empty()) std::cout << " (" << method.issue << ')';
        std::cout << '\n';
    }
    output.flush();
    if (!output) throw std::runtime_error("failed to write comparison results");
}

void check_saved(const SavedPlan& plan, const Device& device, const Compiler& compiler) {
    if (plan.device_identity != device.identity() || plan.compiler_version != compiler.version() ||
        plan.target != compiler.target())
        throw std::runtime_error("saved plan requires the original device, driver, compiler and target");
}

bool compare(const Request& request, const Runtime& runtime, const Compiler& compiler,
             const std::optional<sycl::queue>& queue, const Options& settings, std::ostream& log,
             std::string_view run_id) {
    const auto shape = request.shape;
    const Sizes sizes(shape);
    const auto& device = runtime.device();
    const auto env = environment(device.properties.deviceId);
    const auto matrix_bytes = sizes.device_bytes();
    const auto staged_bytes = multiply(matrix_bytes, queue ? 2 : 1);
    auto device_bytes = add(staged_bytes, settings.compare_shared ? matrix_bytes : 0);
    const auto selected_scratch = request.plan ? request.plan->candidate.scratch_bytes(shape) : 0;
    device_bytes = add(device_bytes, multiply(selected_scratch, settings.compare_shared ? 2 : 1));
    std::vector<const SavedPlan*> references;
    for (const auto& plan : request.references) {
        check_saved(plan, device, compiler);
        const auto same_key = [&](const SavedPlan* earlier) { return plan.cache_key == earlier->cache_key; };
        if ((request.plan && same_key(&*request.plan)) || std::ranges::any_of(references, same_key)) continue;
        references.push_back(&plan);
        device_bytes = add(device_bytes, plan.candidate.scratch_bytes(shape));
    }
    const auto host_bytes = add(staged_bytes, add(sizes.case_bytes(), multiply(shape.p, sizeof(int64_t))));
    const auto total = add(device_bytes, host_bytes);
    const auto available = env.available_memory ? env.available_memory / 2 : SIZE_MAX;
    const size_t max_alloc = device.properties.maxMemAllocSize;
    if (device_bytes > settings.device_limit || host_bytes > settings.host_limit || total > available ||
        multiply(std::max({sizes.a, sizes.b, sizes.c}), sizeof(float)) > max_alloc ||
        uint64_t{4} * shape.m > (uint64_t{1} << 24))
        throw std::runtime_error("shape exceeds comparison memory or exact FP32 reference limits");
    [[maybe_unused]] const auto scratch_limit = std::min({settings.device_limit - device_bytes, available - total, max_alloc});

    if (request.plan) check_saved(*request.plan, device, compiler);
    Workspace raw(runtime, sizes);
    std::optional<Workspace> shared_workspace;
    const auto setup_start = Clock::now();
    BuildMetrics naive_build;
    std::optional<ExecutionPlan> naive;
    if (!settings.no_naive) naive.emplace(runtime, raw, compiler, shape, Candidate{}, Deadline::max(), naive_build);
    const auto naive_setup_ns = elapsed_ns(setup_start);
    const bool naive_selected = request.plan && request.plan->candidate == Candidate{};
    std::unique_ptr<ExecutionPlan> tuned;
    std::vector<std::unique_ptr<ExecutionPlan>> previous;
    std::optional<ExecutionPlan> shared_plan;
    std::optional<SyclWorkspace> sycl_buffers;
#ifdef GEMM_HAS_ONEDNN
    std::optional<DnnlMatmul> dnnl;
#endif
    if (queue) sycl_buffers.emplace(*queue, sizes);

    std::vector<Method> methods;
    methods.reserve(6 + references.size());
    if (naive) {
        auto& baseline = methods.emplace_back("level-zero-naive");
        baseline.metadata = raw_metadata({}, naive_build, naive_selected);
        baseline.setup_ns = naive_setup_ns;
        attach_raw(baseline, raw, *naive, settings.fused_raw_transfers);
        if (naive_selected && request.plan->cache_key != naive_build.key())
            throw std::runtime_error("saved naive plan does not match the current native cache key");
    }
    auto attach_saved = [&](const SavedPlan& plan, std::string_view label,
                            std::unique_ptr<ExecutionPlan>& storage, bool selected) {
        const auto start = Clock::now();
        BuildMetrics build;
        storage = std::make_unique<ExecutionPlan>(runtime, raw, compiler, shape, plan.candidate,
                                                  Deadline::max(), build, plan.candidate.scratch_bytes(shape));
        if (plan.cache_key != build.key())
            throw std::runtime_error("saved plan does not match the current compiled plan key");
        auto& method = methods.emplace_back(label);
        method.metadata = raw_metadata(plan.candidate, build, selected);
        method.setup_ns = elapsed_ns(start);
        attach_raw(method, raw, *storage, settings.fused_raw_transfers);
    };
    if (request.plan && !naive_selected)
        attach_saved(*request.plan, "level-zero-selected", tuned, true);
    for (const auto* reference : references) {
        if (reference->cache_key == naive_build.key()) continue;
        const auto label = previous.empty() ? std::string("level-zero-previous") :
                                              "level-zero-reference-" + to_string(previous.size() + 1);
        attach_saved(*reference, label, previous.emplace_back(), false);
    }

    if (settings.compare_shared) {
        auto& method = methods.emplace_back("level-zero-shared");
        method.explicit_copies = false;
        const auto start = Clock::now();
        const auto candidate = request.plan ? request.plan->candidate : Candidate{};
        BuildMetrics build;
        shared_workspace.emplace(runtime, sizes, true);
        shared_plan.emplace(runtime, *shared_workspace, compiler, shape, candidate, Deadline::max(), build, selected_scratch);
        if (request.plan && request.plan->cache_key != build.key())
            throw std::runtime_error("shared experiment does not match the selected native cache key");
        method.metadata = raw_metadata(candidate, build, false);
        method.setup_ns = elapsed_ns(start);
        attach(method, *shared_workspace, [&] { shared_plan->execute(); });
    }

    auto& mkl = methods.emplace_back("onemkl");
#ifdef GEMM_HAS_ONEMKL
    if (sycl_buffers) {
        std::array<char, 256> version{};
        mkl_get_version_string(version.data(), version.size());
        mkl.metadata = object({{"version", quote(version.data())}, {"cmake_package_version", quote(GEMM_MKL_VERSION)}, {"runtime", quote("SYCL Level Zero")},
            {"device_driver_version", quote(queue->get_device().get_info<sycl::info::device::driver_version>())},
            {"function", quote("oneapi::mkl::blas::row_major::gemm")},
            {"compute_mode", quote("standard")}, {"scratch_bytes", "null"}});
        attach(mkl, *sycl_buffers, [&] { mkl_execute(*sycl_buffers, shape); });
    } else {
        mkl.issue = "no SYCL Level Zero GPU with the selected native device UUID";
    }
#else
    mkl.issue = "oneMKL SYCL BLAS was unavailable at build time";
#endif

    const auto math = settings.dnnl_math == DnnlMath::tf32 ? "tf32" :
                      settings.dnnl_math == DnnlMath::any ? "any" : "strict";
    auto& dnnl_method = methods.emplace_back(settings.dnnl_math == DnnlMath::strict ? "onednn" : "onednn-" + std::string(math));
#ifdef GEMM_HAS_ONEDNN
    if (sycl_buffers) {
        const auto start = Clock::now();
        try {
            dnnl.emplace(*sycl_buffers, shape, scratch_limit, settings.dnnl_math);
            const auto* v = dnnl_version();
            const auto version = to_string(v->major) + "." + to_string(v->minor) + "." + to_string(v->patch);
            dnnl_method.metadata = object({{"version", quote(version)}, {"runtime", quote("SYCL Level Zero")},
                {"device_driver_version", quote(queue->get_device().get_info<sycl::info::device::driver_version>())},
                {"function", quote("dnnl::matmul")}, {"gpu_implementation", quote(dnnl->implementation())},
                {"fpmath_mode", quote(math)}, {"accumulation_mode", quote("strict")},
                {"scratch_bytes", to_string(dnnl->scratch_bytes())}});
            attach(dnnl_method, *sycl_buffers, [&] { dnnl->execute(); });
        } catch (const dnnl::error& error) {
            if (error.status != dnnl_unimplemented) throw;
            dnnl_method.issue = error.what();
        }
        dnnl_method.setup_ns = elapsed_ns(start);
    } else {
        dnnl_method.issue = "no SYCL Level Zero GPU with the selected native device UUID";
    }
#else
    dnnl_method.issue = "an Intel SYCL GPU build of oneDNN was unavailable at build time";
#endif

    try {
        for (size_t i = 0; i < validation_patterns.size(); ++i)
            validate(methods, reference(shape, validation_patterns[i], case_seed(settings.seed, Stage::validation, i)),
                     Stage::validation);
        const auto test = reference(shape, settings.performance_pattern, case_seed(settings.seed, Stage::performance, 0));
        validate(methods, test, Stage::performance);
        measure(methods, settings);
    } catch (const std::exception& error) {
        for (auto& method : methods)
            if (method.passed()) method.issue = "comparison interrupted: " + std::string(error.what());
        report(log, device, env, settings, run_id, shape, methods, request.plan.has_value());
        throw;
    }
    report(log, device, env, settings, run_id, shape, methods, request.plan.has_value());
    return std::ranges::all_of(methods, [&](const auto& method) {
        return method.passed() || (!settings.require_all && !method.available());
    });
}

void usage() {
    std::cout << "gemm-compare (--suite smoke|quick | --shape N,M,P | --plan PATH)...\n"
                 "  --reference-plan PATH --compare-shared --repeats N --warmups N --seed N --round N --results PATH --require-all\n"
                 "  --no-naive compares saved optimized plans and vendor baselines without the naive kernel\n"
                 "  --fused-raw-transfers submits raw Level Zero uploads, GEMM, and download together\n"
                 "  --immediate-raw-submit appends native command lists to an immediate Level Zero list\n"
                 "  --onednn-fpmath strict|tf32|any chooses the oneDNN conversion policy\n"
                 "  --performance-pattern dense|localized-range|operand-range|coherent-rounding\n"
                 "  --device HEX_ID --uuid HEX_UUID --gpu-limit-mib N --host-limit-mib N\n";
}
}

int main(int argc, char** argv) {
    Options options;
    try {
        install_signal_handlers();
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--help") { usage(); return 0; }
            if (option == "--skip-unavailable") { options.skip = true; continue; }
            if (option == "--compare-shared") { options.compare_shared = true; continue; }
            if (option == "--require-all") { options.require_all = true; continue; }
            if (option == "--no-naive") { options.no_naive = true; continue; }
            if (option == "--fused-raw-transfers") { options.fused_raw_transfers = true; continue; }
            if (option == "--immediate-raw-submit") { options.raw_submission = SubmissionMode::immediate; continue; }
            if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(option));
            const std::string_view value = argv[i];
            if (option == "--shape") options.shapes.push_back({Shape::parse(value), std::nullopt, {}});
            else if (option == "--plan") {
                auto plan = SavedPlan::load(value);
                options.shapes.push_back({plan.shape, std::move(plan), {}});
            } else if (option == "--reference-plan") {
                options.reference_plans.push_back(SavedPlan::load(value));
            } else if (option == "--suite") {
                for (auto shape : suite(value)) options.shapes.push_back({shape, std::nullopt, {}});
            } else if (option == "--results") options.results = value;
            else if (option == "--repeats") options.repeats = integer(value, 100000);
            else if (option == "--warmups") options.warmups = integer(value, 100000);
            else if (option == "--seed") options.seed = integer(value, UINT64_MAX);
            else if (option == "--round") options.round = integer(value, 65000);
            else if (option == "--onednn-fpmath") {
                if (value == "strict") options.dnnl_math = DnnlMath::strict;
                else if (value == "tf32") options.dnnl_math = DnnlMath::tf32;
                else if (value == "any") options.dnnl_math = DnnlMath::any;
                else throw std::invalid_argument("unknown oneDNN fpmath mode");
            }
            else if (option == "--performance-pattern") {
                if (value == "dense") options.performance_pattern = Pattern::dense;
                else if (value == "localized-range") options.performance_pattern = Pattern::localized_range;
                else if (value == "operand-range") options.performance_pattern = Pattern::operand_range;
                else if (value == "coherent-rounding") options.performance_pattern = Pattern::coherent_rounding;
                else throw std::invalid_argument("unknown performance pattern");
            }
            else if (option == "--gpu-limit-mib") options.device_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else if (option == "--host-limit-mib") options.host_limit = multiply(integer(value, SIZE_MAX), 1024 * 1024);
            else if (option == "--device") options.device_id = static_cast<uint32_t>(
                integer(value.starts_with("0x") ? value.substr(2) : value, 0xffff, 16));
            else if (option == "--uuid") options.uuid = value;
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (options.shapes.empty() || !options.repeats)
            throw std::invalid_argument("provide at least one shape and a positive repeat count");
        if (options.no_naive &&
            (std::ranges::any_of(options.shapes, [](const auto& r) { return !r.plan || r.plan->candidate == Candidate{}; }) ||
             std::ranges::any_of(options.reference_plans, [](const auto& p) { return p.candidate == Candidate{}; })))
            throw std::invalid_argument("--no-naive requires saved optimized plans for every shape and reference");
        for (const auto& plan : options.reference_plans) {
            const auto matches = [&](const Request& entry) { return entry.shape == plan.shape; };
            const auto request = std::ranges::find_if(options.shapes, matches);
            if (std::ranges::count_if(options.shapes, matches) != 1)
                throw std::invalid_argument("reference plan must match exactly one comparison shape");
            request->references.push_back(plan);
        }
        const auto device = select_device(options.device_id, options.uuid);
        const Runtime runtime(device, options.raw_submission);
        if (!device.ip_version) throw std::runtime_error("the selected device does not report a native compiler target");
        const Compiler compiler(GEMM_OCLOC, GEMM_CACHE_DIR, to_string(device.ip_version), device.identity());

        std::optional<sycl::queue> queue;
#if defined(GEMM_HAS_ONEMKL) || defined(GEMM_HAS_ONEDNN)
        if (auto sycl_device = find_sycl_device(device)) {
            auto async_errors = [](sycl::exception_list errors) {
                if (errors.begin() != errors.end()) std::rethrow_exception(*errors.begin());
            };
            queue.emplace(*sycl_device, async_errors, sycl::property_list{sycl::property::queue::in_order{}});
        }
#endif
        if (options.results.has_parent_path()) fs::create_directories(options.results.parent_path());
        std::ofstream output(options.results, std::ios::app);
        if (!output) throw std::runtime_error("cannot append to " + options.results.string());
        const auto run_id = utc_now() + "-" + to_string(getpid()) + "-" + hex(Clock::now().time_since_epoch().count());
        bool passed = true;
        for (const auto& shape : options.shapes) {
            check_cancelled();
            passed = compare(shape, runtime, compiler, queue, options, output, run_id) && passed;
        }
        return passed ? 0 : 1;
    } catch (const Unavailable& error) {
        std::cerr << (options.skip ? "SKIP: " : "error: ") << error.what() << '\n';
        return options.skip ? 77 : 1;
    } catch (const Cancelled& error) {
        std::cerr << error.what() << '\n';
        return 130;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
