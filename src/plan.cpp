#include "gemm/plan.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace gemm {
std::string_view Candidate::algorithm() const { return tile ? "tiled" : "naive"; }
std::string Candidate::json() const {
    using std::to_string;
    return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
        {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)}});
}
size_t Candidate::slm() const { return multiply(multiply(tile, tile), 2 * sizeof(float)); }

Candidate Candidate::tiled(uint32_t tile, uint32_t unroll) {
    if (tile != 8 && tile != 16 && tile != 32)
        throw std::invalid_argument("tile must be 8, 16, or 32");
    if (unroll != 1 && unroll != 4)
        throw std::invalid_argument("unroll must be 1 or 4");
    return {tile, tile, tile, unroll};
}

Workspace::Workspace(const Runtime& runtime, const Sizes& sizes)
    : runtime_(runtime), a_(runtime.allocate(multiply(sizes.a, sizeof(float)))),
      b_(runtime.allocate(multiply(sizes.b, sizeof(float)))), c_(runtime.allocate(multiply(sizes.c, sizeof(float)))),
      host_a_(runtime.allocate(a_.size(), true)), host_b_(runtime.allocate(b_.size(), true)),
      host_c_(runtime.allocate(c_.size(), true)), upload_(runtime.list()), poison_(runtime.list()), download_(runtime.list()) {
    copy(upload_, a_, host_a_);
    barrier(upload_);
    copy(upload_, b_, host_b_);
    barrier(upload_);
    close(upload_);
    copy(poison_, c_, host_c_);
    barrier(poison_);
    close(poison_);
    barrier(download_);
    copy(download_, host_c_, c_);
    close(download_);
}

void Workspace::stage(std::span<const float> a, std::span<const float> b) const {
    if (a.size_bytes() != a_.size() || b.size_bytes() != b_.size())
        throw std::invalid_argument("host inputs do not match workspace size");
    std::memcpy(host_a_.data(), a.data(), a_.size());
    std::memcpy(host_b_.data(), b.data(), b_.size());
}
void Workspace::upload(bool poison) const {
    runtime_.submit(upload_);
    if (poison) {
        std::fill_n(static_cast<float*>(host_c_.data()), c_.size() / sizeof(float),
                    std::numeric_limits<float>::quiet_NaN());
        runtime_.submit(poison_);
    }
}
void Workspace::download() const { runtime_.submit(download_); }
std::span<const float> Workspace::output() const {
    return {static_cast<const float*>(host_c_.data()), c_.size() / sizeof(float)};
}
void Workspace::set_arguments(const Kernel& kernel) const {
    argument(kernel, 0, a_.data());
    argument(kernel, 1, b_.data());
    argument(kernel, 2, c_.data());
}

ExecutionPlan::ExecutionPlan(const Runtime& runtime, const Workspace& workspace, const Compiler& compiler,
                             Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics)
    : runtime_(runtime), workspace_(workspace) {
    if (candidate.tile && candidate != Candidate::tiled(candidate.tile, candidate.unroll))
        throw std::invalid_argument("tiled workgroup must match the square tile");
    const auto& limits = runtime.device().compute;
    const auto threads = multiply(candidate.group_x, candidate.group_y);
    if (!threads || candidate.group_x > limits.maxGroupSizeX || candidate.group_y > limits.maxGroupSizeY ||
        threads > limits.maxTotalGroupSize || candidate.slm() > limits.maxSharedLocalMemory)
        throw std::invalid_argument("candidate workgroup or SLM exceeds device limits");
    groups_ = {ceil_div(shape.p, candidate.group_x), ceil_div(shape.n, candidate.group_y), 1};
    if (groups_.groupCountX > limits.maxGroupCountX || groups_.groupCountY > limits.maxGroupCountY)
        throw std::invalid_argument("candidate dispatch exceeds group-count limits");

    const auto algorithm = std::string(candidate.algorithm());
    const auto source = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels" / (algorithm + "_gemm.cl"));
    const auto define = [](std::string_view key, uint32_t value) {
        return " -D" + std::string(key) + "=" + std::to_string(value) + "U";
    };
    auto defines = define("DIM_N", shape.n) + define("DIM_M", shape.m) + define("DIM_P", shape.p);
    if (candidate.tile) defines += define("TILE", candidate.tile) + define("UNROLL", candidate.unroll);
    compiler.build(source, shape.text() + ":" + candidate.json(), defines, deadline, metrics.build);
    const auto module_start = Clock::now();
    try {
        module_ = runtime.module(metrics.build.binary, metrics.module_log);
    } catch (...) {
        metrics.module_ns = elapsed_ns(module_start);
        throw;
    }
    metrics.module_ns = elapsed_ns(module_start);
    metrics.build.binary.clear();
    const auto setup_start = Clock::now();
    kernel_ = create_kernel(module_, ("gemm_" + algorithm).c_str());
    workspace.set_arguments(kernel_);
    ze_kernel_max_group_size_ext_properties_t kernel_limit{};
    kernel_limit.stype = ZE_STRUCTURE_TYPE_KERNEL_MAX_GROUP_SIZE_EXT_PROPERTIES;
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    if (runtime.device().kernel_group_limit_supported) props.pNext = &kernel_limit;
    check(zeKernelGetProperties(kernel_.get(), &props), "zeKernelGetProperties");
    metrics.local_bytes = props.localMemSize;
    metrics.private_bytes = props.privateMemSize;
    metrics.spill_bytes = props.spillMemSize;
    metrics.kernel_group_limit = kernel_limit.maxGroupSize;
    if ((props.requiredGroupSizeX && props.requiredGroupSizeX != candidate.group_x) ||
        (props.requiredGroupSizeY && props.requiredGroupSizeY != candidate.group_y) ||
        (props.requiredGroupSizeZ && props.requiredGroupSizeZ != 1) ||
        props.localMemSize > limits.maxSharedLocalMemory ||
        (kernel_limit.maxGroupSize && threads > kernel_limit.maxGroupSize) ||
        props.numKernelArgs != 3)
        throw std::runtime_error("compiled kernel resources or ABI are incompatible with the plan");
    const std::span subgroups(limits.subGroupSizes,
        std::min(limits.numSubGroupSizes, uint32_t{ZE_SUBGROUPSIZE_COUNT}));
    if (props.requiredSubgroupSize && std::ranges::find(subgroups, props.requiredSubgroupSize) == subgroups.end())
        throw std::runtime_error("kernel requires an unsupported subgroup size");

    if (props.requiredNumSubGroups && props.requiredSubgroupSize &&
        ceil_div(static_cast<uint32_t>(threads), props.requiredSubgroupSize) != props.requiredNumSubGroups)
        throw std::runtime_error("candidate workgroup does not meet the required subgroup count");
    check(zeKernelSetGroupSize(kernel_.get(), candidate.group_x, candidate.group_y, 1), "zeKernelSetGroupSize(GEMM)");
    dispatch_ = runtime.list();
    launch(dispatch_, kernel_, groups_);
    barrier(dispatch_);
    close(dispatch_);
    metrics.setup_ns = elapsed_ns(setup_start);
}

double ExecutionPlan::resident() const {
    const auto start = Clock::now();
    runtime_.submit(dispatch_);
    return elapsed_ns(start);
}

double ExecutionPlan::end_to_end() const {
    const auto start = Clock::now();
    workspace_.upload();
    runtime_.submit(dispatch_);
    workspace_.download();
    return elapsed_ns(start);
}

std::vector<KernelTime> ExecutionPlan::profile(size_t repeats) const {
    Timestamp timestamp(runtime_);
    auto list = runtime_.list();
    launch(list, kernel_, groups_, timestamp.event());
    barrier(list);
    close(list);
    std::vector<KernelTime> samples;
    for (size_t i = 0; i < repeats; ++i) samples.push_back(timestamp.measure(runtime_, list));
    return samples;
}
}
