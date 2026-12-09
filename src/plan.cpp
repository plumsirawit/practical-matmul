#include "gemm/plan.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace gemm {
std::string_view name(OperandSchedule schedule) {
    switch (schedule) {
    case OperandSchedule::serial: return "serial";
    case OperandSchedule::prefetch: return "prefetch";
    case OperandSchedule::prefetch_two: return "prefetch_two";
    case OperandSchedule::pipeline: return "pipeline";
    }
    throw std::invalid_argument("invalid operand schedule");
}

OperandSchedule parse_schedule(std::string_view value) {
    for (auto schedule : {OperandSchedule::serial, OperandSchedule::prefetch, OperandSchedule::prefetch_two,
                          OperandSchedule::pipeline})
        if (name(schedule) == value) return schedule;
    throw std::invalid_argument("unknown operand schedule: " + std::string(value));
}

std::string_view Candidate::algorithm() const {
    switch (registers) {
    case RegisterKernel::blocked: return "blocked";
    case RegisterKernel::subgroup: return "subgroup";
    case RegisterKernel::block_io: return "block_io";
    case RegisterKernel::block_io_store: return "block_io_store";
    case RegisterKernel::block_advanced: return "block_advanced";
    case RegisterKernel::split_k: return "split_k";
    case RegisterKernel::none: return tile ? "tiled" : "naive";
    }
    throw std::invalid_argument("unknown register kernel");
}

std::string Candidate::json() const {
    using std::to_string;
    if (registers == RegisterKernel::block_advanced)
        return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
            {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)},
            {"rows_per_item", to_string(rows_per_item)}, {"cols_per_item", to_string(cols_per_item)},
            {"operand_schedule", json::quote(name(schedule))}, {"requested_grf", to_string(grf)}});
    if (registers != RegisterKernel::none)
        return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
            {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)},
            {"rows_per_item", to_string(rows_per_item)}, {"cols_per_item", to_string(cols_per_item)}});
    return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
        {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)}});
}

size_t Candidate::slm() const {
    if (registers == RegisterKernel::split_k)
        return multiply(multiply(group_y, output_columns()), sizeof(float));
    if (registers == RegisterKernel::blocked)
        return multiply(multiply(tile, add(add(output_rows(), 1), output_columns())), sizeof(float));
    if (registers != RegisterKernel::none) return 0;
    return multiply(multiply(tile, tile), 2 * sizeof(float));
}

Candidate Candidate::tiled(uint32_t tile, uint32_t unroll) {
    if (tile != 8 && tile != 16 && tile != 32)
        throw std::invalid_argument("tile must be 8, 16, or 32");
    if (unroll != 1 && unroll != 4)
        throw std::invalid_argument("unroll must be 1 or 4");
    return {tile, tile, tile, unroll};
}

Candidate Candidate::register_tile(RegisterKernel kernel, uint32_t x, uint32_t y, uint32_t k,
                                   uint32_t rows, uint32_t columns, uint32_t unroll) {
    Candidate result{x, y, k, unroll, kernel, rows, columns};
    result.validate();
    return result;
}

Candidate Candidate::split_k(uint32_t partitions, uint32_t columns) {
    Candidate result{16, partitions, 16, 16, RegisterKernel::split_k, 1, columns};
    result.validate();
    return result;
}

Candidate Candidate::advanced_tile(uint32_t y, uint32_t k, uint32_t rows, uint32_t columns,
                                    OperandSchedule schedule, uint32_t grf) {
    Candidate result{16, y, k, k, RegisterKernel::block_advanced, rows, columns, schedule, grf};
    result.validate();
    return result;
}

void Candidate::validate() const {
    if (registers != RegisterKernel::block_advanced && (schedule != OperandSchedule::serial || grf != 0))
        throw std::invalid_argument("operand scheduling and GRF controls require the advanced kernel");
    if (registers == RegisterKernel::none) {
        if (*this != (tile ? tiled(tile, unroll) : Candidate{}))
            throw std::invalid_argument("invalid naive or square tiled configuration");
        return;
    }
    if (registers == RegisterKernel::split_k) {
        if (group_x != 16 || (group_y != 2 && group_y != 4 && group_y != 8 && group_y != 16 && group_y != 32) ||
            tile != 16 || unroll != 16 || rows_per_item != 1 ||
            (cols_per_item != 1 && cols_per_item != 2 && cols_per_item != 4))
            throw std::invalid_argument("invalid split-K subgroup configuration");
        return;
    }
    if ((group_x != 8 && group_x != 16 && group_x != 32) || !group_y || group_y > 8 ||
        (tile != 8 && tile != 16 && tile != 32) ||
        (rows_per_item != 2 && rows_per_item != 4 && rows_per_item != 8 && rows_per_item != 16) ||
        (cols_per_item != 1 && cols_per_item != 2 && cols_per_item != 4))
        throw std::invalid_argument("invalid register tile configuration");
    if (registers == RegisterKernel::block_advanced) {
        if (group_x != 16 || rows_per_item < 4 || unroll != tile || (grf != 0 && grf != 128 && grf != 256))
            throw std::invalid_argument("invalid advanced subgroup kernel configuration");
        static_cast<void>(name(schedule));
        return;
    }
    if (uses_block_io() && group_x == 16 &&
        (tile == 8 || tile == 16) && rows_per_item >= 4 && unroll == tile) return;
    if ((unroll == 1 || unroll == 4) &&
        (registers == RegisterKernel::blocked ||
         (registers == RegisterKernel::subgroup && group_x == 16 && tile == 16))) return;
    throw std::invalid_argument("invalid subgroup kernel configuration");
}

Workspace::Staging::Staging(const Runtime& runtime, const Buffer& device_a, const Buffer& device_b,
                                  const Buffer& device_c)
    : a(runtime.allocate(device_a.size(), AllocationKind::host)), b(runtime.allocate(device_b.size(), AllocationKind::host)),
      c(runtime.allocate(device_c.size(), AllocationKind::host)), upload(runtime.list()), poison(runtime.list()),
      download(runtime.list()) {
    copy(upload, device_a, a);
    barrier(upload);
    copy(upload, device_b, b);
    barrier(upload);
    close(upload);
    copy(poison, device_c, c);
    barrier(poison);
    close(poison);
    barrier(download);
    copy(download, c, device_c);
    close(download);
}

Workspace::Workspace(const Runtime& runtime, const Sizes& sizes, bool shared)
    : runtime_(runtime),
      a_(runtime.allocate(multiply(sizes.a, sizeof(float)), shared ? AllocationKind::shared : AllocationKind::device)),
      b_(runtime.allocate(multiply(sizes.b, sizeof(float)), shared ? AllocationKind::shared : AllocationKind::device)),
      c_(runtime.allocate(multiply(sizes.c, sizeof(float)), shared ? AllocationKind::shared : AllocationKind::device)) {
    if (!shared) staging_.emplace(runtime, a_, b_, c_);
}

void Workspace::stage(std::span<const float> a, std::span<const float> b) const {
    if (a.size_bytes() != a_.size() || b.size_bytes() != b_.size())
        throw std::invalid_argument("host inputs do not match workspace size");
    std::memcpy(staging_ ? staging_->a.data() : a_.data(), a.data(), a.size_bytes());
    std::memcpy(staging_ ? staging_->b.data() : b_.data(), b.data(), b.size_bytes());
}
void Workspace::upload(bool poison) const {
    if (staging_) runtime_.submit(staging_->upload);
    if (poison) {
        auto& host_output = staging_ ? staging_->c : c_;
        std::fill_n(static_cast<float*>(host_output.data()), c_.size() / sizeof(float),
                    std::numeric_limits<float>::quiet_NaN());
        if (staging_) runtime_.submit(staging_->poison);
    }
}
void Workspace::download() const {
    if (staging_) runtime_.submit(staging_->download);
}
std::span<const float> Workspace::output() const {
    auto& host_output = staging_ ? staging_->c : c_;
    return {static_cast<const float*>(host_output.data()), c_.size() / sizeof(float)};
}
void Workspace::set_arguments(const Kernel& kernel) const {
    argument(kernel, 0, a_.data());
    argument(kernel, 1, b_.data());
    argument(kernel, 2, c_.data());
}

ExecutionPlan::ExecutionPlan(const Runtime& runtime, const Workspace& workspace, const Compiler& compiler,
                             Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics)
    : runtime_(runtime), workspace_(workspace) {
    candidate.validate();
    const auto& limits = runtime.device().compute;
    const std::span subgroups(limits.subGroupSizes,
        std::min(limits.numSubGroupSizes, uint32_t{ZE_SUBGROUPSIZE_COUNT}));
    if ((candidate.registers == RegisterKernel::subgroup || candidate.registers == RegisterKernel::split_k ||
         candidate.uses_block_io()) &&
        std::ranges::find(subgroups, 16U) == subgroups.end())
        throw std::invalid_argument("candidate requires subgroup size 16");
    if (candidate.uses_block_io() &&
        (shape.n < 4 || shape.n > (1U << 24) || shape.m < 16 || shape.m > (1U << 22) - 15 ||
         shape.p < 16 || shape.p > (1U << 22) - 15))
        throw std::invalid_argument("shape is outside the Intel 2D block surface bounds");
    if (candidate.registers == RegisterKernel::split_k &&
        (shape.m > (1U << 24) || shape.p > (1U << 22)))
        throw std::invalid_argument("shape is outside split-K indexing or 2D surface bounds");
    if (candidate.registers == RegisterKernel::block_io_store && shape.m % 4 == 0 && shape.p % 4 != 0)
        throw std::invalid_argument("shape does not support an aligned 2D output surface");
    const auto threads = multiply(candidate.group_x, candidate.group_y);
    if (!threads || candidate.group_x > limits.maxGroupSizeX || candidate.group_y > limits.maxGroupSizeY ||
        threads > limits.maxTotalGroupSize || candidate.slm() > limits.maxSharedLocalMemory)
        throw std::invalid_argument("candidate workgroup or SLM exceeds device limits");
    uint32_t groups_y = ceil_div(shape.n, candidate.output_rows());
    if (candidate.uses_block_io() && shape.m % 4 != 0) {
        // Pad the subgroup count to include all four row residues in the last tile.
        const auto subgroups_y = 4 * ceil_div(shape.n, 4 * candidate.rows_per_item);
        groups_y = ceil_div(subgroups_y, candidate.group_y);
    }
    groups_ = {ceil_div(shape.p, candidate.output_columns()), groups_y, 1};
    if (groups_.groupCountX > limits.maxGroupCountX || groups_.groupCountY > limits.maxGroupCountY)
        throw std::invalid_argument("candidate dispatch exceeds group-count limits");

    const auto algorithm = candidate.registers == RegisterKernel::block_io_store
        ? "block_io" : std::string(candidate.algorithm());
    const auto source = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels" / (algorithm + "_gemm.cl"));
    const auto define = [](std::string_view key, uint32_t value) {
        return " -D" + std::string(key) + "=" + std::to_string(value) + "U";
    };
    auto defines = define("DIM_N", shape.n) + define("DIM_M", shape.m) + define("DIM_P", shape.p);
    if (candidate.tile) defines += define("TILE", candidate.tile);
    if (candidate.tile && !candidate.uses_block_io()) defines += define("UNROLL", candidate.unroll);
    if (candidate.registers != RegisterKernel::none)
        defines += define("GROUP_X", candidate.group_x) + define("GROUP_Y", candidate.group_y) +
                   define("MR", candidate.rows_per_item) + define("NR", candidate.cols_per_item);
    if (candidate.registers == RegisterKernel::block_io_store) defines += define("BLOCK_STORE", 1);
    if (candidate.registers == RegisterKernel::block_advanced) {
        const auto distance = candidate.schedule == OperandSchedule::prefetch_two ? 2U :
                              candidate.schedule == OperandSchedule::prefetch ? 1U : 0U;
        defines += define("PREFETCH_DISTANCE", distance) +
                   define("DOUBLE_BUFFER", candidate.schedule == OperandSchedule::pipeline);
        if (candidate.grf) defines += " -cl-intel-" + std::to_string(candidate.grf) + "-GRF-per-thread";
    }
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

void ExecutionPlan::execute() const { runtime_.submit(dispatch_); }

double ExecutionPlan::resident() const {
    const auto start = Clock::now();
    execute();
    return elapsed_ns(start);
}

double ExecutionPlan::end_to_end() const {
    if (workspace_.shared()) throw std::logic_error("staged-copy timing requires a device workspace");
    const auto start = Clock::now();
    workspace_.upload();
    execute();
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
