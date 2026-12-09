#include "gemm/optimizer.hpp"
#include "gemm/blas.hpp"
#include "gemm/level12.hpp"

#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>

namespace {
using namespace gemm;
constexpr auto level_zero = sycl::backend::ext_oneapi_level_zero;
constexpr std::array replay_files{
    "1024/refinement/guarded.plan",
    "2048/refinement/tileguard.plan",
};
struct XmxGeometry {
    Shape shape;
    uint32_t groups, rows, columns, band, padding;
};
constexpr std::array xmx_geometries{
    XmxGeometry{{1024, 1024, 1024}, 4, 16, 4, 4, 0},
    XmxGeometry{{2048, 2048, 2048}, 4, 16, 4, 4, 1},
    XmxGeometry{{128, 768, 3072}, 4, 8, 2, 0, 1},
    XmxGeometry{{128, 1024, 4096}, 4, 8, 2, 0, 1},
    XmxGeometry{{512, 1024, 4096}, 4, 16, 4, 4, 1},
    XmxGeometry{{1024, 1024, 4096}, 4, 16, 4, 4, 1},
    XmxGeometry{{1024, 4096, 1024}, 4, 16, 4, 4, 1},
    XmxGeometry{{128, 4096, 1024}, 4, 16, 4, 4, 1},
    XmxGeometry{{512, 4096, 1024}, 4, 16, 4, 4, 1},
};
constexpr const char* arc_uuid = "8680a064040000000002000000000000";
constexpr uint8_t arc_uuid_bytes[] = {0x86, 0x80, 0xa0, 0x64, 4, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0};

constexpr size_t no_plan = xmx_geometries.size();
enum class Mode { automatic, native, classical, prepared };

bool block_aligned(const void* ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % 64 == 0;
}

bool compatible_pointer(ze_context_handle_t context, ze_device_handle_t device, const void* ptr) {
    ze_memory_allocation_properties_t allocation{};
    allocation.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    ze_device_handle_t owner{};
    const auto status = zeMemGetAllocProperties(context, ptr, &allocation, &owner);
    if (status == ZE_RESULT_ERROR_INVALID_ARGUMENT) return false;
    check(status, "zeMemGetAllocProperties(PyTorch tensor)");
    return allocation.type == ZE_MEMORY_TYPE_DEVICE && owner == device;
}

struct Session {
    explicit Session(const sycl::context& torch_context)
        : context(torch_context), device(select_device(0x64a0, arc_uuid)),
          runtime(device, sycl::get_native<level_zero>(context)),
          compiler(GEMM_OCLOC, GEMM_CACHE_DIR, std::to_string(device.ip_version), device.identity()) {}

    ExecutionPlan& plan(size_t index, bool reusable) {
        auto& slot = reusable ? prepared[index].plan : plans[index];
        if (!slot) {
            const auto& geometry = xmx_geometries[index];
            auto config = Candidate::advanced_tile(geometry.groups, 16, geometry.rows, geometry.columns,
                                                   OperandSchedule::prefetch, 256, geometry.band);
            config.kind = PlanKind::xmx_fp16x3_tileguard;
            config.pitch_pad_lines = geometry.padding;
            std::optional<SavedPlan> saved;
            if (!reusable && index < replay_files.size()) {
                saved = SavedPlan::load(fs::path(GEMM_SOURCE_DIR) / "results/autoresearch/2026-12-09" /
                                       replay_files[index]);
            } else if (reusable) {
                auto directory = geometry.shape.text();
                std::ranges::replace(directory, ',', '-');
                const auto path = fs::path(GEMM_SOURCE_DIR) / "results/pytorch-blas/tuning" /
                                  directory / "prepared.plan";
                if (fs::exists(path)) saved = SavedPlan::load(path);
            }
            if (saved) {
                if (saved->shape != geometry.shape || !saved->candidate.guarded_xmx() ||
                    (reusable && !saved->candidate.tile_guard_xmx()) ||
                    saved->device_identity != device.identity() || saved->compiler_version != compiler.version() ||
                    saved->target != compiler.target())
                    throw std::runtime_error("saved XMX plan does not match this PyTorch device or compiler");
                config = saved->candidate;
            }
            BuildMetrics metrics;
            auto candidate = std::make_unique<ExecutionPlan>(
                runtime, compiler, geometry.shape, config, Clock::now() + std::chrono::seconds(30),
                metrics, 64 * 1024 * 1024);
            if (saved && metrics.key() != saved->cache_key)
                throw std::runtime_error("saved XMX plan does not match the compiled native cache key");
            slot = std::move(candidate);
        }
        return *slot;
    }

    sycl::context context;
    Device device;
    Runtime runtime;
    Compiler compiler;
    std::array<std::unique_ptr<ExecutionPlan>, xmx_geometries.size()> plans;
    struct Prepared {
        std::unique_ptr<ExecutionPlan> plan;
        at::Tensor rhs;
        int64_t version{};
    };
    std::array<Prepared, xmx_geometries.size()> prepared;
    std::optional<Sgemm> sgemm;
    std::array<std::optional<Level12>, 2> level12;
    std::array<at::Tensor, 4> in_flight_after_timeout;
    bool submission_failed{};
};

bool accepts_tensor(const at::Tensor& t, at::Device device) {
    return t.is_xpu() && t.device() == device && t.layout() == at::kStrided &&
           t.scalar_type() == at::kFloat && !t.is_neg() &&
           !(at::GradMode::is_enabled() && t.requires_grad());
}

std::optional<MatrixStrides> broadcast_strides(const at::Tensor& t, std::span<const int64_t> output) {
    if (t.dim() > static_cast<int64_t>(output.size())) return std::nullopt;
    uint64_t strides[3]{};
    for (int64_t i = 1; i <= t.dim(); ++i) {
        const int64_t dim = t.size(-i), wanted = output[output.size() - i];
        if (dim != 1 && dim != wanted) return std::nullopt;
        if (dim != 1) strides[3 - i] = t.stride(-i);
    }
    return MatrixStrides{strides[1], strides[2], strides[0]};
}

size_t xmx_index(Shape shape) {
    return std::ranges::find(xmx_geometries, shape, &XmxGeometry::shape) - xmx_geometries.begin();
}

bool use_auto_gemv(const GemmProblem& problem) {
    return problem.batches == 1 && problem.shape == Shape{1, 1024, 4096} && Sgemm::accepts_gemv(problem);
}

bool use_auto_xmx(const GemmProblem& problem) {
    // The transpose-heavy 2048-square path produced unstable timings.
    return problem.shape == Shape{1024, 1024, 1024} || problem.shape == Shape{1024, 1024, 4096} ||
           (problem.shape == Shape{2048, 2048, 2048} && problem.b.row_major(problem.shape.p));
}

std::mutex session_mutex;
std::optional<Session> session_storage;

template<class Execute>
std::optional<at::Tensor> with_native_tensors(const at::Tensor& a,
                                             std::array<const at::Tensor*, 3> inputs,
                                             std::span<const int64_t> output, Execute execute) {
    const c10::DeviceGuard device_guard(a.device());
    const auto stream = c10::xpu::getCurrentXPUStream(a.get_device());
    const auto& queue = stream.queue();
    if (queue.get_backend() != level_zero || stream.is_capturing()) return std::nullopt;
    const auto context = queue.get_context();
    if (context != c10::xpu::get_device_context()) return std::nullopt;
    const auto native_context = sycl::get_native<level_zero>(context);
    const auto native_device = sycl::get_native<level_zero>(queue.get_device());
    const std::lock_guard lock(session_mutex);
    if (!session_storage) {
        ze_device_properties_t properties{};
        properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        check(zeDeviceGetProperties(native_device, &properties), "zeDeviceGetProperties(PyTorch stream)");
        if (properties.vendorId != 0x8086 || properties.deviceId != 0x64a0 ||
            !std::ranges::equal(properties.uuid.id, arc_uuid_bytes))
            return std::nullopt;
        session_storage.emplace(context);
    }
    auto& session = *session_storage;
    if (native_device != session.device.handle || native_context != session.runtime.context())
        return std::nullopt;
    for (const auto* tensor : inputs)
        if (tensor && !compatible_pointer(native_context, native_device, tensor->const_data_ptr<float>()))
            return std::nullopt;
    TORCH_CHECK(!session.submission_failed, "The previous native BLAS submission failed");
    auto result = at::empty(at::IntArrayRef(output.data(), output.size()), a.options());
    auto* cp = result.mutable_data_ptr<float>();
    if (!compatible_pointer(native_context, native_device, cp)) return std::nullopt;
    try {
        if (!execute(session, stream, cp)) return std::nullopt;
    } catch (...) {
        session.submission_failed = true;
        if (!can_release_gpu_handles()) {
            for (size_t i = 0; i < inputs.size(); ++i)
                if (inputs[i]) session.in_flight_after_timeout[i] = *inputs[i];
            session.in_flight_after_timeout.back() = result;
        }
        throw;
    }
    return result;
}

std::optional<at::Tensor> run(const at::Tensor& a, const at::Tensor& b, const at::Tensor& addend,
                              const GemmProblem& problem, std::span<const int64_t> output,
                              size_t selected, bool legacy, Mode mode) {
    const auto* ap = a.const_data_ptr<float>();
    const auto* bp = b.const_data_ptr<float>();
    if (selected != no_plan && (!block_aligned(ap) || !block_aligned(bp))) selected = no_plan;
    if (mode == Mode::automatic && selected == no_plan && !use_auto_gemv(problem)) return std::nullopt;
    if (mode == Mode::prepared && selected == no_plan) return std::nullopt;
    const auto* dp = problem.beta != 0.0f ? addend.const_data_ptr<float>() : nullptr;
    return with_native_tensors(a, {&a, &b, dp ? &addend : nullptr}, output,
        [&](Session& session, const c10::xpu::XPUStream& stream, float* cp) {
            if (selected != no_plan && !block_aligned(cp)) {
                if (mode == Mode::automatic || mode == Mode::prepared) return false;
                selected = no_plan;
            }
            const bool prepared = mode == Mode::prepared;
            auto* plan = selected == no_plan ? nullptr : &session.plan(selected, prepared);
            if (!legacy && !session.sgemm) session.sgemm.emplace(session.runtime, session.compiler);
            auto* cache = prepared ? &session.prepared[selected] : nullptr;
            const auto version = cache && !b.is_inference() ? b._version() : -1;
            const bool reuse = version >= 0 && cache->rhs.is_same(b) && cache->version == version;
            if (cache && !reuse) cache->rhs.reset();
            stream.synchronize();
            if (legacy) plan->execute({ap, bp, cp});
            else session.sgemm->execute(problem, {{ap, bp, cp}, dp}, plan, reuse);
            if (version >= 0 && !reuse) {
                cache->rhs = b;
                cache->version = version;
            }
            return true;
        });
}

std::optional<at::Tensor> try_mm(const at::Tensor& a, const at::Tensor& b) {
    if (!accepts_tensor(a, a.device()) || !accepts_tensor(b, a.device()) || a.dim() != 2 || b.dim() != 2 ||
        !a.is_contiguous() || !b.is_contiguous())
        return std::nullopt;
    const auto n = a.size(0);
    if ((n != 1024 && n != 2048) || a.size(1) != n || b.size(0) != n || b.size(1) != n) return std::nullopt;
    const auto size = static_cast<uint32_t>(n);
    const GemmProblem problem{{size, size, size}, 1, {size, 1, 0}, {size, 1, 0}, {}, 1, 0};
    const std::array output{n, n};
    return run(a, b, {}, problem, output, xmx_index(problem.shape), true, Mode::automatic);
}

std::optional<at::Tensor> try_sgemm(const at::Tensor& a, const at::Tensor& b, const std::optional<at::Tensor>& addend,
                                    double alpha, double beta, int64_t mode_value) {
    constexpr auto scalar_limit = std::numeric_limits<float>::max();
    if (!accepts_tensor(a, a.device()) || !accepts_tensor(b, a.device()) ||
        (a.dim() != 2 && a.dim() != 3) || b.dim() != a.dim() || a.size(-1) != b.size(-2) ||
        (a.dim() == 3 && a.size(0) != b.size(0)) || a.numel() == 0 || b.numel() == 0 ||
        mode_value < 0 || mode_value > 3 || !(std::abs(alpha) <= scalar_limit) || !(std::abs(beta) <= scalar_limit))
        return std::nullopt;
    const auto rows = a.size(-2), reduction = a.size(-1), columns = b.size(-1);
    const auto batches = a.dim() == 3 ? a.size(0) : 1;
    if (std::max({rows, reduction, columns, batches}) > UINT32_MAX - 15) return std::nullopt;
    const auto matrix_strides = [](const at::Tensor& t) {
        return MatrixStrides{static_cast<uint64_t>(t.stride(-2)), static_cast<uint64_t>(t.stride(-1)),
                             t.dim() == 3 ? static_cast<uint64_t>(t.stride(0)) : 0};
    };
    const std::array dims{batches, rows, columns};
    const auto output = std::span(dims).last(a.dim());
    MatrixStrides add_strides{};
    if (addend) {
        if (!accepts_tensor(*addend, a.device())) return std::nullopt;
        const auto strides = broadcast_strides(*addend, output);
        if (!strides) return std::nullopt;
        add_strides = *strides;
    } else if (beta != 0.0) return std::nullopt;
    const GemmProblem problem{
        {static_cast<uint32_t>(rows), static_cast<uint32_t>(reduction), static_cast<uint32_t>(columns)},
        static_cast<uint32_t>(batches), matrix_strides(a), matrix_strides(b), add_strides,
        static_cast<float>(alpha), static_cast<float>(beta),
    };
    const auto mode = static_cast<Mode>(mode_value);
    auto selected = mode != Mode::classical && Sgemm::accepts_xmx(problem) ? xmx_index(problem.shape) : no_plan;
    if (mode == Mode::prepared && !problem.b.row_major(problem.shape.p)) return std::nullopt;
    if (mode == Mode::automatic && !use_auto_xmx(problem)) selected = no_plan;
    return run(a, b, addend.value_or(at::Tensor{}), problem, output, selected, false, mode);
}

bool valid_scalars(double alpha, double beta) {
    constexpr auto limit = std::numeric_limits<float>::max();
    return std::abs(alpha) <= limit && std::abs(beta) <= limit;
}

VectorInput vector_input(const at::Tensor& t) {
    return {t.const_data_ptr<float>(), t.dim() == 0 ? 0 : static_cast<uint64_t>(t.stride(0))};
}

MatrixInput matrix_input(const at::Tensor& t) {
    return {t.const_data_ptr<float>(), static_cast<uint64_t>(t.stride(0)), static_cast<uint64_t>(t.stride(1))};
}

template<class Execute>
std::optional<at::Tensor> vector_operation(const at::Tensor& a,
                                           std::array<const at::Tensor*, 3> inputs,
                                           std::span<const int64_t> output, bool immediate, Execute execute) {
    return with_native_tensors(a, inputs, output,
        [&](Session& session, const c10::xpu::XPUStream& stream, float* cp) {
            auto& slot = session.level12[immediate];
            if (!slot) slot.emplace(session.runtime, session.compiler, VectorLaunch{128, 256, immediate});
            stream.synchronize();
            execute(*slot, cp);
            return true;
        });
}

std::optional<at::Tensor> try_axpby(const at::Tensor& x, const std::optional<at::Tensor>& y,
                                    double alpha, double beta, bool immediate) {
    if (!accepts_tensor(x, x.device()) || x.dim() != 1 || x.numel() == 0 || !valid_scalars(alpha, beta) ||
        (y && (!accepts_tensor(*y, x.device()) || y->dim() != 1 || y->size(0) != x.size(0))) ||
        (!y && beta != 0))
        return std::nullopt;
    const std::array dims{x.size(0)};
    return vector_operation(x, {&x, y ? &*y : nullptr, nullptr}, dims, immediate, [&](Level12& blas, float* out) {
        blas.axpby(dims[0], static_cast<float>(alpha), vector_input(x), static_cast<float>(beta),
                   y ? vector_input(*y) : VectorInput{}, out);
    });
}

std::optional<at::Tensor> try_reduce(const at::Tensor& x, const std::optional<at::Tensor>& y,
                                    int64_t operation, bool immediate) {
    if (!accepts_tensor(x, x.device()) || x.dim() != 1 || x.numel() == 0 || x.numel() > INT32_MAX ||
        operation < 0 || operation > 2 ||
        (operation == 0 && (!y || !accepts_tensor(*y, x.device()) || y->dim() != 1 || y->size(0) != x.size(0))))
        return std::nullopt;
    const auto rhs = operation == 0 ? &*y : nullptr;
    return vector_operation(x, {&x, rhs, nullptr}, {}, immediate, [&](Level12& blas, float* out) {
        blas.reduce(static_cast<VectorReduction>(operation), x.size(0), vector_input(x),
                    rhs ? vector_input(*rhs) : VectorInput{}, out);
    });
}

std::optional<at::Tensor> try_gemv(const at::Tensor& a, const at::Tensor& x,
                                   const std::optional<at::Tensor>& y, double alpha, double beta,
                                   int64_t structure, bool unit, bool immediate) {
    if (!accepts_tensor(a, a.device()) || !accepts_tensor(x, a.device()) || a.dim() != 2 || x.dim() != 1 ||
        !a.numel() || a.size(1) != x.size(0) || std::max(a.size(0), a.size(1)) > UINT32_MAX ||
        !valid_scalars(alpha, beta) || structure < 0 || structure > 4 ||
        (structure != 0 && a.size(0) != a.size(1)) || (unit && structure < 3) ||
        (y && (!accepts_tensor(*y, a.device()) || y->dim() > 1 ||
               (y->dim() == 1 && y->size(0) != 1 && y->size(0) != a.size(0)))) || (!y && beta != 0))
        return std::nullopt;
    const std::array dims{a.size(0)};
    return vector_operation(a, {&a, &x, y ? &*y : nullptr}, dims, immediate, [&](Level12& blas, float* out) {
        auto addend = y ? vector_input(*y) : VectorInput{};
        if (y && y->numel() == 1) addend.stride = 0;
        blas.gemv(a.size(0), a.size(1), static_cast<float>(alpha), matrix_input(a), vector_input(x),
                  static_cast<float>(beta), addend, out, static_cast<MatrixKind>(structure), unit);
    });
}

std::optional<at::Tensor> try_ger(const at::Tensor& x, const at::Tensor& y,
                                  const std::optional<at::Tensor>& a, double alpha, double beta, bool immediate) {
    if (!accepts_tensor(x, x.device()) || !accepts_tensor(y, x.device()) || x.dim() != 1 || y.dim() != 1 ||
        x.numel() == 0 || y.numel() == 0 || std::max(x.size(0), y.size(0)) > UINT32_MAX ||
        !valid_scalars(alpha, beta) || (!a && beta != 0))
        return std::nullopt;
    const std::array dims{x.size(0), y.size(0)};
    MatrixInput addend{};
    if (a) {
        if (!accepts_tensor(*a, x.device())) return std::nullopt;
        const auto strides = broadcast_strides(*a, dims);
        if (!strides) return std::nullopt;
        addend = {a->const_data_ptr<float>(), strides->row, strides->column};
    }
    return vector_operation(x, {&x, &y, a ? &*a : nullptr}, dims, immediate, [&](Level12& blas, float* out) {
        blas.ger(dims[0], dims[1], static_cast<float>(alpha), vector_input(x), vector_input(y),
                 static_cast<float>(beta), addend, out);
    });
}

std::optional<at::Tensor> try_trsv(const at::Tensor& a, const at::Tensor& rhs, bool upper, bool unit, bool immediate) {
    if (!accepts_tensor(a, a.device()) || !accepts_tensor(rhs, a.device()) || a.dim() != 2 || rhs.dim() != 1 ||
        a.size(0) != a.size(1) || a.size(0) != rhs.size(0) || a.size(0) < 1 || a.size(0) > 512)
        return std::nullopt;
    const std::array dims{rhs.size(0)};
    return vector_operation(a, {&a, &rhs, nullptr}, dims, immediate, [&](Level12& blas, float* out) {
        blas.trsv(dims[0], matrix_input(a), vector_input(rhs), out, upper, unit);
    });
}
}

TORCH_LIBRARY(practical_matmul, m) {
    m.def("try_mm(Tensor a, Tensor b) -> Tensor?");
    m.def("try_sgemm(Tensor a, Tensor b, Tensor? addend, float alpha, float beta, int mode) -> Tensor?");
    m.def("try_axpby(Tensor x, Tensor? y, float alpha, float beta, bool immediate) -> Tensor?");
    m.def("try_reduce(Tensor x, Tensor? y, int operation, bool immediate) -> Tensor?");
    m.def("try_gemv(Tensor a, Tensor x, Tensor? y, float alpha, float beta, int structure, bool unit, bool immediate) -> Tensor?");
    m.def("try_ger(Tensor x, Tensor y, Tensor? a, float alpha, float beta, bool immediate) -> Tensor?");
    m.def("try_trsv(Tensor a, Tensor rhs, bool upper, bool unit, bool immediate) -> Tensor?");
}

TORCH_LIBRARY_IMPL(practical_matmul, XPU, m) {
    m.impl("try_mm", TORCH_FN(try_mm));
    m.impl("try_sgemm", TORCH_FN(try_sgemm));
    m.impl("try_axpby", TORCH_FN(try_axpby));
    m.impl("try_reduce", TORCH_FN(try_reduce));
    m.impl("try_gemv", TORCH_FN(try_gemv));
    m.impl("try_ger", TORCH_FN(try_ger));
    m.impl("try_trsv", TORCH_FN(try_trsv));
}
