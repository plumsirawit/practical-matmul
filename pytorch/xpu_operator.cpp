#include "gemm/optimizer.hpp"

#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <mutex>

namespace {
using namespace gemm;
constexpr auto level_zero = sycl::backend::ext_oneapi_level_zero;
constexpr std::array replay_files{
    "1024/refinement/guarded.plan",
    "2048/refinement/tileguard.plan",
};
constexpr std::array sizes{1024, 2048};
constexpr const char* arc_uuid = "8680a064040000000002000000000000";
constexpr uint8_t arc_uuid_bytes[] = {0x86, 0x80, 0xa0, 0x64, 4, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0};

bool compatible_pointer(ze_context_handle_t context, ze_device_handle_t device, const void* ptr) {
    if (reinterpret_cast<uintptr_t>(ptr) % 64) return false;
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

    ExecutionPlan& plan(size_t index) {
        auto& slot = plans[index];
        if (!slot) {
            const auto saved = SavedPlan::load(fs::path(GEMM_SOURCE_DIR) / "results/autoresearch/2026-12-09" /
                                              replay_files[index]);
            const auto size = static_cast<uint32_t>(sizes[index]);
            if (saved.shape != Shape{size, size, size} || !saved.candidate.guarded_xmx() ||
                saved.device_identity != device.identity() || saved.compiler_version != compiler.version() ||
                saved.target != compiler.target())
                throw std::runtime_error("saved XMX plan does not match this PyTorch device or compiler");
            BuildMetrics metrics;
            auto candidate = std::make_unique<ExecutionPlan>(
                runtime, compiler, saved.shape, saved.candidate, Clock::now() + std::chrono::seconds(30),
                metrics, 64 * 1024 * 1024);
            if (metrics.key() != saved.cache_key)
                throw std::runtime_error("saved XMX plan does not match the compiled native cache key");
            slot = std::move(candidate);
        }
        return *slot;
    }

    sycl::context context;
    Device device;
    Runtime runtime;
    Compiler compiler;
    std::array<std::unique_ptr<ExecutionPlan>, sizes.size()> plans;
    std::array<at::Tensor, 3> in_flight_after_timeout;
    bool submission_failed{};
};

std::optional<at::Tensor> try_mm(const at::Tensor& a, const at::Tensor& b) {
    if (!a.is_xpu() || a.device() != b.device() || a.layout() != at::kStrided ||
        b.layout() != at::kStrided || a.dim() != 2 || b.dim() != 2 ||
        a.scalar_type() != at::kFloat || b.scalar_type() != at::kFloat ||
        !a.is_contiguous() || !b.is_contiguous() || a.is_neg() || b.is_neg() ||
        (at::GradMode::is_enabled() && (a.requires_grad() || b.requires_grad())))
        return std::nullopt;
    const auto selected = std::ranges::find(sizes, a.size(0));
    if (selected == sizes.end() || a.size(1) != *selected || b.size(0) != *selected || b.size(1) != *selected)
        return std::nullopt;

    const c10::DeviceGuard device_guard(a.device());
    const auto stream = c10::xpu::getCurrentXPUStream(a.get_device());
    const auto& queue = stream.queue();
    if (queue.get_backend() != level_zero || stream.is_capturing()) return std::nullopt;
    const auto context = queue.get_context();
    if (context != c10::xpu::get_device_context()) return std::nullopt;
    const auto native_context = sycl::get_native<level_zero>(context);
    const auto native_device = sycl::get_native<level_zero>(queue.get_device());
    ze_device_properties_t properties{};
    properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    check(zeDeviceGetProperties(native_device, &properties), "zeDeviceGetProperties(PyTorch stream)");
    if (properties.vendorId != 0x8086 || properties.deviceId != 0x64a0 ||
        !std::ranges::equal(properties.uuid.id, arc_uuid_bytes))
        return std::nullopt;
    const auto* ap = a.const_data_ptr<float>();
    const auto* bp = b.const_data_ptr<float>();
    if (!compatible_pointer(native_context, native_device, ap) ||
        !compatible_pointer(native_context, native_device, bp))
        return std::nullopt;

    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    static Session session(context);
    if (native_device != session.device.handle || native_context != session.runtime.context())
        return std::nullopt;
    TORCH_CHECK(!session.submission_failed, "The previous native XMX submission failed");
    auto& plan = session.plan(static_cast<size_t>(selected - sizes.begin()));
    auto result = at::empty({a.size(0), b.size(1)}, a.options());
    auto* cp = result.mutable_data_ptr<float>();
    if (!compatible_pointer(native_context, native_device, cp)) return std::nullopt;
    try {
        stream.synchronize();
        plan.execute({ap, bp, cp});
    } catch (...) {
        session.submission_failed = true;
        if (!can_release_gpu_handles()) session.in_flight_after_timeout = {a, b, result};
        throw;
    }
    return result;
}
}

TORCH_LIBRARY(practical_matmul, m) {
    m.def("try_mm(Tensor a, Tensor b) -> Tensor?");
}

TORCH_LIBRARY_IMPL(practical_matmul, XPU, m) {
    m.impl("try_mm", TORCH_FN(try_mm));
}
