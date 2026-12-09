#pragma once

#include "gemm/common.hpp"
#include <level_zero/ze_api.h>

#include <cstdio>
#include <utility>

namespace gemm {
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };
class ZeError : public std::runtime_error {
public:
    ZeError(ze_result_t code, std::string_view operation);
    ze_result_t code;
    bool fatal() const;
};
void check(ze_result_t result, std::string_view operation);
bool can_release_gpu_handles() noexcept;

template<class Handle, auto Destroy>
class UniqueZe {
public:
    UniqueZe() = default;
    ~UniqueZe() { reset(); }
    UniqueZe(const UniqueZe&) = delete;
    UniqueZe& operator=(const UniqueZe&) = delete;
    UniqueZe(UniqueZe&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    UniqueZe& operator=(UniqueZe&& other) noexcept {
        if (this != &other) { reset(); handle_ = std::exchange(other.handle_, nullptr); }
        return *this;
    }
    Handle get() const { return handle_; }
    Handle* put() { reset(); return &handle_; }
private:
    void reset() noexcept {
        if (handle_ && can_release_gpu_handles()) {
            const auto result = Destroy(handle_);
            if (result != ZE_RESULT_SUCCESS)
                std::fprintf(stderr, "Level Zero cleanup returned 0x%x\n", static_cast<unsigned>(result));
            handle_ = nullptr;
        }
    }
    Handle handle_{};
};

using List = UniqueZe<ze_command_list_handle_t, zeCommandListDestroy>;
using Module = UniqueZe<ze_module_handle_t, zeModuleDestroy>;
using Kernel = UniqueZe<ze_kernel_handle_t, zeKernelDestroy>;

struct Device {
    ze_driver_handle_t driver{};
    ze_device_handle_t handle{};
    ze_driver_properties_t driver_properties{};
    ze_api_version_t api{};
    ze_device_properties_t properties{};
    ze_device_compute_properties_t compute{};
    ze_device_module_properties_t module{};
    ze_device_memory_access_properties_t access{};
    std::vector<ze_device_memory_properties_t> memory;
    std::vector<ze_command_queue_group_properties_t> queues;
    uint32_t queue_ordinal{};
    uint32_t ip_version{};
    double timer_hz{};
    bool kernel_group_limit_supported{};
    std::string uuid() const;
    std::string identity() const;
    std::string json() const;
};

Device select_device(uint32_t device_id, std::string_view uuid = {});

enum class AllocationKind { device, host, shared };

class Buffer {
public:
    Buffer(ze_context_handle_t context, const Device& device, size_t size, AllocationKind kind,
           size_t alignment = 64);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* data() const { return ptr_; }
    size_t size() const { return size_; }
private:
    ze_context_handle_t context_;
    void* ptr_{};
    size_t size_;
};

struct KernelTime { double host_ns, global_ns, context_ns; };
enum class SubmissionMode { queued, immediate };

class Runtime {
public:
    explicit Runtime(const Device& device, SubmissionMode submission = SubmissionMode::queued);
    Runtime(const Device& device, ze_context_handle_t borrowed_context);
    Buffer allocate(size_t size, AllocationKind kind = AllocationKind::device) const;
    List list(ze_command_list_flags_t flags = 0) const;
    List immediate_list() const;
    void submit(const List& list) const;
    void wait_immediate(const List& list) const;
    Module module(std::string_view binary, std::string& build_log, ze_module_format_t format = ZE_MODULE_FORMAT_NATIVE) const;
    const Device& device() const { return device_; }
    ze_context_handle_t context() const { return borrowed_context_ ? borrowed_context_ : context_.get(); }
private:
    void create_submission(SubmissionMode mode);
    const Device& device_;
    ze_context_handle_t borrowed_context_{};
    UniqueZe<ze_context_handle_t, zeContextDestroy> context_;
    UniqueZe<ze_command_queue_handle_t, zeCommandQueueDestroy> queue_;
    List immediate_;
};

void copy(const List& list, const Buffer& dst, const Buffer& src);
void barrier(const List& list);
void close(const List& list);
Kernel create_kernel(const Module& module, const char* name);
template<class T>
void argument(const Kernel& kernel, uint32_t i, T value) {
    check(zeKernelSetArgumentValue(kernel.get(), i, sizeof(T), &value), "zeKernelSetArgumentValue");
}
template<class... T>
void arguments(const Kernel& kernel, T... values) {
    uint32_t index = 0;
    (argument(kernel, index++, values), ...);
}
void launch(const List& list, const Kernel& kernel, ze_group_count_t groups,
            ze_event_handle_t event = nullptr);

class Timestamp {
public:
    explicit Timestamp(const Runtime& runtime);
    ze_event_handle_t event() const { return event_.get(); }
    KernelTime measure(const Runtime& runtime, const List& list) const;
private:
    UniqueZe<ze_event_pool_handle_t, zeEventPoolDestroy> pool_;
    UniqueZe<ze_event_handle_t, zeEventDestroy> event_;
};
}
