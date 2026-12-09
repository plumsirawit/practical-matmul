#include "gemm/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <iomanip>
#include <sstream>

namespace gemm {
namespace {
std::atomic_bool queue_stuck = false;

std::string code_name(ze_result_t result) {
    switch (result) {
    case ZE_RESULT_NOT_READY: return "ZE_RESULT_NOT_READY";
    case ZE_RESULT_ERROR_DEVICE_LOST: return "ZE_RESULT_ERROR_DEVICE_LOST";
    case ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET: return "ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET";
    case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY";
    case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
    case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE: return "ZE_RESULT_ERROR_MODULE_BUILD_FAILURE";
    case ZE_RESULT_ERROR_INVALID_NATIVE_BINARY: return "ZE_RESULT_ERROR_INVALID_NATIVE_BINARY";
    case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
    case ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION: return "ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION";
    case ZE_RESULT_ERROR_UNINITIALIZED: return "ZE_RESULT_ERROR_UNINITIALIZED";
    case ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE: return "ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE";
    case ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS: return "ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS";
    default: return "0x" + hex(result);
    }
}

template<class T, class Query>
std::vector<T> enumerate(Query query, std::string_view name, T init = {}) {
    uint32_t count = 0;
    check(query(&count, nullptr), name);
    std::vector<T> out(count, init);
    if (count) check(query(&count, out.data()), name);
    out.resize(count);
    return out;
}

std::string uuid_string(std::span<const uint8_t> bytes) {
    std::ostringstream out;
    for (auto value : bytes) out << std::hex << std::setw(2) << std::setfill('0') << unsigned(value);
    return out.str();
}
std::string version(uint32_t value) {
    return std::to_string(ZE_MAJOR_VERSION(value)) + "." + std::to_string(ZE_MINOR_VERSION(value));
}

template<class Synchronize>
void wait_bounded(Synchronize synchronize, std::string_view operation) {
    const auto result = synchronize(5'000'000'000);
    if (result == ZE_RESULT_NOT_READY) {
        const auto drain = synchronize(1'000'000'000);
        if (drain != ZE_RESULT_SUCCESS && drain != ZE_RESULT_ERROR_DEVICE_LOST) {
            // An in-flight command still owns its resources.
            queue_stuck.store(true, std::memory_order_relaxed);
            throw ZeError(result, "Level Zero submission timed out and did not drain");
        }
    }
    check(result, operation);
}
}

ZeError::ZeError(ze_result_t result, std::string_view operation)
    : std::runtime_error(std::string(operation) + ": " + code_name(result)), code(result) {}
bool ZeError::fatal() const {
    return code == ZE_RESULT_NOT_READY || code == ZE_RESULT_ERROR_DEVICE_LOST ||
           code == ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET ||
           code == ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY || code == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
}

void check(ze_result_t result, std::string_view operation) {
    if (result != ZE_RESULT_SUCCESS) throw ZeError(result, operation);
}

bool can_release_gpu_handles() noexcept { return !queue_stuck.load(std::memory_order_relaxed); }

Device select_device(uint32_t device_id, std::string_view uuid) {
    const auto init = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (init == ZE_RESULT_ERROR_UNINITIALIZED || init == ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE)
        throw Unavailable("zeInit(GPU_ONLY): " + code_name(init) + "; check Intel driver and /dev/dri/renderD* access");
    check(init, "zeInit(GPU_ONLY)");
    std::vector<Device> matches;
    std::string seen;
    for (auto driver : enumerate<ze_driver_handle_t>(zeDriverGet, "zeDriverGet")) {
        for (auto handle : enumerate<ze_device_handle_t>(
                [driver](auto count, auto out) { return zeDeviceGet(driver, count, out); }, "zeDeviceGet")) {
            Device device{};
            device.driver = driver;
            device.handle = handle;
            device.properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            check(zeDeviceGetProperties(handle, &device.properties), "zeDeviceGetProperties");
            const auto& p = device.properties;
            seen += " " + std::string(p.name) + " [" + hex(p.vendorId) + ":" + hex(p.deviceId) + "]";
            if (p.type == ZE_DEVICE_TYPE_GPU && p.vendorId == 0x8086 && p.deviceId == device_id &&
                (uuid.empty() || device.uuid() == uuid))
                matches.push_back(device);
        }
    }
    if (matches.empty())
        throw Unavailable("no matching Intel GPU 8086:" + hex(device_id) + "; enumerated:" +
                          (seen.empty() ? " none; check /dev/dri/renderD* access" : seen));
    if (matches.size() > 1) {
        std::string ids;
        for (const auto& match : matches) ids += " " + match.uuid();
        throw std::runtime_error("multiple matching Intel GPUs; select --uuid from:" + ids);
    }
    Device device = matches.front();
    auto handle = device.handle;
    auto driver = device.driver;
    device.driver_properties.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    check(zeDriverGetProperties(driver, &device.driver_properties), "zeDriverGetProperties");
    check(zeDriverGetApiVersion(driver, &device.api), "zeDriverGetApiVersion");
    auto extensions = enumerate<ze_driver_extension_properties_t>(
        [driver](auto count, auto out) { return zeDriverGetExtensionProperties(driver, count, out); },
        "zeDriverGetExtensionProperties");
    ze_device_ip_version_ext_t ip{};
    ip.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
    const bool has_ip = std::ranges::any_of(extensions, [](const auto& extension) {
        return std::string_view(extension.name) == ZE_DEVICE_IP_VERSION_EXT_NAME;
    });
    device.kernel_group_limit_supported = std::ranges::any_of(extensions, [](const auto& extension) {
        return std::string_view(extension.name) == ZE_KERNEL_MAX_GROUP_SIZE_PROPERTIES_EXT_NAME;
    });
    const bool frequency_units = device.api >= ZE_API_VERSION_1_2;
    if (frequency_units) device.properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    if (has_ip) device.properties.pNext = &ip;
    check(zeDeviceGetProperties(handle, &device.properties), "zeDeviceGetProperties (timestamps/IP)");
    device.properties.pNext = nullptr;
    device.ip_version = ip.ipVersion;
    const auto resolution = device.properties.timerResolution;
    device.timer_hz = frequency_units ? static_cast<double>(resolution) : (resolution ? 1e9 / resolution : 0);
    device.compute.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
    device.module.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
    device.access.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES;
    check(zeDeviceGetComputeProperties(handle, &device.compute), "zeDeviceGetComputeProperties");
    check(zeDeviceGetModuleProperties(handle, &device.module), "zeDeviceGetModuleProperties");
    check(zeDeviceGetMemoryAccessProperties(handle, &device.access), "zeDeviceGetMemoryAccessProperties");
    ze_device_memory_properties_t memory{};
    memory.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
    device.memory = enumerate<ze_device_memory_properties_t>(
        [handle](auto count, auto out) { return zeDeviceGetMemoryProperties(handle, count, out); },
        "zeDeviceGetMemoryProperties", memory);
    ze_command_queue_group_properties_t queue{};
    queue.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    device.queues = enumerate<ze_command_queue_group_properties_t>(
        [handle](auto count, auto out) { return zeDeviceGetCommandQueueGroupProperties(handle, count, out); },
        "zeDeviceGetCommandQueueGroupProperties", queue);
    const auto compute_queue = std::ranges::find_if(device.queues, [](const auto& group) {
        return group.numQueues && (group.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);
    });
    if (compute_queue == device.queues.end()) throw std::runtime_error("GPU has no compute queue");
    device.queue_ordinal = static_cast<uint32_t>(compute_queue - device.queues.begin());
    return device;
}

std::string Device::uuid() const { return uuid_string(properties.uuid.id); }
std::string Device::identity() const {
    // The Intel driver UUID on this system varies between processes with the same driver version.
    return uuid() + ":" + std::to_string(ip_version) + ":" + std::to_string(driver_properties.driverVersion) +
           ":" + version(api) + ":" + uuid_string(module.nativeKernelSupported.id);
}

std::string Device::json() const {
    using json::object;
    using json::quote;
    using std::to_string;
    const auto& p = properties;
    const auto& c = compute;
    std::vector<std::string> subgroups, groups, heaps;
    for (uint32_t i = 0; i < c.numSubGroupSizes && i < ZE_SUBGROUPSIZE_COUNT; ++i)
        subgroups.push_back(to_string(c.subGroupSizes[i]));
    for (size_t i = 0; i < queues.size(); ++i)
        groups.push_back(object({{"ordinal", to_string(i)}, {"flags", to_string(queues[i].flags)},
            {"count", to_string(queues[i].numQueues)}, {"max_fill_pattern_bytes", to_string(queues[i].maxMemoryFillPatternSize)}}));
    for (const auto& heap : memory)
        heaps.push_back(object({{"name", quote(heap.name)}, {"total_bytes", to_string(heap.totalSize)},
            {"clock_mhz", to_string(heap.maxClockRate)}, {"bus_width_bits", to_string(heap.maxBusWidth)}, {"flags", to_string(heap.flags)}}));
    return object({
        {"name", quote(p.name)}, {"pci_id", quote(hex(p.vendorId) + ":" + hex(p.deviceId))},
        {"uuid", quote(uuid())}, {"driver_uuid", quote(uuid_string(driver_properties.uuid.id))},
        {"device_flags", to_string(p.flags)}, {"ip_version", to_string(ip_version)},
        {"integrated", json::boolean(p.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)},
        {"core_clock_mhz", to_string(p.coreClockRate)}, {"slices", to_string(p.numSlices)},
        {"subslices_per_slice", to_string(p.numSubslicesPerSlice)}, {"eus_per_subslice", to_string(p.numEUsPerSubslice)},
        {"threads_per_eu", to_string(p.numThreadsPerEU)}, {"eu_simd_width", to_string(p.physicalEUSimdWidth)},
        {"api", quote(version(api))}, {"driver_version", to_string(driver_properties.driverVersion)},
        {"native_kernel_uuid", quote(uuid_string(module.nativeKernelSupported.id))},
        {"spirv_version", quote(version(module.spirvVersionSupported))}, {"module_flags", to_string(module.flags)},
        {"fp16_flags", to_string(module.fp16flags)}, {"fp32_flags", to_string(module.fp32flags)},
        {"fp64_flags", to_string(module.fp64flags)}, {"max_kernel_argument_bytes", to_string(module.maxArgumentsSize)},
        {"max_allocation_bytes", to_string(p.maxMemAllocSize)}, {"memory_heaps", json::array(heaps)},
        {"memory_access", object({{"host", to_string(access.hostAllocCapabilities)},
            {"device", to_string(access.deviceAllocCapabilities)}, {"shared_single_device", to_string(access.sharedSingleDeviceAllocCapabilities)},
            {"shared_system", to_string(access.sharedSystemAllocCapabilities)}})},
        {"max_group_size", to_string(c.maxTotalGroupSize)},
        {"max_group_xyz", "[" + to_string(c.maxGroupSizeX) + "," + to_string(c.maxGroupSizeY) + "," + to_string(c.maxGroupSizeZ) + "]"},
        {"max_group_count_xyz", "[" + to_string(c.maxGroupCountX) + "," + to_string(c.maxGroupCountY) + "," + to_string(c.maxGroupCountZ) + "]"},
        {"local_memory_bytes", to_string(c.maxSharedLocalMemory)}, {"subgroup_sizes", json::array(subgroups)},
        {"compute_queue_ordinal", to_string(queue_ordinal)}, {"compute_queue_index", "0"},
        {"queue_groups", json::array(groups)}, {"timestamp_hz", json::number(timer_hz)},
        {"timestamp_valid_bits", to_string(p.timestampValidBits)},
        {"kernel_timestamp_valid_bits", to_string(p.kernelTimestampValidBits)}});
}


Buffer::Buffer(ze_context_handle_t context, const Device& device, size_t size, AllocationKind kind, size_t alignment)
    : context_(context), size_(size) {
    if (!size || size > device.properties.maxMemAllocSize)
        throw std::invalid_argument("buffer size exceeds Level Zero allocation limit");
    ze_host_mem_alloc_desc_t host{};
    host.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    ze_device_mem_alloc_desc_t local{};
    local.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    switch (kind) {
    case AllocationKind::host:
        check(zeMemAllocHost(context, &host, size, alignment, &ptr_), "zeMemAllocHost");
        break;
    case AllocationKind::device:
        check(zeMemAllocDevice(context, &local, size, alignment, device.handle, &ptr_), "zeMemAllocDevice");
        break;
    case AllocationKind::shared:
        if (!(device.access.sharedSingleDeviceAllocCapabilities & ZE_MEMORY_ACCESS_CAP_FLAG_RW))
            throw std::runtime_error("GPU does not report read/write access to shared allocations");
        check(zeMemAllocShared(context, &local, &host, size, alignment, device.handle, &ptr_), "zeMemAllocShared");
        break;
    }
    if (alignment > 64 && reinterpret_cast<uintptr_t>(ptr_) % alignment != 0) {
        check(zeMemFree(context_, ptr_), "zeMemFree(misaligned allocation)");
        throw std::runtime_error("Level Zero allocation did not meet the requested alignment");
    }
}

Buffer::~Buffer() {
    if (!can_release_gpu_handles()) return;
    const auto result = zeMemFree(context_, ptr_);
    if (result != ZE_RESULT_SUCCESS)
        std::fprintf(stderr, "zeMemFree returned 0x%x\n", static_cast<unsigned>(result));
}

Runtime::Runtime(const Device& device, SubmissionMode submission) : device_(device) {
    ze_context_desc_t context_desc{};
    context_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    check(zeContextCreate(device.driver, &context_desc, context_.put()), "zeContextCreate");
    create_submission(submission);
}

Runtime::Runtime(const Device& device, ze_context_handle_t borrowed_context)
    : device_(device), borrowed_context_(borrowed_context) {
    if (!borrowed_context_) throw std::invalid_argument("borrowed Level Zero context is null");
    create_submission(SubmissionMode::queued);
}

void Runtime::create_submission(SubmissionMode submission) {
    ze_command_queue_desc_t queue_desc{};
    queue_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    queue_desc.ordinal = device_.queue_ordinal;
    queue_desc.index = 0;
    queue_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    queue_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (submission == SubmissionMode::immediate) {
#ifdef GEMM_HAS_IMMEDIATE_SUBMIT
        if (device_.api < ZE_MAKE_VERSION(1, 16))
            throw Unavailable("immediate append of closed command lists requires Level Zero 1.16");
        check(zeCommandListCreateImmediate(context(), device_.handle, &queue_desc, immediate_.put()),
              "zeCommandListCreateImmediate");
        return;
#else
        throw Unavailable("the installed Level Zero headers and loader lack immediate command list append support");
#endif
    }
    check(zeCommandQueueCreate(context(), device_.handle, &queue_desc, queue_.put()), "zeCommandQueueCreate");
}

Buffer Runtime::allocate(size_t size, AllocationKind kind) const { return Buffer(context(), device_, size, kind); }

List Runtime::list(ze_command_list_flags_t flags) const {
    List result;
    ze_command_list_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.flags = flags;
    desc.commandQueueGroupOrdinal = device_.queue_ordinal;
    check(zeCommandListCreate(context(), device_.handle, &desc, result.put()), "zeCommandListCreate");
    return result;
}

List Runtime::immediate_list() const {
#ifdef GEMM_HAS_IMMEDIATE_SUBMIT
    ze_command_queue_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    desc.ordinal = device_.queue_ordinal;
    desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    List result;
    check(zeCommandListCreateImmediate(context(), device_.handle, &desc, result.put()),
          "zeCommandListCreateImmediate");
    return result;
#else
    throw Unavailable("the installed Level Zero loader lacks the immediate-list synchronization API");
#endif
}

void Runtime::wait_immediate(const List& list) const {
#ifdef GEMM_HAS_IMMEDIATE_SUBMIT
    wait_bounded([&](uint64_t timeout) { return zeCommandListHostSynchronize(list.get(), timeout); },
                 "zeCommandListHostSynchronize");
#else
    (void)list;
    throw Unavailable("the installed Level Zero loader lacks the immediate-list synchronization API");
#endif
}

void Runtime::submit(const List& list) const {
    check_cancelled();
    auto handle = list.get();
#ifdef GEMM_HAS_IMMEDIATE_SUBMIT
    if (immediate_.get()) {
        check(zeCommandListImmediateAppendCommandListsWithParameters(immediate_.get(), 1, &handle, nullptr, nullptr, 0, nullptr),
              "zeCommandListImmediateAppendCommandListsWithParameters");
        wait_immediate(immediate_);
        return;
    }
#endif
    check(zeCommandQueueExecuteCommandLists(queue_.get(), 1, &handle, nullptr), "zeCommandQueueExecuteCommandLists");
    wait_bounded([this](uint64_t timeout) { return zeCommandQueueSynchronize(queue_.get(), timeout); },
                 "zeCommandQueueSynchronize");
}

Module Runtime::module(std::string_view binary, std::string& build_log, ze_module_format_t format) const {
    Module result;
    UniqueZe<ze_module_build_log_handle_t, zeModuleBuildLogDestroy> log;
    ze_module_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    desc.format = format;
    desc.inputSize = binary.size();
    desc.pInputModule = reinterpret_cast<const uint8_t*>(binary.data());
    const auto status = zeModuleCreate(context(), device_.handle, &desc, result.put(), log.put());
    if (log.get()) {
        size_t size = 0;
        auto log_status = zeModuleBuildLogGetString(log.get(), &size, nullptr);
        if (log_status == ZE_RESULT_SUCCESS && size) {
            build_log.resize(size);
            log_status = zeModuleBuildLogGetString(log.get(), &size, build_log.data());
            if (log_status == ZE_RESULT_SUCCESS && !build_log.empty() && build_log.back() == '\0')
                build_log.pop_back();
        }
        if (log_status != ZE_RESULT_SUCCESS) build_log = "zeModuleBuildLogGetString: " + code_name(log_status);
    }
    check(status, build_log.empty() ? "zeModuleCreate" : "zeModuleCreate: " + build_log);
    return result;
}

void copy(const List& list, const Buffer& dst, const Buffer& src) {
    if (dst.size() != src.size()) throw std::invalid_argument("copy sizes differ");
    check(zeCommandListAppendMemoryCopy(list.get(), dst.data(), src.data(), dst.size(), nullptr, 0, nullptr),
          "zeCommandListAppendMemoryCopy");
}

void barrier(const List& list) {
    check(zeCommandListAppendBarrier(list.get(), nullptr, 0, nullptr), "zeCommandListAppendBarrier");
}
void close(const List& list) { check(zeCommandListClose(list.get()), "zeCommandListClose"); }

Kernel create_kernel(const Module& module, const char* name) {
    Kernel result;
    ze_kernel_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    desc.pKernelName = name;
    check(zeKernelCreate(module.get(), &desc, result.put()), "zeKernelCreate");
    return result;
}

void launch(const List& list, const Kernel& kernel, ze_group_count_t groups, ze_event_handle_t event) {
    check(zeCommandListAppendLaunchKernel(list.get(), kernel.get(), &groups, event, 0, nullptr),
          "zeCommandListAppendLaunchKernel");
}

Timestamp::Timestamp(const Runtime& runtime) {
    const auto& device = runtime.device();
    if (!device.timer_hz || !device.properties.kernelTimestampValidBits)
        throw std::runtime_error("kernel timestamps unavailable");
    ze_event_pool_desc_t pool{};
    pool.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pool.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pool.count = 1;
    auto handle = device.handle;
    check(zeEventPoolCreate(runtime.context(), &pool, 1, &handle, pool_.put()), "zeEventPoolCreate(timestamp)");
    ze_event_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    check(zeEventCreate(pool_.get(), &desc, event_.put()), "zeEventCreate(timestamp)");
}

KernelTime Timestamp::measure(const Runtime& runtime, const List& list) const {
    check(zeEventHostReset(event()), "zeEventHostReset");
    const auto start = Clock::now();
    runtime.submit(list);
    const double host = elapsed_ns(start);
    ze_kernel_timestamp_result_t stamps{};
    check(zeEventQueryKernelTimestamp(event(), &stamps), "zeEventQueryKernelTimestamp");
    const auto bits = runtime.device().properties.kernelTimestampValidBits;
    const auto hz = runtime.device().timer_hz;
    return {host, timestamp_ns(stamps.global.kernelStart, stamps.global.kernelEnd, bits, hz),
                  timestamp_ns(stamps.context.kernelStart, stamps.context.kernelEnd, bits, hz)};
}
}
