#pragma once

#include "gemm/runtime.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <iostream>
#include <optional>

namespace gemm::baselines {

inline std::optional<sycl::device> find_sycl_device(const Device& raw) {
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
}
