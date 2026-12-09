#pragma once

#include "gemm/compiler.hpp"
#include "gemm/reference.hpp"
#include "gemm/runtime.hpp"

namespace gemm {
struct Candidate {
    uint32_t group_x = 16, group_y = 8;
    uint32_t tile = 0;
    uint32_t unroll = 1;
    bool operator==(const Candidate&) const = default;
    std::string_view algorithm() const;
    std::string json() const;
    size_t slm() const;
    static Candidate tiled(uint32_t tile, uint32_t unroll);
};

class Workspace {
public:
    Workspace(const Runtime& runtime, const Sizes& sizes);
    void stage(std::span<const float> a, std::span<const float> b) const;
    void upload(bool poison = false) const;
    void download() const;
    std::span<const float> output() const;
    void set_arguments(const Kernel& kernel) const;
private:
    const Runtime& runtime_;
    Buffer a_, b_, c_, host_a_, host_b_, host_c_;
    List upload_, poison_, download_;
};

struct BuildMetrics {
    Build build;
    double module_ns{}, setup_ns{};
    std::string module_log;
    uint32_t local_bytes{}, private_bytes{}, spill_bytes{}, kernel_group_limit{};
};

class ExecutionPlan {
public:
    ExecutionPlan(const Runtime& runtime, const Workspace& workspace, const Compiler& compiler,
                  Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics);
    double resident() const;
    double end_to_end() const;
    std::vector<KernelTime> profile(size_t repeats) const;
private:
    const Runtime& runtime_;
    const Workspace& workspace_;
    ze_group_count_t groups_{};
    Module module_;
    Kernel kernel_;
    List dispatch_;
};
}
