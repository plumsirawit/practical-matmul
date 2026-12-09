#pragma once

#include "gemm/compiler.hpp"
#include "gemm/reference.hpp"
#include "gemm/runtime.hpp"

#include <optional>

namespace gemm {
enum class RegisterKernel : uint32_t { none, blocked, subgroup, block_io, block_io_store, block_advanced, split_k };

enum class OperandSchedule : uint32_t { serial, prefetch, prefetch_two, pipeline };
std::string_view name(OperandSchedule schedule);
OperandSchedule parse_schedule(std::string_view value);

struct Candidate {
    uint32_t group_x = 16, group_y = 8;
    uint32_t tile = 0;
    uint32_t unroll = 1;
    RegisterKernel registers = RegisterKernel::none;
    uint32_t rows_per_item = 1, cols_per_item = 1;
    OperandSchedule schedule = OperandSchedule::serial;
    uint32_t grf = 0;
    bool operator==(const Candidate&) const = default;
    std::string_view algorithm() const;
    std::string json() const;
    size_t slm() const;
    bool uses_block_io() const {
        return registers == RegisterKernel::block_io || registers == RegisterKernel::block_io_store ||
               registers == RegisterKernel::block_advanced;
    }
    uint32_t output_rows() const { return registers == RegisterKernel::split_k ? 1 : group_y * rows_per_item; }
    uint32_t output_columns() const { return group_x * cols_per_item; }
    void validate() const;
    static Candidate register_tile(RegisterKernel kernel, uint32_t group_x, uint32_t group_y,
                                   uint32_t tile, uint32_t rows, uint32_t columns, uint32_t unroll);
    static Candidate split_k(uint32_t partitions, uint32_t columns);
    static Candidate advanced_tile(uint32_t group_y, uint32_t tile, uint32_t rows, uint32_t columns,
                                   OperandSchedule schedule, uint32_t grf = 0);
    static Candidate tiled(uint32_t tile, uint32_t unroll);
};

class Workspace {
public:
    Workspace(const Runtime& runtime, const Sizes& sizes, bool shared = false);
    void stage(std::span<const float> a, std::span<const float> b) const;
    void upload(bool poison = false) const;
    void download() const;
    std::span<const float> output() const;
    void set_arguments(const Kernel& kernel) const;
    bool shared() const { return !staging_; }
private:
    struct Staging {
        Staging(const Runtime& runtime, const Buffer& device_a, const Buffer& device_b, const Buffer& device_c);
        Buffer a, b, c;
        List upload, poison, download;
    };
    const Runtime& runtime_;
    Buffer a_, b_, c_;
    std::optional<Staging> staging_;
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
    void execute() const;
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
