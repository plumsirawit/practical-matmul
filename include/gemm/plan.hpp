#pragma once

#include "gemm/compiler.hpp"
#include "gemm/reference.hpp"
#include "gemm/runtime.hpp"

#include <optional>

namespace gemm {
enum class RegisterKernel : uint32_t { none, blocked, subgroup, block_io, block_io_store, block_advanced, split_k };

enum class OperandSchedule : uint32_t { serial, prefetch, prefetch_two, pipeline };
enum class PlanKind : uint32_t { classical, strassen, strassen_batched, strassen_grouped, winograd,
                                 strassen_fused, strassen_local, strassen_vector, strassen_hybrid,
                                 strassen_local_packed, pass_middle2, pass_middle4, split_coeff2, split_coeff4,
                                 pass_middle2_local, split_coeff2_local, strassen_panel, strassen_panel_batch,
                                 strassen_panel_grid, winograd_panel_batch, strassen_panel_block_io,
                                 packed_fp32, xmx_bf16x6, packed_b_fp32, xmx_fp16x3, xmx_fp16x3_guarded,
                                 xmx_fp16x3_tileguard, xmx_fp16x3_tileguard_io };
std::string_view name(OperandSchedule schedule);
std::optional<PlanKind> algebraic_plan(std::string_view name);
OperandSchedule parse_schedule(std::string_view value);

struct Candidate {
    uint32_t group_x = 16, group_y = 8;
    uint32_t tile = 0;
    uint32_t unroll = 1;
    RegisterKernel registers = RegisterKernel::none;
    uint32_t rows_per_item = 1, cols_per_item = 1;
    OperandSchedule schedule = OperandSchedule::serial;
    uint32_t grf = 0;
    PlanKind kind = PlanKind::classical;
    uint32_t row_group = 0;
    uint32_t panel_rows = 0;
    uint32_t panel_cols = 0;
    uint32_t plane_pad_lines = 0;
    uint32_t pitch_pad_lines = 0;
    uint32_t scratch_alignment = 0;
    bool operator==(const Candidate&) const = default;
    std::string_view algorithm() const;
    std::string json() const;
    size_t slm() const;
    size_t scratch_bytes(Shape shape) const;
    size_t products_per_batch() const;
    uint32_t coefficient_points() const;
    Shape subproblem(Shape shape) const;
    Candidate leaf() const;
    bool decomposed() const { return kind != PlanKind::classical; }
    bool fused_input() const { return kind == PlanKind::strassen_fused || kind == PlanKind::strassen_local; }
    bool hybrid_input() const { return kind == PlanKind::strassen_hybrid || kind == PlanKind::strassen_local_packed; }
    bool combined_products() const { return fused_input() || hybrid_input(); }
    bool local_output() const { return kind == PlanKind::strassen_local || kind == PlanKind::strassen_local_packed; }
    bool local_coefficients() const { return kind == PlanKind::pass_middle2_local || kind == PlanKind::split_coeff2_local; }
    bool product_panels() const {
        return kind == PlanKind::strassen_panel || kind == PlanKind::strassen_panel_batch ||
               kind == PlanKind::strassen_panel_grid || kind == PlanKind::winograd_panel_batch ||
               kind == PlanKind::strassen_panel_block_io;
    }
    bool tile_guard_xmx() const {
        return kind == PlanKind::xmx_fp16x3_tileguard || kind == PlanKind::xmx_fp16x3_tileguard_io;
    }
    bool guarded_xmx() const { return kind == PlanKind::xmx_fp16x3_guarded || tile_guard_xmx(); }
    bool xmx_gemm() const { return kind == PlanKind::xmx_bf16x6 || kind == PlanKind::xmx_fp16x3 || guarded_xmx(); }
    bool packed_gemm() const { return kind == PlanKind::packed_fp32 || kind == PlanKind::packed_b_fp32 || xmx_gemm(); }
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
                                   OperandSchedule schedule, uint32_t grf = 0, uint32_t row_group = 0);
    static Candidate tiled(uint32_t tile, uint32_t unroll);
};

class Workspace {
public:
    Workspace(const Runtime& runtime, const Sizes& sizes, bool shared = false);
    void stage(std::span<const float> a, std::span<const float> b) const;
    void upload(bool poison = false) const;
    void download() const;
    void append_upload(const List& list) const;
    void append_download(const List& list) const;
    void poison_output() const;
    void invalidate_staged_inputs() const;
    std::span<const float> output() const;
    void set_arguments(const Kernel& kernel) const;
    void* device_a() const { return a_.data(); }
    void* device_b() const { return b_.data(); }
    void* device_c() const { return c_.data(); }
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
    Build transforms;
    double module_ns{}, transforms_module_ns{}, setup_ns{};
    std::string module_log, transforms_module_log, plan_key, source_leaf_key;
    uint32_t local_bytes{}, private_bytes{}, spill_bytes{}, kernel_group_limit{};
    size_t scratch_bytes{}, dispatch_count{}, barrier_count{};
    std::string_view key() const { return plan_key.empty() ? build.key : plan_key; }
    std::string_view leaf_key() const { return source_leaf_key.empty() ? build.key : source_leaf_key; }
    double offline_ns() const { return build.offline_ns + transforms.offline_ns; }
    bool cache_hit() const { return build.cache_hit && (transforms.key.empty() || transforms.cache_hit); }
};

struct PlanTime {
    double host_ns, span_ns, transform_ns, products_ns, recombine_ns;
};

struct DeviceMatrices {
    const float* a;
    const float* b;
    float* c;
};

class ExecutionPlan {
public:
    ExecutionPlan(const Runtime& runtime, const Workspace& workspace, const Compiler& compiler,
                  Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics, size_t scratch_limit = 0);
    ExecutionPlan(const Runtime& runtime, const Compiler& compiler, Shape shape, Candidate candidate,
                  Deadline deadline, BuildMetrics& metrics, size_t scratch_limit);
    void execute() const;
    // The caller owns the matrices and serializes calls. Their device work must already be complete.
    void execute(DeviceMatrices matrices);
    // Appends the guarded product and its barriers to a caller-owned open list.
    // Reuse requires a completed tile-guard pack of the same unchanged B.
    void append(const List& list, DeviceMatrices matrices, bool reuse_right = false) const;
    Shape shape() const { return shape_; }
    double resident() const;
    double end_to_end() const;
    void prepare_fused_transfers();
    double fused_end_to_end() const;
    std::vector<KernelTime> profile(size_t repeats) const;
    std::vector<PlanTime> profile_plan(size_t repeats) const;
private:
    ExecutionPlan(const Runtime& runtime, const Workspace* workspace, const Compiler& compiler,
                  Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics, size_t scratch_limit);
    void record_dispatches(const List& list, bool reuse_right = false) const;
    void bind_guarded_matrices(DeviceMatrices matrices) const;
    enum class Phase { transform, product, recombine };
    struct Dispatch {
        Kernel kernel;
        ze_group_count_t groups;
        Phase phase;
        bool fence = true;
    };
    void add_strassen(const Compiler& compiler, Shape full, Shape half, Candidate candidate, Deadline deadline,
                      BuildMetrics& metrics, const std::string& entry, ze_group_count_t groups,
                      Kernel first_product);
    void add_coefficient_plan(const Compiler& compiler, Shape full, Shape leaf, Candidate candidate, Deadline deadline,
                              BuildMetrics& metrics, const std::string& entry, ze_group_count_t groups,
                              Kernel first_product);
    void add_product_panels(const Compiler& compiler, Shape full, Shape panel, Candidate candidate, Deadline deadline,
                            BuildMetrics& metrics, const std::string& entry, ze_group_count_t groups,
                            Kernel first_product);
    void add_packed_gemm(const Compiler& compiler, Shape full, Shape leaf, Candidate candidate, Deadline deadline,
                         BuildMetrics& metrics, ze_group_count_t groups, Kernel product);
    void load_transforms(const Compiler& compiler, std::string_view source, std::string_view specialization,
                         std::string_view flags, Candidate candidate, Deadline deadline, BuildMetrics& metrics);

    const Runtime& runtime_;
    const Workspace* workspace_;
    const Shape shape_;
    std::optional<Buffer> scratch_;
    Module module_, transform_module_;
    std::vector<Dispatch> dispatches_;
    List dispatch_, fused_transfers_;
    uint32_t packed_left_groups_{};
    bool relaxed_{};
};
}
