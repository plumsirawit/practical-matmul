#include "gemm/plan.hpp"
#include "gemm/algebra.hpp"
#include "gemm/polynomial.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace gemm {
namespace {
constexpr std::array algorithms{
    std::pair{PlanKind::strassen, std::string_view("strassen")},
    std::pair{PlanKind::strassen_batched, std::string_view("strassen_batched")},
    std::pair{PlanKind::strassen_grouped, std::string_view("strassen_grouped")},
    std::pair{PlanKind::winograd, std::string_view("winograd")},
    std::pair{PlanKind::strassen_fused, std::string_view("strassen_fused")},
    std::pair{PlanKind::strassen_local, std::string_view("strassen_local")},
    std::pair{PlanKind::strassen_vector, std::string_view("strassen_vector")},
    std::pair{PlanKind::strassen_hybrid, std::string_view("strassen_hybrid")},
    std::pair{PlanKind::strassen_local_packed, std::string_view("strassen_local_packed")},
    std::pair{PlanKind::pass_middle2, std::string_view("pass_middle2")},
    std::pair{PlanKind::pass_middle4, std::string_view("pass_middle4")},
    std::pair{PlanKind::split_coeff2, std::string_view("split_coeff2")},
    std::pair{PlanKind::split_coeff4, std::string_view("split_coeff4")},
    std::pair{PlanKind::pass_middle2_local, std::string_view("pass_middle2_local")},
    std::pair{PlanKind::split_coeff2_local, std::string_view("split_coeff2_local")},
    std::pair{PlanKind::strassen_panel, std::string_view("strassen_panel")},
    std::pair{PlanKind::strassen_panel_batch, std::string_view("strassen_panel_batch")},
    std::pair{PlanKind::strassen_panel_grid, std::string_view("strassen_panel_grid")},
    std::pair{PlanKind::winograd_panel_batch, std::string_view("winograd_panel_batch")},
    std::pair{PlanKind::strassen_panel_block_io, std::string_view("strassen_panel_block_io")},
    std::pair{PlanKind::packed_fp32, std::string_view("packed_fp32")},
    std::pair{PlanKind::xmx_bf16x6, std::string_view("xmx_bf16x6")},
    std::pair{PlanKind::packed_b_fp32, std::string_view("packed_b_fp32")},
    std::pair{PlanKind::xmx_fp16x3, std::string_view("xmx_fp16x3")},
    std::pair{PlanKind::xmx_fp16x3_guarded, std::string_view("xmx_fp16x3_guarded")},
    std::pair{PlanKind::xmx_fp16x3_tileguard, std::string_view("xmx_fp16x3_tileguard")},
    std::pair{PlanKind::xmx_fp16x3_tileguard_io, std::string_view("xmx_fp16x3_tileguard_io")}
};

size_t block_stride(uint32_t rows, uint32_t columns) {
    return add(multiply(rows, columns), 15) & ~size_t{15};
}

struct BlockStrides {
    explicit BlockStrides(Shape half)
        : a(block_stride(half.n, half.m)), b(block_stride(half.m, half.p)),
          c(block_stride(half.n, half.p)) {}
    size_t a, b, c;
};

BlockStrides panel_strides(Shape full, Shape panel, Candidate candidate) {
    BlockStrides stride(panel);
    if (candidate.kind == PlanKind::strassen_panel_grid)
        stride.a = block_stride(ceil_div(full.n / 2, panel.n) * panel.n, panel.m);
    const size_t padding = multiply(candidate.plane_pad_lines, 64 / sizeof(float));
    stride.a = add(stride.a, padding);
    stride.b = add(stride.b, padding);
    stride.c = add(stride.c, padding);
    return stride;
}

struct PackedGemmLayout {
    uint32_t rows, pitch_a, pitch_b;
    size_t plane_a, plane_b, planes;
    PackedGemmLayout(Shape leaf, Candidate candidate) {
        const bool xmx = candidate.xmx_gemm();
        const bool pack_a = candidate.kind != PlanKind::packed_b_fp32;
        rows = xmx ? ceil_div(leaf.n, 16) * 16 : leaf.n;
        pitch_a = xmx || !pack_a ? leaf.m : leaf.m + 16 * candidate.pitch_pad_lines;
        pitch_b = leaf.p + 16 * candidate.pitch_pad_lines;
        plane_a = pack_a ? multiply(rows, pitch_a) / (xmx ? 2 : 1) : 0;
        plane_b = multiply(leaf.m, pitch_b) / (xmx ? 2 : 1);
        planes = xmx ? (candidate.kind == PlanKind::xmx_bf16x6 ? 3 : 2) : 1;
    }
    size_t bytes() const { return multiply(multiply(add(plane_a, plane_b), planes), sizeof(uint32_t)); }
};

uint32_t guard_blocks(Shape leaf, PackedGemmLayout layout) {
    return layout.rows / 8 + leaf.p / 16;
}

std::string packed_defines(Shape full, Shape leaf, Candidate candidate) {
    const PackedGemmLayout layout(leaf, candidate);
    const auto flag = [](std::string_view key, auto value, std::string_view suffix) {
        return " -D" + std::string(key) + "=" + std::to_string(value) + std::string(suffix);
    };
    return flag("FULL_N", full.n, "U") + flag("FULL_M", full.m, "U") + flag("FULL_P", full.p, "U") +
           flag("PACK_M", leaf.m, "U") + flag("PACK_P", leaf.p, "U") + flag("PACK_N", layout.rows, "U") +
           flag("PITCH_A", layout.pitch_a, "U") + flag("PITCH_B", layout.pitch_b, "U") +
           flag("PLANE_A", layout.plane_a, "UL") + flag("PLANE_B", layout.plane_b, "UL") +
           flag("PLANES", layout.planes, "U");
}

std::string lower_pair(std::string_view name, const std::array<std::array<int, 4>, 7>& coefficients) {
    std::string source = "__constant uchar4 " + std::string(name) + "[7] = {\n";
    unsigned packed_slot = 0;
    for (const auto& row : coefficients) {
        const auto first = std::ranges::find(row, 1);
        auto second = row.begin();
        while (second != row.end() && (second == first || !*second)) ++second;
        if (first == row.end() || std::ranges::any_of(row, [](int c) { return c < -1 || c > 1; }) ||
            std::count_if(row.begin(), row.end(), [](int c) { return c != 0; }) > 2)
            throw std::logic_error("fused block load requires one positive and at most one signed term");
        source += "    (uchar4)(" + std::to_string(first - row.begin()) + ", " +
                  std::to_string(second - row.begin()) + ", " +
                  std::to_string(second != row.end() && *second < 0) + ", " +
                  std::to_string(second != row.end() ? packed_slot++ : 7U) + "),\n";
    }
    if (packed_slot != 5) throw std::logic_error("unexpected number of packed Strassen operands");
    return source + "};\n";
}
}

std::optional<PlanKind> algebraic_plan(std::string_view name) {
    for (const auto& [kind, label] : algorithms)
        if (label == name) return kind;
    return std::nullopt;
}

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
    for (const auto& [plan, label] : algorithms)
        if (kind == plan) return label;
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
    if (packed_gemm()) {
        const auto base = json::object({{"algorithm", json::quote(algorithm())}, {"leaf", leaf().json()},
                                        {"pitch_pad_lines", to_string(pitch_pad_lines)}});
        if (!scratch_alignment) return base;
        return base.substr(0, base.size() - 1) + ",\"scratch_alignment\":" + to_string(scratch_alignment) + "}";
    }
    if (product_panels()) {
        auto description = json::object({{"algorithm", json::quote(algorithm())}, {"leaf", leaf().json()},
            {"products_per_batch", to_string(products_per_batch())}, {"panel_rows", to_string(panel_rows)}});
        if (kind == PlanKind::strassen_panel_grid) {
            description.pop_back();
            description += ",\"panel_cols\":" + to_string(panel_cols) + "}";
        }
        if (plane_pad_lines) {
            description.pop_back();
            description += ",\"plane_pad_lines\":" + to_string(plane_pad_lines) + "}";
        }
        return description;
    }
    if (decomposed())
        return json::object({{"algorithm", json::quote(algorithm())}, {"leaf", leaf().json()},
            {"products_per_batch", to_string(products_per_batch())}});
    if (registers == RegisterKernel::block_advanced) {
        auto description = json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
            {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)},
            {"rows_per_item", to_string(rows_per_item)}, {"cols_per_item", to_string(cols_per_item)},
            {"operand_schedule", json::quote(name(schedule))}, {"requested_grf", to_string(grf)}});
        if (row_group) {
            description.pop_back();
            description += ",\"row_group\":" + to_string(row_group) + "}";
        }
        return description;
    }
    if (registers != RegisterKernel::none)
        return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
            {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)},
            {"rows_per_item", to_string(rows_per_item)}, {"cols_per_item", to_string(cols_per_item)}});
    return json::object({{"algorithm", json::quote(algorithm())}, {"group_x", to_string(group_x)},
        {"group_y", to_string(group_y)}, {"tile", to_string(tile)}, {"unroll", to_string(unroll)}});
}

Shape Candidate::subproblem(Shape shape) const {
    if (!decomposed()) return shape;
    if (!shape.n || !shape.m || !shape.p) throw std::invalid_argument("matrix dimensions must be positive");
    if (packed_gemm()) {
        if (shape.n < 4 || shape.n > (1U << 24) || std::max(shape.m, shape.p) > (1U << 22) - 128)
            throw std::invalid_argument("packed GEMM exceeds its Intel 2D surface bounds");
        if (kind == PlanKind::packed_b_fp32 && shape.m % 16)
            throw std::invalid_argument("B-only packing requires an aligned K divisible by 16");
        return {shape.n, ceil_div(shape.m, 16) * 16, ceil_div(shape.p, 16) * 16};
    }
    if (const auto points = coefficient_points()) {
        if (local_coefficients() &&
            (shape.m % 32 || shape.p % 16 || shape.m > (1U << 22) - 15))
            throw std::invalid_argument("local split requires M divisible by 32, P divisible by 16, and a supported full row pitch");
        const auto k = ceil_div(shape.m, points);
        // For the exact small-integer test, a signed sum has magnitude <= 2*points.
        const uint64_t worst = uint64_t{4} * points * points * points * k;
        if (worst > (uint64_t{1} << 24))
            throw std::invalid_argument("reduction is too long for the exact FP32 coefficient reference");
        return {shape.n, k, shape.p};
    }
    if (product_panels()) {
        if (shape.n % 2 || shape.m % 2 || shape.p % 2)
            throw std::invalid_argument("panel algorithms require even N, M and P");
        if (panel_rows > shape.n / 2)
            throw std::invalid_argument("panel rows must fit within one output quadrant");
        if (kind == PlanKind::strassen_panel_grid && (panel_cols > shape.p / 2 || shape.m % 32))
            throw std::invalid_argument("grid panels must fit within one output quadrant and require M divisible by 32");
        if (kind == PlanKind::strassen_panel_block_io &&
            (shape.m % 32 || shape.p % 32 || std::max(shape.m, shape.p) > (1U << 22) - 15))
            throw std::invalid_argument("2D block transforms require M and P divisible by 32 and supported row pitches");
    } else if (kind != PlanKind::winograd) {
        if (combined_products()) {
            if (shape.n % 2 || shape.m % 8 || shape.p % 8)
                throw std::invalid_argument("fused Strassen requires N divisible by 2 and M and P divisible by 8");
        } else if (shape.n != shape.m || shape.n != shape.p || shape.n % 2) {
            throw std::invalid_argument("one-level Strassen requires a positive even square order");
        }
    }
    const Shape half{ceil_div(shape.n, 2), ceil_div(shape.m, 2), ceil_div(shape.p, 2)};
    // Bound all exact integer intermediates for inputs in [-2,2].
    const auto bound = kind == PlanKind::winograd || kind == PlanKind::winograd_panel_batch ? 256U : 64U;
    if (uint64_t{bound} * half.m > (uint64_t{1} << 24))
        throw std::invalid_argument("reduction is too long for the exact FP32 algebraic reference");
    return {product_panels() && panel_rows ? panel_rows : half.n, half.m,
            kind == PlanKind::strassen_panel_grid && panel_cols ? panel_cols : half.p};
}

uint32_t Candidate::coefficient_points() const {
    if (local_coefficients() || kind == PlanKind::pass_middle2 || kind == PlanKind::split_coeff2) return 2;
    if (kind == PlanKind::pass_middle4 || kind == PlanKind::split_coeff4) return 4;
    return 0;
}

Candidate Candidate::leaf() const {
    auto result = *this;
    result.kind = PlanKind::classical;
    result.panel_rows = 0;
    result.panel_cols = 0;
    result.plane_pad_lines = 0;
    result.pitch_pad_lines = 0;
    result.scratch_alignment = 0;
    return result;
}

size_t Candidate::products_per_batch() const {
    switch (kind) {
    case PlanKind::classical: return 0;
    case PlanKind::packed_fp32:
    case PlanKind::packed_b_fp32:
    case PlanKind::xmx_fp16x3:
    case PlanKind::xmx_fp16x3_guarded:
    case PlanKind::xmx_fp16x3_tileguard:
    case PlanKind::xmx_fp16x3_tileguard_io:
    case PlanKind::xmx_bf16x6: return 1;
    case PlanKind::strassen_batched: return 4;
    case PlanKind::pass_middle2:
    case PlanKind::pass_middle4:
    case PlanKind::split_coeff2:
    case PlanKind::pass_middle2_local:
    case PlanKind::split_coeff2_local:
    case PlanKind::split_coeff4: return coefficient_points();
    case PlanKind::strassen:
    case PlanKind::strassen_grouped:
    case PlanKind::winograd:
    case PlanKind::strassen_vector:
    case PlanKind::strassen_hybrid:
    case PlanKind::strassen_local_packed:
    case PlanKind::strassen_panel:
    case PlanKind::strassen_panel_batch:
    case PlanKind::strassen_panel_grid:
    case PlanKind::winograd_panel_batch:
    case PlanKind::strassen_panel_block_io:
    case PlanKind::strassen_fused:
    case PlanKind::strassen_local: return 7;
    }
    throw std::invalid_argument("invalid plan kind");
}

size_t Candidate::scratch_bytes(Shape shape) const {
    if (!decomposed()) return 0;
    const auto leaf_shape = subproblem(shape);
    if (packed_gemm()) {
        const PackedGemmLayout layout(leaf_shape, *this);
        const size_t flags = tile_guard_xmx() ? guard_blocks(leaf_shape, layout) : guarded_xmx();
        return add(layout.bytes(), multiply(flags, sizeof(uint32_t)));
    }
    if (local_coefficients()) return 0;
    const auto stride = panel_strides(shape, leaf_shape, *this);
    if (const auto points = coefficient_points())
        return multiply(multiply(add(add(stride.a, stride.b), stride.c), points), sizeof(float));
    const size_t packed = hybrid_input() ? 5 : fused_input() ? 0 : products_per_batch();
    const auto operands = multiply(add(stride.a, stride.b), packed);
    return multiply(add(operands, local_output() ? 0 : multiply(stride.c, 7)), sizeof(float));
}

size_t Candidate::slm() const {
    if (local_coefficients())
        return multiply(multiply(output_rows(), output_columns()), sizeof(float));
    if (local_output())
        return multiply(7 * output_rows(), multiply(output_columns(), sizeof(float)));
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
                                    OperandSchedule schedule, uint32_t grf, uint32_t row_group) {
    Candidate result{16, y, k, k, RegisterKernel::block_advanced, rows, columns, schedule, grf};
    result.row_group = row_group;
    result.validate();
    return result;
}

void Candidate::validate() const {
    if (scratch_alignment && (!packed_gemm() || (scratch_alignment != 4096 && scratch_alignment != 2097152)))
        throw std::invalid_argument("scratch alignment requires packed GEMM and 4096 or 2097152 bytes");
    if (pitch_pad_lines && (!packed_gemm() || pitch_pad_lines > 4))
        throw std::invalid_argument("pitch padding requires a packed GEMM plan and at most four 64-byte lines");
    if (panel_rows && !product_panels())
        throw std::invalid_argument("panel rows require a panel algorithm");
    if (panel_cols && kind != PlanKind::strassen_panel_grid)
        throw std::invalid_argument("panel columns require a grid Strassen plan");
    if (plane_pad_lines && !product_panels())
        throw std::invalid_argument("plane padding requires a panel algorithm");
    if (row_group && (combined_products() || registers != RegisterKernel::block_advanced ||
        (row_group != 2 && row_group != 4 && row_group != 8 && row_group != 16)))
        throw std::invalid_argument("row grouping requires an advanced kernel with a 2D product grid and a band of 2, 4, 8 or 16");
    if (decomposed()) {
        static_cast<void>(products_per_batch());
        if (combined_products() && registers != RegisterKernel::block_advanced)
            throw std::invalid_argument("combined Strassen products require a block_advanced leaf configuration");
        if (local_coefficients() && registers != RegisterKernel::block_advanced)
            throw std::invalid_argument("local split products require a block_advanced leaf configuration");
        if (product_panels() && registers != RegisterKernel::block_advanced)
            throw std::invalid_argument("panel algorithms require a block_advanced leaf configuration");
        if (packed_gemm() && registers != RegisterKernel::block_advanced)
            throw std::invalid_argument("packed GEMM plans require advanced subgroup geometry");
        if (xmx_gemm() && (tile != 16 || rows_per_item < 8 || schedule == OperandSchedule::pipeline))
            throw std::invalid_argument("XMX plans require a K tile of 16, 8 or 16 rows, and serial or prefetch scheduling");
        leaf().validate();
        return;
    }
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
    if (poison) poison_output();
}
void Workspace::poison_output() const {
    auto& host_output = staging_ ? staging_->c : c_;
    std::fill_n(static_cast<float*>(host_output.data()), c_.size() / sizeof(float),
                std::numeric_limits<float>::quiet_NaN());
    if (staging_) runtime_.submit(staging_->poison);
}
void Workspace::download() const {
    if (staging_) runtime_.submit(staging_->download);
}
void Workspace::append_upload(const List& list) const {
    if (!staging_) throw std::logic_error("upload requires pinned staging buffers");
    copy(list, a_, staging_->a);
    copy(list, b_, staging_->b);
}
void Workspace::append_download(const List& list) const {
    if (!staging_) throw std::logic_error("download requires a pinned staging buffer");
    copy(list, staging_->c, c_);
}
void Workspace::invalidate_staged_inputs() const {
    if (!staging_) throw std::logic_error("input invalidation requires pinned staging buffers");
    std::memset(staging_->a.data(), 0, staging_->a.size());
    std::memset(staging_->b.data(), 0, staging_->b.size());
    runtime_.submit(staging_->upload);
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
                             Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics,
                             size_t scratch_limit)
    : ExecutionPlan(runtime, &workspace, compiler, shape, candidate, deadline, metrics, scratch_limit) {}

ExecutionPlan::ExecutionPlan(const Runtime& runtime, const Compiler& compiler, Shape shape, Candidate candidate,
                             Deadline deadline, BuildMetrics& metrics, size_t scratch_limit)
    : ExecutionPlan(runtime, nullptr, compiler, shape, candidate, deadline, metrics, scratch_limit) {}

ExecutionPlan::ExecutionPlan(const Runtime& runtime, const Workspace* workspace, const Compiler& compiler,
                             Shape shape, Candidate candidate, Deadline deadline, BuildMetrics& metrics,
                             size_t scratch_limit)
    : runtime_(runtime), workspace_(workspace), shape_(shape) {
    candidate.validate();
    if (!workspace_ && !candidate.guarded_xmx())
        throw std::invalid_argument("external matrices require a guarded XMX plan");
    const Candidate plan_candidate = candidate;
    const Shape full = shape;
    const bool local = candidate.local_output();
    const bool local_split = candidate.local_coefficients();
    const bool panels = candidate.product_panels();
    const bool packed = candidate.packed_gemm();
    relaxed_ = (candidate.coefficient_points() && !local_split) || candidate.kind == PlanKind::strassen_grouped ||
               candidate.kind == PlanKind::strassen_vector || panels ||
               candidate.kind == PlanKind::winograd;
    if (plan_candidate.decomposed()) {
        metrics.scratch_bytes = candidate.scratch_bytes(shape);
        if (metrics.scratch_bytes > scratch_limit || metrics.scratch_bytes > runtime.device().properties.maxMemAllocSize)
            throw std::invalid_argument("algebraic plan scratch requires " + std::to_string(metrics.scratch_bytes) +
                                        " bytes, exceeding the plan memory budget");
        shape = candidate.subproblem(shape);
        if (candidate.slm() > runtime.device().compute.maxSharedLocalMemory)
            throw std::invalid_argument("algebraic plan workgroup local memory exceeds device limits");
        candidate = plan_candidate.leaf();
    }
    const auto& limits = runtime.device().compute;
    const std::span subgroups(limits.subGroupSizes,
        std::min(limits.numSubGroupSizes, uint32_t{ZE_SUBGROUPSIZE_COUNT}));
    if ((candidate.registers == RegisterKernel::subgroup || candidate.registers == RegisterKernel::split_k ||
         candidate.uses_block_io()) &&
        std::ranges::find(subgroups, 16U) == subgroups.end())
        throw std::invalid_argument("candidate requires subgroup size 16");
    if (plan_candidate.xmx_gemm() &&
        *std::ranges::min_element(subgroups) != 16)
        throw std::invalid_argument("XMX candidate requires the SIMD16 matrix intrinsic ABI");
    if (candidate.uses_block_io() &&
        (shape.n < 4 || shape.n > (1U << 24) || shape.m < 16 || shape.m > (1U << 22) - 15 ||
         shape.p < 16 || shape.p > (1U << 22) - 15))
        throw std::invalid_argument("shape is outside the Intel 2D block surface bounds");
    if (candidate.registers == RegisterKernel::split_k &&
        (shape.m > (1U << 24) || shape.p > (1U << 22)))
        throw std::invalid_argument("shape is outside split-K indexing or 2D surface bounds");
    if (candidate.registers == RegisterKernel::block_io_store && shape.m % 4 == 0 && shape.p % 4 != 0)
        throw std::invalid_argument("shape does not support an aligned 2D output surface");
    const uint32_t launch_y = candidate.group_y * (local ? 7 : local_split ? 2 : 1);
    const auto threads = multiply(candidate.group_x, launch_y);
    if (!threads || candidate.group_x > limits.maxGroupSizeX || launch_y > limits.maxGroupSizeY ||
        threads > limits.maxTotalGroupSize || candidate.slm() > limits.maxSharedLocalMemory)
        throw std::invalid_argument("candidate workgroup or SLM exceeds device limits");
    uint32_t groups_y = ceil_div(shape.n, candidate.output_rows());
    if (candidate.uses_block_io() && shape.m % 4 != 0) {
        // Pad the subgroup count to include all four row residues in the last tile.
        const auto subgroups_y = 4 * ceil_div(shape.n, 4 * candidate.rows_per_item);
        groups_y = ceil_div(subgroups_y, candidate.group_y);
    }
    const ze_group_count_t groups{ceil_div(shape.p, candidate.output_columns()), groups_y, 1};
    if (groups.groupCountX > limits.maxGroupCountX || groups.groupCountY > limits.maxGroupCountY)
        throw std::invalid_argument("candidate dispatch exceeds group-count limits");

    const auto algorithm = candidate.registers == RegisterKernel::block_io_store
        ? "block_io" : std::string(candidate.algorithm());
    const auto kernels = fs::path(GEMM_SOURCE_DIR) / "kernels";
    auto source = read_file(kernels / (algorithm + "_gemm.cl"));
    const auto define = [](std::string_view key, auto value, std::string_view suffix = "U") {
        return " -D" + std::string(key) + "=" + std::to_string(value) + std::string(suffix);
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
        if (candidate.row_group) {
            source = read_file(kernels / "grouped_order.cl") + "\n" + source;
            defines += define("GRID_X", groups.groupCountX) + define("GRID_Y", groups.groupCountY) +
                       define("ROW_GROUP", candidate.row_group);
        }
    }
    auto specialization = shape.text() + ":" + candidate.json();
    auto entry = "gemm_" + algorithm;
    if (packed) {
        metrics.source_leaf_key = compiler.key(source, specialization, defines);
        defines += packed_defines(full, shape, plan_candidate);
        const bool xmx = plan_candidate.xmx_gemm();
        source += "\n" + read_file(kernels / (xmx ? "xmx_packed_gemm.cl" : "packed_fp32_gemm.cl"));
        specialization = full.text() + ":" + plan_candidate.json();
        entry = xmx ? "gemm_xmx_packed" : "gemm_packed_fp32";
        if (plan_candidate.guarded_xmx()) {
            source += "\n" + read_file(kernels / "xmx_guarded_gemm.cl");
            entry = "gemm_xmx_guarded";
        }
        if (plan_candidate.tile_guard_xmx()) {
            if (plan_candidate.kind == PlanKind::xmx_fp16x3_tileguard_io) {
                source += "\n" + read_file(kernels / "xmx_tileguard_io.cl");
                source += "\n#define gemm_xmx_guarded gemm_xmx_guarded_io\n";
            }
            source += "\n" + read_file(kernels / "xmx_tileguard_gemm.cl");
            entry = "gemm_xmx_tileguard";
        }
    } else if (local_split) {
        metrics.source_leaf_key = compiler.key(source, specialization, defines);
        defines += define("EVALUATE", plan_candidate.kind == PlanKind::pass_middle2_local);
        source += "\n" + read_file(kernels / "coefficient_local.cl");
        specialization = full.text() + ":" + plan_candidate.json();
        entry = "gemm_coefficient_local";
    } else if (panels && plan_candidate.kind != PlanKind::strassen_panel) {
        metrics.source_leaf_key = compiler.key(source, specialization, defines);
        const auto stride = panel_strides(full, shape, plan_candidate);
        defines += define("PANEL_STRIDE_A", stride.a, "UL") + define("PANEL_STRIDE_B", stride.b, "UL") +
                   define("PANEL_STRIDE_C", stride.c, "UL");
        source += "\n" + read_file(kernels / "strassen_panel_gemm.cl");
        specialization = shape.text() + ":" + plan_candidate.json();
        entry = "gemm_strassen_panel_batch";
    } else if (plan_candidate.combined_products()) {
        const bool hybrid = plan_candidate.hybrid_input();
        if (full.m > (1U << 22) - 15 || full.p > (1U << 22) - 15)
            throw std::invalid_argument("full row pitch is outside the fused 2D block surface bounds");
        metrics.source_leaf_key = compiler.key(source, specialization, defines);
        const BlockStrides stride(shape);
        defines += define("LOCAL_OUTPUT", local) + define("HYBRID_INPUT", hybrid) +
                   define("INPUT_STRIDE_A", stride.a, "UL") + define("INPUT_STRIDE_B", stride.b, "UL") +
                   define("OUTPUT_STRIDE", stride.c, "UL");
        source += "\n" + lower_pair("left_forms", strassen_a.coefficients()) +
                  lower_pair("right_forms", strassen_b.coefficients()) + strassen_c.lower("form_c") +
                  read_file(kernels / "strassen_fused.cl");
        specialization = full.text() + ":" + plan_candidate.json();
        entry = "gemm_strassen_fused";
    }
    compiler.build(source, specialization, defines, deadline, metrics.build);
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
    auto kernel = create_kernel(module_, entry.c_str());
    ze_kernel_max_group_size_ext_properties_t kernel_limit{};
    kernel_limit.stype = ZE_STRUCTURE_TYPE_KERNEL_MAX_GROUP_SIZE_EXT_PROPERTIES;
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    if (runtime.device().kernel_group_limit_supported) props.pNext = &kernel_limit;
    check(zeKernelGetProperties(kernel.get(), &props), "zeKernelGetProperties");
    metrics.local_bytes = props.localMemSize;
    metrics.private_bytes = props.privateMemSize;
    metrics.spill_bytes = props.spillMemSize;
    metrics.kernel_group_limit = kernel_limit.maxGroupSize;
    if ((props.requiredGroupSizeX && props.requiredGroupSizeX != candidate.group_x) ||
        (props.requiredGroupSizeY && props.requiredGroupSizeY != launch_y) ||
        (props.requiredGroupSizeZ && props.requiredGroupSizeZ != 1) ||
        props.localMemSize > limits.maxSharedLocalMemory ||
        (kernel_limit.maxGroupSize && threads > kernel_limit.maxGroupSize) ||
        props.numKernelArgs != (plan_candidate.guarded_xmx() ? 6U : local && plan_candidate.hybrid_input() ? 4U : 3U))
        throw std::runtime_error("compiled kernel resources or ABI are incompatible with the plan");
    if (props.requiredSubgroupSize && std::ranges::find(subgroups, props.requiredSubgroupSize) == subgroups.end())
        throw std::runtime_error("kernel requires an unsupported subgroup size");

    if (props.requiredNumSubGroups && props.requiredSubgroupSize &&
        ceil_div(static_cast<uint32_t>(threads), props.requiredSubgroupSize) != props.requiredNumSubGroups)
        throw std::runtime_error("candidate workgroup does not meet the required subgroup count");
    check(zeKernelSetGroupSize(kernel.get(), candidate.group_x, launch_y, 1), "zeKernelSetGroupSize(GEMM)");
    metrics.setup_ns = elapsed_ns(setup_start);
    if (packed) {
        add_packed_gemm(compiler, full, shape, plan_candidate, deadline, metrics, groups, std::move(kernel));
    } else if (panels) {
        add_product_panels(compiler, full, shape, plan_candidate, deadline, metrics, entry, groups, std::move(kernel));
    } else if (plan_candidate.coefficient_points() && !local_split) {
        add_coefficient_plan(compiler, full, shape, plan_candidate, deadline, metrics, entry, groups, std::move(kernel));
    } else if (plan_candidate.decomposed() && !local_split) {
        add_strassen(compiler, full, shape, plan_candidate, deadline, metrics, entry, groups, std::move(kernel));
    } else {
        workspace_->set_arguments(kernel);
        dispatches_.push_back({std::move(kernel), groups, Phase::product});
    }
    const auto list_start = Clock::now();
    if (workspace_) {
        dispatch_ = runtime.list(relaxed_ ? ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING : 0);
        record_dispatches(dispatch_);
        close(dispatch_);
    }
    metrics.barrier_count = std::ranges::count(dispatches_, true, &Dispatch::fence);
    metrics.dispatch_count = dispatches_.size();
    metrics.setup_ns += elapsed_ns(list_start);
}

void ExecutionPlan::load_transforms(const Compiler& compiler, std::string_view source, std::string_view specialization,
                                    std::string_view flags, Candidate candidate, Deadline deadline, BuildMetrics& metrics) {
    compiler.build(source, specialization, flags, deadline, metrics.transforms);
    const auto started = Clock::now();
    try {
        transform_module_ = runtime_.module(metrics.transforms.binary, metrics.transforms_module_log);
    } catch (...) {
        metrics.transforms_module_ns = elapsed_ns(started);
        throw;
    }
    metrics.transforms_module_ns = elapsed_ns(started);
    metrics.transforms.binary.clear();
    metrics.plan_key = fingerprint(candidate.json() + ":" + metrics.build.key + ":" + metrics.transforms.key);
}

void ExecutionPlan::add_packed_gemm(const Compiler& compiler, Shape full, Shape leaf, Candidate candidate,
                                    Deadline deadline, BuildMetrics& metrics, ze_group_count_t groups,
                                    Kernel product) {
    const bool xmx = candidate.xmx_gemm();
    const bool guarded = candidate.guarded_xmx();
    const bool local_guards = candidate.tile_guard_xmx();
    const PackedGemmLayout layout(leaf, candidate);
    const auto path = fs::path(GEMM_SOURCE_DIR) / "kernels" /
                      (xmx ? "xmx_packed_pack.cl" : "packed_fp32_pack.cl");
    auto source = read_file(path);
    if (guarded) source += "\n" + read_file(path.parent_path() / "xmx_guarded_pack.cl");
    if (local_guards) source += "\n" + read_file(path.parent_path() / "xmx_tileguard_pack.cl");
    load_transforms(compiler, source, full.text() + ":" + std::string(candidate.algorithm()),
                    packed_defines(full, leaf, candidate), candidate, deadline, metrics);

    const auto start = Clock::now();
    scratch_.emplace(runtime_.context(), runtime_.device(), metrics.scratch_bytes, AllocationKind::device,
                     candidate.scratch_alignment ? candidate.scratch_alignment : 64);
    auto* a = static_cast<uint32_t*>(scratch_->data());
    auto* b = a + layout.planes * layout.plane_a;
    const auto& limits = runtime_.device().compute;
    const uint32_t workitems = std::min({128U, limits.maxGroupSizeX, limits.maxTotalGroupSize});
    if (!workitems) throw std::invalid_argument("device does not support the packing workgroup");
    const auto elements = std::max(layout.plane_a, multiply(leaf.m, leaf.p) / (xmx ? 2 : 1));
    const auto blocks = local_guards ? guard_blocks(leaf, layout) : elements / workitems + (elements % workitems != 0);
    if (local_guards) packed_left_groups_ = layout.rows / 8;
    if (blocks > limits.maxGroupCountX)
        throw std::invalid_argument("packed GEMM transform exceeds the device dispatch limit");
    const auto pack_entry = local_guards ? "pack_xmx_tileguard" : guarded ? "pack_xmx_guarded" :
                            xmx ? "pack_xmx" : "pack_fp32";
    auto pack = create_kernel(transform_module_, pack_entry);
    check(zeKernelSetGroupSize(pack.get(), workitems, 1, 1), "zeKernelSetGroupSize(pack GEMM)");
    argument(pack, 2, a);
    argument(pack, 3, b);
    if (guarded) {
        auto* flag = b + layout.planes * layout.plane_b;
        if (!local_guards) {
            auto reset = create_kernel(transform_module_, "reset_xmx_guard");
            check(zeKernelSetGroupSize(reset.get(), 1, 1, 1), "zeKernelSetGroupSize(reset XMX guard)");
            argument(reset, 0, flag);
            dispatches_.push_back({std::move(reset), {1, 1, 1}, Phase::transform});
        }
        argument(pack, 4, flag);
        argument(product, 5, flag);
    }
    if (!guarded) {
        argument(pack, 0, workspace_->device_a());
        argument(pack, 1, workspace_->device_b());
        argument(product, 2, workspace_->device_c());
    }
    dispatches_.push_back({std::move(pack), {static_cast<uint32_t>(blocks), 1, 1}, Phase::transform});
    argument(product, 0, layout.plane_a ? static_cast<void*>(a) : workspace_->device_a());
    argument(product, 1, b);
    dispatches_.push_back({std::move(product), groups, Phase::product});
    if (guarded && workspace_)
        bind_guarded_matrices({static_cast<float*>(workspace_->device_a()), static_cast<float*>(workspace_->device_b()),
                               static_cast<float*>(workspace_->device_c())});
    metrics.setup_ns += elapsed_ns(start);
}

void ExecutionPlan::add_coefficient_plan(const Compiler& compiler, Shape full, Shape leaf, Candidate candidate,
                                         Deadline deadline, BuildMetrics& metrics, const std::string& entry,
                                         ze_group_count_t product_groups, Kernel first_product) {
    const BlockStrides stride(leaf);
    const auto points = candidate.coefficient_points();
    const bool evaluate = candidate.kind == PlanKind::pass_middle2 || candidate.kind == PlanKind::pass_middle4;
    const auto define = [](std::string_view key, auto value) {
        return " -D" + std::string(key) + "=" + std::to_string(value) + "UL";
    };
    const auto source = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels/polynomial_middle.cl");
    const auto flags = define("FULL_N", full.n) + define("FULL_M", full.m) + define("FULL_P", full.p) +
                       define("LEAF_M", leaf.m) + define("POINTS", points) + define("EVALUATE", evaluate) +
                       define("STRIDE_A", stride.a) + define("STRIDE_B", stride.b) + define("STRIDE_C", stride.c);
    load_transforms(compiler, source, full.text() + ":" + std::string(candidate.algorithm()), flags,
                    candidate, deadline, metrics);

    const auto started = Clock::now();
    const Sizes sizes(leaf);
    const auto& limits = runtime_.device().compute;
    const uint32_t group = std::min({128U, limits.maxGroupSizeX, limits.maxTotalGroupSize});
    if (!group) throw std::runtime_error("device cannot dispatch coefficient transforms");
    const auto groups = [&](size_t elements) {
        const auto count = elements / group + (elements % group != 0);
        if (count > limits.maxGroupCountX) throw std::runtime_error("coefficient transform exceeds dispatch limits");
        return ze_group_count_t{static_cast<uint32_t>(count), 1, 1};
    };
    scratch_.emplace(runtime_.context(), runtime_.device(), metrics.scratch_bytes, AllocationKind::device);
    auto* a = static_cast<float*>(scratch_->data());
    auto* b = a + points * stride.a;
    auto* products = b + points * stride.b;
    auto pack = create_kernel(transform_module_, "pack_middle");
    check(zeKernelSetGroupSize(pack.get(), group, 1, 1), "zeKernelSetGroupSize(coefficient packing)");
    argument(pack, 0, workspace_->device_a());
    argument(pack, 1, workspace_->device_b());
    argument(pack, 2, a);
    dispatches_.push_back({std::move(pack), groups(std::max(sizes.a, sizes.b)), Phase::transform});

    for (uint32_t point = 0; point < points; ++point) {
        auto kernel = point == 0 ? std::move(first_product) : create_kernel(module_, entry.c_str());
        check(zeKernelSetGroupSize(kernel.get(), candidate.group_x, candidate.group_y, 1),
              "zeKernelSetGroupSize(coefficient product)");
        argument(kernel, 0, a + point * stride.a);
        argument(kernel, 1, b + point * stride.b);
        argument(kernel, 2, products + point * stride.c);
        dispatches_.push_back({std::move(kernel), product_groups, Phase::product, point + 1 == points});
    }
    auto project = create_kernel(transform_module_, "project_middle");
    check(zeKernelSetGroupSize(project.get(), group, 1, 1), "zeKernelSetGroupSize(coefficient projection)");
    argument(project, 0, products);
    argument(project, 1, workspace_->device_c());
    dispatches_.push_back({std::move(project), groups(sizes.c), Phase::recombine});
    metrics.setup_ns += elapsed_ns(started);
}

void ExecutionPlan::add_product_panels(const Compiler& compiler, Shape full, Shape panel, Candidate candidate,
                                       Deadline deadline, BuildMetrics& metrics, const std::string& entry,
                                       ze_group_count_t product_groups, Kernel first_product) {
    const bool grid = candidate.kind == PlanKind::strassen_panel_grid;
    const bool block_io = candidate.kind == PlanKind::strassen_panel_block_io;
    const auto stride = panel_strides(full, panel, candidate);
    const uint32_t half_n = full.n / 2;
    const uint32_t half_p = full.p / 2;
    const uint32_t packed_n = ceil_div(half_n, panel.n) * panel.n;
    const uint32_t width = full.m % 8 == 0 && full.p % 8 == 0 && panel.p % 4 == 0 ? 4 : 1;
    const bool batch = candidate.kind != PlanKind::strassen_panel;
    const auto& limits = runtime_.device().compute;
    product_groups.groupCountZ = batch ? 7 : 1;
    if (product_groups.groupCountZ > limits.maxGroupCountZ)
        throw std::invalid_argument("panel product batch exceeds device Z dispatch limit");
    const uint32_t tx = 16, ty = block_io ? 4 : 8;
    const uint32_t rows_per_group = block_io ? ty * 8 : ty;
    const uint32_t cols_per_group = block_io ? tx : tx * width;
    const auto groups = [&](uint32_t rows, uint32_t cols) {
        const ze_group_count_t grid{ceil_div(cols, cols_per_group), ceil_div(rows, rows_per_group), 1};
        if (tx > limits.maxGroupSizeX || ty > limits.maxGroupSizeY || tx * ty > limits.maxTotalGroupSize ||
            grid.groupCountX > limits.maxGroupCountX || grid.groupCountY > limits.maxGroupCountY)
            throw std::invalid_argument("panel transform exceeds device dispatch limits");
        return grid;
    };
    const auto define = [](std::string_view key, auto value, std::string_view suffix = "U") {
        return " -D" + std::string(key) + "=" + std::to_string(value) + std::string(suffix);
    };
    auto flags = define("HALF_N", half_n) + define("HALF_M", panel.m) + define("HALF_P", half_p) +
                       define("PANEL_N", panel.n) + define("VECTOR_WIDTH", width) +
                       define("STRIDE_A", stride.a, "UL") + define("STRIDE_B", stride.b, "UL") +
                       define("STRIDE_C", stride.c, "UL");
    if (grid) flags += define("PANEL_P", panel.p) + define("PACKED_N", packed_n);
    std::string source = block_io ? "typedef float8 block_value;\n" :
                         width == 4 ? "typedef float4 block_value;\n" : "typedef float block_value;\n";
    if (candidate.kind == PlanKind::winograd_panel_batch)
        source += winograd_a.lower("form_a", "block_value") + winograd_b.lower("form_b", "block_value") +
                  winograd_c.lower("form_c", "block_value");
    else
        source += strassen_a.lower("form_a", "block_value") + strassen_b.lower("form_b", "block_value") +
                  strassen_c.lower("form_c", "block_value");
    const auto transform_file = grid ? "strassen_panel_grid.cl" :
                                block_io ? "strassen_panel_block_io.cl" : "strassen_panel.cl";
    source += read_file(fs::path(GEMM_SOURCE_DIR) / "kernels" / transform_file);
    load_transforms(compiler, source, full.text() + ":" + panel.text(), flags, candidate, deadline, metrics);

    const auto start = Clock::now();
    scratch_.emplace(runtime_.context(), runtime_.device(), metrics.scratch_bytes, AllocationKind::device);
    auto* a = static_cast<float*>(scratch_->data());
    auto* b = a + 7 * stride.a;
    auto* c = b + 7 * stride.b;
    const auto pack = [&](uint32_t first_row) {
        auto kernel = create_kernel(transform_module_, "strassen_panel_pack");
        check(zeKernelSetGroupSize(kernel.get(), tx, ty, 1), "zeKernelSetGroupSize(panel pack)");
        argument(kernel, 0, workspace_->device_a());
        argument(kernel, 1, workspace_->device_b());
        argument(kernel, 2, a);
        argument(kernel, 3, first_row);
        const auto dispatch_grid = first_row ? groups(panel.n, panel.m)
                                             : groups(std::max(panel.n, panel.m), std::max(panel.m, panel.p));
        dispatches_.push_back({std::move(kernel), dispatch_grid, Phase::transform});
    };
    const auto output_grid = groups(panel.n, panel.p);
    const auto run_panel = [&](uint32_t row, uint32_t col, float* a_panel) {
        const uint32_t launches = batch ? 1 : 7;
        for (uint32_t p = 0; p < launches; ++p) {
            auto kernel = first_product.get() ? std::move(first_product) : create_kernel(module_, entry.c_str());
            check(zeKernelSetGroupSize(kernel.get(), candidate.group_x, candidate.group_y, 1),
                  "zeKernelSetGroupSize(panel product)");
            argument(kernel, 0, a_panel + p * stride.a);
            argument(kernel, 1, b + p * stride.b);
            argument(kernel, 2, c + p * stride.c);
            dispatches_.push_back({std::move(kernel), product_groups, Phase::product, p + 1 == launches});
        }
        auto kernel = create_kernel(transform_module_, grid ? "strassen_grid_recombine" : "strassen_panel_recombine");
        check(zeKernelSetGroupSize(kernel.get(), tx, ty, 1), "zeKernelSetGroupSize(panel recombine)");
        argument(kernel, 0, c);
        argument(kernel, 1, workspace_->device_c());
        argument(kernel, 2, row);
        if (grid) argument(kernel, 3, col);
        dispatches_.push_back({std::move(kernel), output_grid, Phase::recombine});
    };
    const auto check_setup = [&] {
        check_cancelled();
        if (Clock::now() >= deadline) throw BudgetExpired();
    };
    if (grid) {
        auto pack_a = create_kernel(transform_module_, "strassen_grid_pack_a");
        check(zeKernelSetGroupSize(pack_a.get(), tx, ty, 1), "zeKernelSetGroupSize(grid pack A)");
        argument(pack_a, 0, workspace_->device_a());
        argument(pack_a, 1, a);
        dispatches_.push_back({std::move(pack_a), groups(packed_n, panel.m), Phase::transform, false});
        for (uint32_t col = 0; col < half_p; col += panel.p) {
            auto pack_b = create_kernel(transform_module_, "strassen_grid_pack_b");
            check(zeKernelSetGroupSize(pack_b.get(), tx, ty, 1), "zeKernelSetGroupSize(grid pack B)");
            argument(pack_b, 0, workspace_->device_b());
            argument(pack_b, 1, b);
            argument(pack_b, 2, col);
            dispatches_.push_back({std::move(pack_b), groups(panel.m, panel.p), Phase::transform});
            for (uint32_t row = 0; row < half_n; row += panel.n) {
                check_setup();
                run_panel(row, col, a + static_cast<size_t>(row) * panel.m);
            }
        }
    } else {
        for (uint32_t row = 0; row < half_n; row += panel.n) {
            check_setup();
            pack(row);
            run_panel(row, 0, a);
        }
    }
    metrics.setup_ns += elapsed_ns(start);
}

void ExecutionPlan::add_strassen(const Compiler& compiler, Shape full, Shape half, Candidate candidate,
                                  Deadline deadline, BuildMetrics& metrics, const std::string& entry,
                                  ze_group_count_t product_groups, Kernel first_product) {
    const BlockStrides stride(half);
    const auto batch = candidate.products_per_batch();
    const bool winograd = candidate.kind == PlanKind::winograd;
    const bool hybrid = candidate.hybrid_input();
    const bool combined = candidate.combined_products();
    const bool generated = winograd || combined || candidate.kind == PlanKind::strassen_vector;
    const uint32_t vector_width = generated && full.m % 8 == 0 && full.p % 8 == 0 ? 4 : 1;
    if (candidate.kind == PlanKind::strassen_local) {
        workspace_->set_arguments(first_product);
        dispatches_.push_back({std::move(first_product), product_groups, Phase::product});
        return;
    }
    const auto kernels = fs::path(GEMM_SOURCE_DIR) / "kernels";
    std::string source, flags;
    const auto define = [&](std::string_view key, auto value, std::string_view suffix = "U") {
        flags += " -D" + std::string(key) + "=" + std::to_string(value) + std::string(suffix);
    };
    if (generated) {
        const bool pack = !candidate.fused_input();
        source = vector_width == 4 ? "typedef float4 block_value;\n" : "typedef float block_value;\n";
        if (winograd) {
            source += winograd_a.lower("form_a", "block_value") + winograd_b.lower("form_b", "block_value") +
                      winograd_c.lower("form_c", "block_value");
        } else {
            source += strassen_c.lower("form_c", "block_value");
            if (pack) source += strassen_a.lower("form_a", "block_value") + strassen_b.lower("form_b", "block_value");
            if (hybrid) source += lower_pair("left_forms", strassen_a.coefficients()) +
                                  lower_pair("right_forms", strassen_b.coefficients());
        }
        source += read_file(kernels / "algebra.cl");
        define("PACK_OPERANDS", hybrid ? 5 : pack ? 7 : 0);
        define("VECTOR_WIDTH", vector_width);
        define("FULL_N", full.n);
        define("FULL_M", full.m);
        define("FULL_P", full.p);
        define("HALF_N", half.n);
        define("HALF_M", half.m);
        define("HALF_P", half.p);
        define("STRIDE_A", stride.a, "UL");
        define("STRIDE_B", stride.b, "UL");
        define("STRIDE_C", stride.c, "UL");
    } else {
        source = read_file(kernels / "strassen.cl");
        define("MATRIX_ORDER", full.n);
        define("HALF_ORDER", half.n);
        define("BATCH_PRODUCTS", batch);
    }
    load_transforms(compiler, source, half.text() + ":" + std::string(candidate.algorithm()), flags,
                    candidate, deadline, metrics);

    const auto setup_started = Clock::now();
    scratch_.emplace(runtime_.context(), runtime_.device(), metrics.scratch_bytes, AllocationKind::device);
    auto* scratch = static_cast<float*>(scratch_->data());
    constexpr uint32_t tx = 16, ty = 8;
    const auto& limits = runtime_.device().compute;
    const auto tiles = [&](uint32_t rows, uint32_t cols) {
        const ze_group_count_t groups{ceil_div(cols, tx * vector_width), ceil_div(rows, ty), 1};
        if (tx > limits.maxGroupSizeX || ty > limits.maxGroupSizeY || tx * ty > limits.maxTotalGroupSize ||
            groups.groupCountX > limits.maxGroupCountX || groups.groupCountY > limits.maxGroupCountY)
            throw std::runtime_error("algebraic transforms exceed device dispatch limits");
        return groups;
    };
    const auto transform_groups = tiles(half.n, half.p);
    auto prepare_pack = [&](const char* name) {
        auto kernel = create_kernel(transform_module_, name);
        check(zeKernelSetGroupSize(kernel.get(), tx, ty, 1), "zeKernelSetGroupSize(Strassen pack)");
        argument(kernel, 0, workspace_->device_a());
        argument(kernel, 1, workspace_->device_b());
        argument(kernel, 2, scratch);
        if (!generated) argument(kernel, 3, static_cast<uint64_t>(stride.c));
        dispatches_.push_back({std::move(kernel), tiles(std::max(half.n, half.m), std::max(half.m, half.p)),
                               Phase::transform});
    };
    auto* products = scratch;
    if (combined) {
        if (hybrid) {
            prepare_pack("algebra_pack");
            products += 5 * (stride.a + stride.b);
        }
        if (candidate.local_output()) {
            workspace_->set_arguments(first_product);
            argument(first_product, 3, scratch);
            dispatches_.push_back({std::move(first_product), product_groups, Phase::product});
            metrics.setup_ns += elapsed_ns(setup_started);
            return;
        }
        product_groups.groupCountZ = 7;
        if (product_groups.groupCountZ > limits.maxGroupCountZ)
            throw std::invalid_argument("Strassen product batch exceeds device Z dispatch limit");
        argument(first_product, 0, workspace_->device_a());
        argument(first_product, 1, workspace_->device_b());
        argument(first_product, 2, scratch);
        dispatches_.push_back({std::move(first_product), product_groups, Phase::product});
    } else {
        prepare_pack(generated ? "algebra_pack" : "strassen_pack_first");
        auto* b = scratch + batch * stride.a;
        products = b + batch * stride.b;
        for (size_t i = 0; i < 7; ++i) {
            if (i == batch) prepare_pack("strassen_pack_last");
            auto kernel = i == 0 ? std::move(first_product) : create_kernel(module_, entry.c_str());
            check(zeKernelSetGroupSize(kernel.get(), candidate.group_x, candidate.group_y, 1),
                  "zeKernelSetGroupSize(Strassen leaf)");
            argument(kernel, 0, scratch + (i % batch) * stride.a);
            argument(kernel, 1, b + (i % batch) * stride.b);
            argument(kernel, 2, products + i * stride.c);
            dispatches_.push_back({std::move(kernel), product_groups, Phase::product, !relaxed_ || i == 6});
        }
    }
    auto kernel = create_kernel(transform_module_, generated ? "algebra_recombine" : "strassen_recombine");
    check(zeKernelSetGroupSize(kernel.get(), tx, ty, 1), "zeKernelSetGroupSize(Strassen recombine)");
    argument(kernel, 0, products);
    argument(kernel, 1, workspace_->device_c());
    if (!generated) argument(kernel, 2, static_cast<uint64_t>(stride.c));
    dispatches_.push_back({std::move(kernel), transform_groups, Phase::recombine});
    metrics.setup_ns += elapsed_ns(setup_started);
}

void ExecutionPlan::record_dispatches(const List& list, bool reuse_right) const {
    for (const auto& step : dispatches_) {
        auto groups = step.groups;
        if (reuse_right && step.phase == Phase::transform) groups.groupCountX = packed_left_groups_;
        launch(list, step.kernel, groups);
        if (step.fence) barrier(list);
    }
}

void ExecutionPlan::bind_guarded_matrices(DeviceMatrices matrices) const {
    const auto& pack = dispatches_[dispatches_.size() - 2].kernel;
    const auto& product = dispatches_.back().kernel;
    argument(pack, 0, matrices.a);
    argument(pack, 1, matrices.b);
    argument(product, 2, matrices.c);
    argument(product, 3, matrices.a);
    argument(product, 4, matrices.b);
}

void ExecutionPlan::execute() const {
    if (!workspace_) throw std::logic_error("external matrix addresses are required");
    runtime_.submit(dispatch_);
}

void ExecutionPlan::execute(DeviceMatrices matrices) {
    if (dispatch_.get()) check(zeCommandListReset(dispatch_.get()), "zeCommandListReset");
    else dispatch_ = runtime_.list();
    append(dispatch_, matrices);
    close(dispatch_);
    runtime_.submit(dispatch_);
}

void ExecutionPlan::append(const List& list, DeviceMatrices matrices, bool reuse_right) const {
    if (workspace_ || !matrices.a || !matrices.b || !matrices.c)
        throw std::invalid_argument("expected external device matrices for this plan");
    if (reuse_right && !packed_left_groups_)
        throw std::invalid_argument("right-hand reuse requires a tile-guard plan");
    bind_guarded_matrices(matrices);
    record_dispatches(list, reuse_right);
}

double ExecutionPlan::resident() const {
    const auto start = Clock::now();
    execute();
    return elapsed_ns(start);
}

double ExecutionPlan::end_to_end() const {
    if (!workspace_ || workspace_->shared()) throw std::logic_error("staged-copy timing requires a device workspace");
    const auto start = Clock::now();
    workspace_->upload();
    execute();
    workspace_->download();
    return elapsed_ns(start);
}

void ExecutionPlan::prepare_fused_transfers() {
    if (fused_transfers_.get()) return;
    if (!workspace_) throw std::logic_error("fused transfers require a device workspace");
    auto list = runtime_.list(relaxed_ ? ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING : 0);
    workspace_->append_upload(list);
    barrier(list);
    record_dispatches(list);
    if (!dispatches_.back().fence) barrier(list);
    workspace_->append_download(list);
    close(list);
    fused_transfers_ = std::move(list);
}

double ExecutionPlan::fused_end_to_end() const {
    if (!fused_transfers_.get()) throw std::logic_error("fused transfers must be recorded before execution");
    const auto start = Clock::now();
    runtime_.submit(fused_transfers_);
    return elapsed_ns(start);
}

std::vector<KernelTime> ExecutionPlan::profile(size_t repeats) const {
    if (!workspace_) throw std::logic_error("profiling requires a device workspace");
    if (dispatches_.size() != 1) throw std::logic_error("kernel profiling requires a single dispatch");
    Timestamp timestamp(runtime_);
    auto list = runtime_.list();
    launch(list, dispatches_.front().kernel, dispatches_.front().groups, timestamp.event());
    barrier(list);
    close(list);
    std::vector<KernelTime> samples;
    for (size_t i = 0; i < repeats; ++i) samples.push_back(timestamp.measure(runtime_, list));
    return samples;
}

std::vector<PlanTime> ExecutionPlan::profile_plan(size_t repeats) const {
    if (!workspace_) throw std::logic_error("profiling requires a device workspace");
    const auto bytes = multiply(add(dispatches_.size(), 1), sizeof(uint64_t));
    const auto gpu = runtime_.allocate(bytes);
    const auto host = runtime_.allocate(bytes, AllocationKind::host);
    auto* timestamps = static_cast<uint64_t*>(gpu.data());
    auto timeline = runtime_.list(relaxed_ ? ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING : 0);
    auto write_stamp = [&](size_t index) {
        check(zeCommandListAppendWriteGlobalTimestamp(timeline.get(), timestamps + index, nullptr, 0, nullptr),
              "zeCommandListAppendWriteGlobalTimestamp(plan)");
    };
    std::vector<Phase> intervals;
    write_stamp(0);
    barrier(timeline);
    for (size_t i = 0; i < dispatches_.size(); ++i) {
        const auto& step = dispatches_[i];
        launch(timeline, step.kernel, step.groups);
        if (step.fence) barrier(timeline);
        if (i + 1 == dispatches_.size() || step.phase != dispatches_[i + 1].phase) {
            intervals.push_back(step.phase);
            write_stamp(intervals.size());
            barrier(timeline);
        }
    }
    close(timeline);
    auto fetch = runtime_.list();
    barrier(fetch);
    copy(fetch, host, gpu);
    close(fetch);
    const auto* ticks = static_cast<const uint64_t*>(host.data());
    const auto bits = runtime_.device().properties.timestampValidBits;
    const auto hz = runtime_.device().timer_hz;
    std::vector<PlanTime> samples;
    samples.reserve(repeats);
    for (size_t r = 0; r < repeats; ++r) {
        const auto start = Clock::now();
        runtime_.submit(timeline);
        PlanTime sample{elapsed_ns(start), 0, 0, 0, 0};
        runtime_.submit(fetch);
        sample.span_ns = timestamp_ns(ticks[0], ticks[intervals.size()], bits, hz);
        // Phase timestamps preserve the scheduling freedom between independent products.
        for (size_t i = 0; i < intervals.size(); ++i) {
            const auto ns = timestamp_ns(ticks[i], ticks[i + 1], bits, hz);
            switch (intervals[i]) {
            case Phase::transform: sample.transform_ns += ns; break;
            case Phase::product: sample.products_ns += ns; break;
            case Phase::recombine: sample.recombine_ns += ns; break;
            }
        }
        samples.push_back(sample);
    }
    return samples;
}

}
