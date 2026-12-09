#include "gemm/reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace gemm {
Shape Shape::parse(std::string_view value) {
    std::array<uint32_t, 3> dims{};
    for (size_t i = 0; i < dims.size(); ++i) {
        const auto comma = value.find(',');
        if ((comma != std::string_view::npos) != (i + 1 < dims.size()))
            throw std::invalid_argument("shape must be N,M,P");
        dims[i] = static_cast<uint32_t>(integer(value.substr(0, comma), UINT32_MAX));
        if (!dims[i]) throw std::invalid_argument("shape dimensions must be positive");
        if (comma != std::string_view::npos) value.remove_prefix(comma + 1);
    }
    return {dims[0], dims[1], dims[2]};
}

std::string Shape::text() const {
    return std::to_string(n) + "," + std::to_string(m) + "," + std::to_string(p);
}
std::string Shape::json() const { return "[" + text() + "]"; }

Sizes::Sizes(Shape shape)
    : a(multiply(shape.n, shape.m)), b(multiply(shape.m, shape.p)), c(multiply(shape.n, shape.p)) {
    if (!a || !b || !c) throw std::invalid_argument("matrix sizes must be nonzero");
}
size_t Sizes::device_bytes() const { return multiply(add(add(a, b), c), sizeof(float)); }
size_t Sizes::case_bytes() const { return add(multiply(add(a, b), sizeof(float)), multiply(c, 2 * sizeof(double))); }

uint64_t Random::next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t case_seed(uint64_t seed, Stage stage, size_t index) {
    // Reserve 2^16 disjoint counters for each stage before the bijective SplitMix64 transform.
    if (index >= 65536) throw std::invalid_argument("testcase index out of range");
    Random random(seed + (static_cast<uint64_t>(stage) << 16) + index);
    return random.next();
}

std::string_view name(Pattern pattern) {
    switch (pattern) {
    case Pattern::exact: return "signed_small_integers";
    case Pattern::dense: return "dense_fp32";
    case Pattern::zeros: return "zero_left_operand";
    case Pattern::identity: return "rectangular_identity_left_operand";
    case Pattern::cancellation: return "near_cancellation";
    case Pattern::structural_zeros: return "disjoint_quadrant_support";
    case Pattern::structural_zeros_12: return "disjoint_quadrant_support_12";
    case Pattern::structural_zeros_21: return "disjoint_quadrant_support_21";
    case Pattern::structural_zeros_22: return "disjoint_quadrant_support_22";
    case Pattern::coefficient_imbalance: return "coefficient_imbalance";
    case Pattern::operand_range: return "reciprocal_operand_exponents";
    case Pattern::coherent_rounding: return "same_sign_near_fp16_rounding";
    case Pattern::localized_range: return "localized_operand_range";
    }
    throw std::logic_error("invalid input pattern");
}

TestCase reference(Shape shape, Pattern pattern, uint64_t seed, Deadline deadline) {
    const Sizes size(shape);
    if (pattern == Pattern::exact && uint64_t{4} * shape.m > (uint64_t{1} << 24))
        throw std::invalid_argument("reduction too long for the exact FP32 test contract");
    TestCase result{std::vector<float>(size.a), std::vector<float>(size.b),
        std::vector<double>(size.c), {}, seed, pattern};
    auto& [a, b, expected, scale, ignored_seed, ignored_pattern] = result;
    Random random(seed);
    auto sample = [&] {
        if (pattern == Pattern::exact) return static_cast<float>(static_cast<int>(random.next() % 5) - 2);
        return static_cast<float>(static_cast<int32_t>(random.next() >> 40) - 8'388'608) / 8'388'608.0f;
    };
    auto check_progress = [&] {
        check_cancelled();
        if (Clock::now() >= deadline) throw BudgetExpired();
    };
    for (auto* matrix : {&a, &b}) {
        for (size_t i = 0; i < matrix->size(); ++i) {
            if (i % 65536 == 0) check_progress();
            (*matrix)[i] = sample();
        }
    }
    if (pattern == Pattern::zeros || pattern == Pattern::identity) {
        std::ranges::fill(a, 0.0f);
        if (pattern == Pattern::identity)
            for (size_t i = 0; i < std::min(shape.n, shape.m); ++i) a[i * shape.m + i] = 1.0f;
    }
    if (pattern >= Pattern::structural_zeros && pattern <= Pattern::structural_zeros_22) {
        // Zero the left block of the chosen A block row and the lower
        // block of the chosen B block column. Each term in that C block vanishes.
        const auto quadrant = static_cast<unsigned>(pattern) - static_cast<unsigned>(Pattern::structural_zeros);
        const size_t clip_n = shape.n / 2, clip_p = shape.p / 2;
        const size_t row_begin = quadrant / 2 ? clip_n : 0, row_end = quadrant / 2 ? shape.n : clip_n;
        const size_t col_begin = quadrant % 2 ? clip_p : 0, col_end = quadrant % 2 ? shape.p : clip_p;
        for (size_t i = row_begin; i < row_end; ++i)
            std::fill_n(a.begin() + i * shape.m, shape.m / 2, 0.0f);
        for (size_t k = shape.m / 2; k < shape.m; ++k)
            std::fill_n(b.begin() + k * shape.p + col_begin, col_end - col_begin, 0.0f);
    }
    if (pattern == Pattern::cancellation) {
        for (size_t i = 0; i < shape.n; ++i)
            for (size_t k = 1; k < shape.m; k += 2) a[i * shape.m + k] = -a[i * shape.m + k - 1];
        for (size_t k = 1; k < shape.m; k += 2)
            for (size_t j = 0; j < shape.p; ++j)
                b[k * shape.p + j] = b[(k - 1) * shape.p + j] * 0.99999f;
        if ((shape.m & 1U) && shape.m > 1)
            for (size_t i = 0; i < shape.n; ++i) a[(i + 1) * shape.m - 1] = 0;
    }
    if (pattern == Pattern::coefficient_imbalance) {
        // Large entries occupy opposite K halves. The true contraction
        // only pairs a large entry with a small entry.
        const auto cut = ceil_div(shape.m, 2);
        const auto large = [](float x) { return 0.5f + 0.5f * std::abs(x); };
        constexpr auto small = 0x1p-12f;
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = i % shape.m < cut ? large(a[i]) : small * a[i];
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = i / shape.p < cut ? small * b[i] : large(b[i]);
    }
    if (pattern == Pattern::operand_range) {
        constexpr std::array exponents{-100, -64, -24, -12, 0, 12, 24, 64, 100};
        for (size_t k = 0; k < shape.m; ++k) {
            check_progress();
            const int exponent = exponents[k % exponents.size()];
            for (size_t i = 0; i < shape.n; ++i)
                a[i * shape.m + k] = std::ldexp(a[i * shape.m + k], exponent);
            for (size_t j = 0; j < shape.p; ++j)
                b[k * shape.p + j] = std::ldexp(b[k * shape.p + j], -exponent);
        }
    }
    if (pattern == Pattern::coherent_rounding) {
        for (size_t i = 0; i < shape.n; ++i) {
            check_progress();
            for (size_t k = 0; k < shape.m; ++k)
                a[i * shape.m + k] = 0.625f + static_cast<float>(1 + i % 5) * 0x1p-12f +
                                      static_cast<float>(k % 7) * 0x1p-21f;
        }
        for (size_t k = 0; k < shape.m; ++k) {
            check_progress();
            for (size_t j = 0; j < shape.p; ++j)
                b[k * shape.p + j] = 0.75f + static_cast<float>(1 + j % 5) * 0x1p-12f +
                                     static_cast<float>(k % 3) * 0x1p-21f;
        }
    }
    if (pattern == Pattern::localized_range) {
        a[(static_cast<size_t>(shape.n) - 1) * shape.m + shape.m / 2] = 0x1p20f;
        b[static_cast<size_t>(shape.p) - 1] = -0x1p20f;
    }

    if (pattern == Pattern::exact) {
        std::vector<int64_t> row(shape.p);
        for (size_t i = 0; i < shape.n; ++i) {
            check_progress();
            std::ranges::fill(row, 0);
            for (size_t k = 0; k < shape.m; ++k) {
                if (k % 1024 == 0) check_progress();
                const auto x = static_cast<int64_t>(a[i * shape.m + k]);
                const float* b_row = b.data() + k * shape.p;
                for (size_t j = 0; j < shape.p; ++j) row[j] += x * static_cast<int64_t>(b_row[j]);
            }
            for (size_t j = 0; j < shape.p; ++j) expected[i * shape.p + j] = static_cast<float>(row[j]);
        }
    } else {
        scale.resize(size.c);
        for (size_t i = 0; i < shape.n; ++i) {
            check_progress();
            double* result_row = expected.data() + i * shape.p;
            double* scale_row = scale.data() + i * shape.p;
            for (size_t k = 0; k < shape.m; ++k) {
                if (k % 1024 == 0) check_progress();
                const double x = a[i * shape.m + k];
                if (x == 0) continue;
                const float* b_row = b.data() + k * shape.p;
                for (size_t j = 0; j < shape.p; ++j) {
                    const double product = x * static_cast<double>(b_row[j]);
                    result_row[j] += product;
                    scale_row[j] += std::abs(product);
                }
            }
        }
    }
    return result;
}

Verification verify(const TestCase& test, std::span<const float> actual) {
    if (actual.size() != test.expected.size()) throw std::invalid_argument("reference and output size differ");
    Verification result;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double value = actual[i];
        const bool finite = std::isfinite(value);
        if (!finite) ++result.nonfinite;
        const double error = finite ? std::abs(value - test.expected[i])
                                                   : std::numeric_limits<double>::infinity();
        double scaled = error;
        bool valid = error == 0;
        if (test.pattern != Pattern::exact) {
            scaled = error / (1e-5 + 1e-5 * test.scale[i]);
            valid = scaled <= 1;
        }
        result.max_absolute = std::max(result.max_absolute, error);
        result.max_scaled = std::max(result.max_scaled, scaled);
        if (!valid) {
            if (result.passed) result.first_failure = i;
            ++result.failures;
            result.passed = false;
        }
    }
    return result;
}
}
