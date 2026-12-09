#pragma once

#include "gemm/common.hpp"

#include <array>

namespace gemm {
struct Shape {
    uint32_t n, m, p;
    bool operator==(const Shape&) const = default;
    std::string text() const;
    std::string json() const;
    static Shape parse(std::string_view value);
};

struct Sizes {
    size_t a, b, c;
    explicit Sizes(Shape shape);
    size_t device_bytes() const;
    size_t case_bytes() const;
};

class Random {
public:
    explicit Random(uint64_t seed) : state_(seed) {}
    uint64_t next();
private:
    uint64_t state_;
};

enum class Pattern { exact, dense, zeros, identity, cancellation,
                     structural_zeros, structural_zeros_12, structural_zeros_21, structural_zeros_22,
                     coefficient_imbalance, operand_range, coherent_rounding, localized_range };
inline constexpr std::array validation_patterns{Pattern::exact, Pattern::dense, Pattern::zeros,
    Pattern::identity, Pattern::cancellation, Pattern::dense};
enum class Stage : uint64_t { tuning, validation, performance, ordering };
struct TestCase {
    std::vector<float> a, b;
    std::vector<double> expected, scale;
    uint64_t seed;
    Pattern pattern;
};
struct Verification {
    bool passed = true;
    size_t failures = 0;
    size_t nonfinite = 0;
    size_t first_failure = 0;
    double max_absolute = 0;
    double max_scaled = 0;
};
uint64_t case_seed(uint64_t seed, Stage stage, size_t index);
TestCase reference(Shape shape, Pattern pattern, uint64_t seed, Deadline deadline = Deadline::max());
Verification verify(const TestCase& test, std::span<const float> actual);
std::string_view name(Pattern pattern);
}
