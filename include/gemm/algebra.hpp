#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace gemm {
struct BlockAdd {
    unsigned lhs, rhs;
    int sign;
};

template<size_t Inputs, size_t Outputs, size_t Adds>
struct BlockTransform {
    std::array<BlockAdd, Adds> adds;
    std::array<unsigned, Outputs> outputs;

    constexpr auto coefficients() const {
        std::array<std::array<int, Inputs>, Inputs + Adds> forms{};
        for (size_t i = 0; i < Inputs; ++i) forms[i][i] = 1;
        for (size_t i = 0; i < Adds; ++i) {
            const auto [lhs, rhs, sign] = adds[i];
            for (size_t j = 0; j < Inputs; ++j)
                forms[Inputs + i][j] = forms[lhs][j] + sign * forms[rhs][j];
        }
        std::array<std::array<int, Inputs>, Outputs> result{};
        for (size_t i = 0; i < Outputs; ++i) result[i] = forms[outputs[i]];
        return result;
    }

    std::string lower(std::string_view name, std::string_view element = "float") const {
        const std::string type(element);
        std::string source = "static inline void " + std::string(name) + "(const " + type + " in[" +
                             std::to_string(Inputs) + "], " + type + " out[" + std::to_string(Outputs) + "]) {\n";
        const auto symbol = [](size_t index) -> std::string {
            if (index < Inputs) return "in[" + std::to_string(index) + "]";
            return "t" + std::to_string(index - Inputs);
        };
        for (size_t i = 0; i < Adds; ++i) {
            const auto [lhs, rhs, sign] = adds[i];
            source += "    const " + type + " " + symbol(Inputs + i) + " = " + symbol(lhs) +
                      (sign == 1 ? " + " : " - ") + symbol(rhs) + ";\n";
        }
        for (size_t i = 0; i < Outputs; ++i)
            source += "    out[" + std::to_string(i) + "] = " + symbol(outputs[i]) + ";\n";
        return source + "}\n";
    }
};

inline constexpr BlockTransform<4, 7, 5> strassen_a{
    {{{0, 3, 1}, {2, 3, 1}, {0, 1, 1}, {2, 0, -1}, {1, 3, -1}}}, {4, 5, 0, 3, 6, 7, 8}};
inline constexpr BlockTransform<4, 7, 5> strassen_b{
    {{{0, 3, 1}, {1, 3, -1}, {2, 0, -1}, {0, 1, 1}, {2, 3, 1}}}, {4, 0, 5, 6, 3, 7, 8}};
inline constexpr BlockTransform<7, 4, 8> strassen_c{
    {{{0, 3, 1}, {7, 4, -1}, {8, 6, 1}, {2, 4, 1}, {1, 3, 1}, {0, 1, -1},
      {12, 2, 1}, {13, 5, 1}}}, {9, 10, 11, 14}};
inline constexpr BlockTransform<4, 7, 4> winograd_a{
    {{{2, 3, 1}, {4, 0, -1}, {0, 2, -1}, {1, 5, -1}}}, {0, 1, 7, 3, 4, 5, 6}};
inline constexpr BlockTransform<4, 7, 4> winograd_b{
    {{{1, 0, -1}, {3, 4, -1}, {3, 1, -1}, {5, 2, -1}}}, {0, 2, 3, 7, 4, 5, 6}};
inline constexpr BlockTransform<7, 4, 7> winograd_c{
    {{{0, 1, 1}, {0, 5, 1}, {8, 6, 1}, {8, 4, 1}, {10, 2, 1}, {9, 3, -1}, {9, 4, 1}}},
    {7, 11, 12, 13}};

// Check every coefficient of A_ij B_kl in each output block over the integers.
constexpr bool is_block_gemm(const auto& left, const auto& right, const auto& out) {
    const auto u = left.coefficients();
    const auto v = right.coefficients();
    const auto w = out.coefficients();
    for (size_t a = 0; a < 4; ++a)
        for (size_t b = 0; b < 4; ++b)
            for (size_t c = 0; c < 4; ++c) {
                int coefficient = 0;
                for (size_t p = 0; p < 7; ++p) coefficient += u[p][a] * v[p][b] * w[c][p];
                const int expected = a % 2 == b / 2 && c == (a / 2) * 2 + b % 2;
                if (coefficient != expected) return false;
            }
    return true;
}

static_assert(is_block_gemm(strassen_a, strassen_b, strassen_c));
static_assert(is_block_gemm(winograd_a, winograd_b, winograd_c));
}
