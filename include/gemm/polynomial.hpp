#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <utility>

namespace gemm {
namespace polynomial {
// Pass, Theorem 3.1. Keep both epsilon evaluations so the constant term
// of each full product can be recovered exactly.
template<size_t A, size_t B, size_t C, size_t T>
constexpr auto primal(const std::array<int, A>& a, const std::array<std::array<int, B>, C + 1>& p,
                      const std::array<int, A + B - 1>& q, int epsilon) {
    constexpr size_t s = A + B - 1;
    static_assert(C * T >= s + B);
    std::array<std::array<int, s + T>, C> product{};
    std::array<int, s + C * T> telescoped{};
    for (size_t j = 0; j < C; ++j) {
        std::array<int, B + T> encoded{};
        for (size_t b = 0; b < B; ++b) {
            encoded[b] += p[j][b];
            encoded[b + T] -= p[j + 1][b];
        }
        for (size_t t = 0; t < T && j * T + t < s; ++t)
            encoded[B + t] += epsilon * q[j * T + t];
        for (size_t i = 0; i < A; ++i)
            for (size_t k = 0; k < B + T; ++k) product[j][i + k] += a[i] * encoded[k];
        for (size_t k = 0; k < s + T; ++k) telescoped[j * T + k] += product[j][k];
    }
    std::array<std::array<int, s>, C + 1> full{};
    for (size_t k = 0; k < s; ++k) full[0][k] = telescoped[k];
    for (size_t j = 0; j < C; ++j)
        for (size_t k = 0; k < s; ++k)
            full[j + 1][k] = (k + T < s ? full[j][k + T] : 0) - product[j][k + T];
    std::array<int, B> middle{};
    for (size_t k = 0; k < B; ++k) middle[k] = epsilon * telescoped[s + k];
    return std::pair{full, middle};
}

template<size_t A, size_t B, size_t C, size_t T>
constexpr bool check_primal() {
    constexpr size_t s = A + B - 1;
    constexpr size_t end = (C + 1) * B;
    for (size_t left = 0; left < A; ++left)
        for (size_t right = 0; right < end + s; ++right) {
            std::array<int, A> a{};
            std::array<std::array<int, B>, C + 1> p{};
            std::array<int, s> q{};
            a[left] = 1;
            if (right < end) p[right / B][right % B] = 1;
            else q[right - end] = 1;
            const auto [even_plus, mid_plus] = primal<A, B, C, T>(a, p, q, 1);
            const auto [even_minus, mid_minus] = primal<A, B, C, T>(a, p, q, -1);
            for (size_t j = 0; j <= C; ++j)
                for (size_t k = 0; k < s; ++k) {
                    const bool expected = right < end && right / B == j && left + right % B == k;
                    if (even_plus[j][k] + even_minus[j][k] != 2 * expected) return false;
                }
            for (size_t k = 0; k < B; ++k) {
                const bool expected = right >= end && left + right - end == A - 1 + k;
                if (mid_plus[k] != expected || mid_minus[k] != expected) return false;
            }
        }
    return true;
}

// With a=b=2, c=1, t=5 and q[2]=0, the coefficient at index 1 of
// each full product is exact at epsilon=1. The middle component at index
// 0 gives the third dot product. The three right polynomials are independent.
constexpr bool check_projected_gemm() {
    for (size_t left = 0; left < 2; ++left)
        for (size_t right = 0; right < 6; ++right) {
            std::array<int, 2> a{};
            std::array<std::array<int, 2>, 2> p{};
            std::array<int, 3> q{};
            a[left] = 1;
            if (right < 4) p[right / 2][right % 2] = 1;
            else q[right % 2] = 1;
            const auto [full, mid] = primal<2, 2, 1, 5>(a, p, q, 1);
            const std::array selected{full[0][1], full[1][1], mid[0]};
            for (size_t panel = 0; panel < 3; ++panel)
                if (selected[panel] != (right / 2 == panel && left + right % 2 == 1)) return false;
        }
    return true;
}

// Orthogonality of the sign evaluations after reversing the right
// coefficient indices. Certify the diagonal contraction used by lowering.
constexpr bool check_evaluation(unsigned points) {
    for (unsigned i = 0; i < points; ++i)
        for (unsigned j = 0; j < points; ++j) {
            int coefficient = 0;
            for (unsigned t = 0; t < points; ++t)
                coefficient += std::popcount((i ^ j) & t) % 2 ? -1 : 1;
            if (coefficient != static_cast<int>(i == j ? points : 0)) return false;
        }
    return true;
}

static_assert(check_primal<2, 2, 1, 5>());
static_assert(check_primal<2, 2, 2, 3>());
static_assert(check_projected_gemm());
static_assert(check_evaluation(2) && check_evaluation(4));
}
}
