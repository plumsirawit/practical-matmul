#include "gemm/optimizer.hpp"

#include <cmath>
#include <iostream>

using namespace gemm;

namespace {
TestCase condition(Shape shape, int exponent, bool small_in_a, bool cancellation) {
    TestCase test{{}, {}, {}, {}, 0, Pattern::dense};
    const Sizes sizes(shape);
    test.a.resize(sizes.a);
    test.b.resize(sizes.b);
    test.expected.resize(sizes.c);
    test.scale.resize(sizes.c);
    for (size_t i = 0; i < shape.n; ++i) {
        for (size_t k = 0; k < shape.m; ++k) {
            const float small = std::ldexp(1.0f + static_cast<float>((i + k) % 13) * 0x1p-12f, exponent);
            const float large = 15.5f + static_cast<float>((i + k) % 29) * 0x1p-10f;
            const float sign = cancellation && k % 2 ? -1.0f : 1.0f;
            test.a[i * shape.m + k] = sign * (small_in_a ? small : large);
        }
    }
    for (size_t k = 0; k < shape.m; ++k) {
        for (size_t j = 0; j < shape.p; ++j) {
            const float small = std::ldexp(1.0f + static_cast<float>((j + k) % 17) * 0x1p-12f, exponent);
            const float large = 15.25f + static_cast<float>((j + k) % 19) * 0x1p-10f;
            test.b[k * shape.p + j] = small_in_a ? large : small;
        }
    }
    for (size_t i = 0; i < shape.n; ++i) {
        for (size_t j = 0; j < shape.p; ++j) {
            for (size_t k = 0; k < shape.m; ++k) {
                const double product = static_cast<double>(test.a[i * shape.m + k]) * test.b[k * shape.p + j];
                test.expected[i * shape.p + j] += product;
                test.scale[i * shape.p + j] += std::abs(product);
            }
        }
    }
    return test;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: range-check XMX3_PLAN CACHE_DIR");
        install_signal_handlers();
        const auto base = SavedPlan::load(argv[1]);
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler("/usr/bin/ocloc", argv[2], base.target, device.identity());
        const Shape shape{19, 8192, 23};
        const Workspace workspace(runtime, Sizes(shape));
        for (const auto kind : {PlanKind::classical, PlanKind::xmx_fp16x3_guarded, PlanKind::xmx_fp16x3_tileguard}) {
            auto candidate = base.candidate;
            candidate.kind = kind;
            BuildMetrics metrics;
            const ExecutionPlan plan(runtime, workspace, compiler, shape, candidate,
                                     Clock::now() + std::chrono::seconds(60), metrics, 8 * 1024 * 1024);
            for (const int exponent : {3, -13, -14, -15, -16, -20, -23, -24, -25, -26, -27, -28, -30, -36}) {
                for (const bool small_in_a : {true, false}) {
                    for (const bool cancellation : {false, true}) {
                        const auto test = condition(shape, exponent, small_in_a, cancellation);
                        workspace.stage(test.a, test.b);
                        workspace.upload(true);
                        plan.execute();
                        workspace.download();
                        const auto v = verify(test, workspace.output());
                        std::cout << json::object({{"algorithm", json::quote(candidate.algorithm())},
                            {"shape", shape.json()}, {"small_exponent", std::to_string(exponent)},
                            {"small_operand", json::quote(small_in_a ? "a" : "b")},
                            {"cancellation", cancellation ? "true" : "false"},
                            {"passed", v.passed ? "true" : "false"}, {"failures", std::to_string(v.failures)},
                            {"nonfinite", std::to_string(v.nonfinite)}, {"max_absolute", json::number(v.max_absolute)},
                            {"max_scaled", json::number(v.max_scaled)}}) << '\n';
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
