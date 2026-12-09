#include "gemm/blas.hpp"
#include "gemm/optimizer.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>

namespace {
using namespace gemm;

std::vector<Candidate> initial_grid() {
    using S = OperandSchedule;
    std::vector<Candidate> result;
    const auto add = [&](uint32_t y, uint32_t mr, uint32_t nr, uint32_t band, uint32_t pad, S schedule) {
        auto c = Candidate::advanced_tile(y, 16, mr, nr, schedule, 256, band);
        c.kind = PlanKind::xmx_fp16x3_tileguard;
        c.pitch_pad_lines = pad;
        result.push_back(c);
    };
    for (uint32_t nr : {2U, 4U})
        for (uint32_t band : {0U, 4U, 16U})
            for (uint32_t pad : {1U, 3U})
                add(4, 16, nr, band, pad, S::prefetch);
    for (uint32_t y : {2U, 4U, 8U})
        for (uint32_t nr : {1U, 2U, 4U})
            add(y, 8, nr, 0, 1, S::serial);
    add(4, 16, 4, 4, 0, S::prefetch);
    add(4, 16, 2, 0, 0, S::serial);
    add(4, 16, 4, 8, 2, S::prefetch);
    return result;
}

struct Measured {
    SavedPlan plan;
    double median_ns;
};
}

int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 6) throw std::invalid_argument("usage: tune-prepared N,K,P OUTPUT_DIR CACHE_DIR SEED BUDGET_SECONDS");
        install_signal_handlers();
        const auto shape = Shape::parse(argv[1]);
        const fs::path out = argv[2];
        fs::create_directories(out);
        const auto seed = integer(argv[4], UINT64_MAX);
        const auto deadline = Clock::now() + std::chrono::seconds(integer(argv[5], 900));
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler(GEMM_OCLOC, argv[3], std::to_string(device.ip_version), device.identity());
        const Workspace workspace(runtime, Sizes(shape));
        Sgemm sgemm(runtime, compiler);
        const GemmProblem problem{shape, 1, {shape.m, 1, 0}, {shape.p, 1, 0}, {}, 1, 0};
        const GemmOperands operands{{static_cast<float*>(workspace.device_a()), static_cast<float*>(workspace.device_b()),
                                      static_cast<float*>(workspace.device_c())}, nullptr};
        const auto exact = reference(shape, Pattern::exact, case_seed(seed, Stage::tuning, 0), deadline);
        const auto dense = reference(shape, Pattern::dense, case_seed(seed, Stage::tuning, 1), deadline);
        auto grid = initial_grid();
        std::mt19937_64 random(seed);
        std::shuffle(grid.begin(), grid.end(), random);
        std::vector<Candidate> tried;
        std::vector<Measured> ranking;
        std::ofstream records(out / "screening.jsonl", std::ios::app);
        if (!records) throw std::runtime_error("cannot open prepared-GEMM search log");

        const auto check_input = [&](ExecutionPlan& plan, const TestCase& test) {
            workspace.stage(test.a, test.b);
            workspace.upload(true);
            sgemm.execute(problem, operands, &plan);
            workspace.poison_output();
            sgemm.execute(problem, operands, &plan, true);
            workspace.download();
            return verify(test, workspace.output());
        };
        const auto measure = [&](Candidate candidate) {
            if (Clock::now() >= deadline) throw BudgetExpired();
            if (std::ranges::find(tried, candidate) != tried.end()) return;
            tried.push_back(candidate);
            BuildMetrics metrics;
            std::vector<double> samples;
            std::string issue;
            double error{};
            try {
                ExecutionPlan plan(runtime, compiler, shape, candidate, deadline, metrics, 64 * 1024 * 1024);
                const auto integer = check_input(plan, exact);
                const auto floating = check_input(plan, dense);
                error = std::max(integer.max_scaled, floating.max_scaled);
                if (!integer.passed || !floating.passed) throw std::runtime_error("full output check failed");
                for (size_t i = 0; i < 12; ++i) {
                    if (Clock::now() >= deadline) throw BudgetExpired();
                    const auto start = Clock::now();
                    sgemm.execute(problem, operands, &plan, true);
                    if (i >= 3) samples.push_back(elapsed_ns(start));
                }
                ranking.push_back({{shape, candidate, device.identity(), compiler.version(), compiler.target(),
                                    std::string(metrics.key())}, median(samples)});
            } catch (const ZeError& e) {
                if (e.fatal()) throw;
                issue = e.what();
            } catch (const BudgetExpired&) {
                throw;
            } catch (const Cancelled&) {
                throw;
            } catch (const std::exception& e) {
                issue = e.what();
            }
            std::vector<std::string> times;
            for (const auto ns : samples) times.push_back(json::number(ns));
            records << json::object({{"shape", shape.json()}, {"seed", std::to_string(seed)},
                {"candidate", candidate.json()}, {"samples_ns", json::array(times)},
                {"median_ns", samples.empty() ? "null" : json::number(median(samples))},
                {"max_scaled_error", json::number(error)}, {"key", json::quote(metrics.key())},
                {"issue", issue.empty() ? "null" : json::quote(issue)}}) << std::endl;
        };

        try {
            for (const auto& candidate : grid) measure(candidate);
            if (!ranking.empty()) {
                const auto best = std::ranges::min_element(ranking, {}, &Measured::median_ns)->plan.candidate;
                for (const auto pad : {0U, 2U, 4U}) {
                    auto next = best;
                    next.pitch_pad_lines = pad;
                    measure(next);
                }
            }
        } catch (const BudgetExpired&) {
            std::cout << "Search budget expired\n";
        }
        std::ranges::sort(ranking, {}, &Measured::median_ns);
        const auto held_out = reference(shape, Pattern::dense, case_seed(seed, Stage::validation, 0));
        for (const auto& result : ranking) {
            const auto& winner = result.plan;
            BuildMetrics metrics;
            ExecutionPlan plan(runtime, compiler, shape, winner.candidate, Deadline::max(), metrics, 64 * 1024 * 1024);
            const auto checked = check_input(plan, held_out);
            records << json::object({{"shape", shape.json()}, {"stage", json::quote("held_out")},
                {"seed", json::quote(std::to_string(held_out.seed))}, {"candidate", winner.candidate.json()},
                {"passed", json::boolean(checked.passed)}, {"max_scaled_error", json::number(checked.max_scaled)}})
                    << std::endl;
            if (!checked.passed) continue;
            winner.save(out / "prepared.plan");
            std::cout << shape.text() << " " << result.median_ns / 1000 << " us " << winner.candidate.json() << '\n';
            return 0;
        }
        return 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
