#include "gemm/autoresearch.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace gemm {
std::string Proposal::json() const {
    return json::object({{"origin", json::quote(origin)}, {"parent", parent ? parent->json() : "null"}});
}

Candidate parse_recipe(std::string_view line) {
    std::istringstream input{std::string(line)};
    std::string family, y, rows, cols, k, schedule, grf, band;
    if (!(input >> family >> y >> rows >> cols >> k >> schedule >> grf >> band) ||
        family != "block_advanced" || !(input >> std::ws).eof())
        throw std::invalid_argument("expected block_advanced Y MR NR K SCHEDULE GRF ROW_GROUP");
    const auto number = [](std::string_view text, uint32_t max) {
        return static_cast<uint32_t>(integer(text, max));
    };
    return Candidate::advanced_tile(number(y, 8), number(k, 32), number(rows, 16), number(cols, 4),
                                    parse_schedule(schedule), number(grf, 256), number(band, 16));
}

std::vector<Candidate> load_recipes(const fs::path& path) {
    constexpr size_t byte_limit = 64 * 1024;
    if (!fs::is_regular_file(path)) throw std::invalid_argument("recipe file must be a regular file");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open recipe file");
    std::string content(byte_limit + 1, '\0');
    file.read(content.data(), static_cast<std::streamsize>(content.size()));
    if (file.bad() || file.gcount() > static_cast<std::streamsize>(byte_limit))
        throw std::invalid_argument("cannot read recipe file within 64 KiB");
    content.resize(static_cast<size_t>(file.gcount()));
    std::istringstream lines(std::move(content));
    std::vector<Candidate> candidates;
    size_t line_number = 0;
    for (std::string line; std::getline(lines, line);) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        if (candidates.size() == 256 || line.size() > 160)
            throw std::invalid_argument("recipe file supports up to 256 rows of 160 characters each");
        try {
            candidates.push_back(parse_recipe(line));
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument("recipe line " + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (candidates.empty()) throw std::invalid_argument("recipe file contains no configurations");
    return candidates;
}

AdaptiveSearch::AdaptiveSearch(Shape shape, uint64_t seed, bool adaptive, std::optional<Candidate> incumbent,
                               std::span<const Candidate> recipes)
    : random_(seed), mutate_(adaptive && shape.n >= 4 && shape.m >= 16 && shape.p >= 16) {
    queue_.push_back({{}, "naive", {}});
    if (incumbent) queue_.push_back({*incumbent, "incumbent", {}});
    for (auto recipe : recipes) queue_.push_back({recipe, "recipe", {}});
    if (!adaptive) return;
    if (!mutate_) {
        for (uint32_t k : {8, 16, 32})
            queue_.push_back({Candidate::tiled(k, 4), "seed", {}});
        return;
    }
    using S = OperandSchedule;
    const std::array seeds{
        Candidate::advanced_tile(1, 16, 8, 2, S::pipeline),
        Candidate::advanced_tile(4, 16, 16, 1, S::pipeline, 128),
        Candidate::advanced_tile(8, 32, 16, 1, S::prefetch),
        Candidate::advanced_tile(4, 32, 8, 2, S::prefetch_two),
        Candidate::advanced_tile(2, 8, 8, 4, S::serial),
        Candidate::advanced_tile(6, 16, 8, 2, S::pipeline, 256),
        Candidate::advanced_tile(3, 16, 16, 1, S::serial, 0, 4),
        Candidate::advanced_tile(2, 32, 8, 2, S::prefetch, 0, 8)
    };
    for (auto candidate : seeds) queue_.push_back({candidate, "seed", {}});
}

std::optional<Proposal> AdaptiveSearch::next() {
    while (cursor_ < queue_.size()) {
        const auto proposal = queue_[cursor_++];
        if (std::ranges::find(visited_, proposal.candidate) != visited_.end()) continue;
        visited_.push_back(proposal.candidate);
        return proposal;
    }
    if (!mutate_) return std::nullopt;
    const auto choose = [this](auto values) { return values[random_.next() % values.size()]; };
    for (size_t attempt = 0; attempt < 512; ++attempt) {
        std::optional<Candidate> parent;
        // Periodic random restarts sample outside the neighborhoods of the leaders.
        if (!leaders_.empty() && visited_.size() % 4 && attempt < 64)
            parent = leaders_[random_.next() % leaders_.size()].first;
        auto candidate = parent.value_or(Candidate::advanced_tile(4, 16, 8, 2, OperandSchedule::serial));
        const auto axis = random_.next() % 7;
        if (!parent || axis == 0) candidate.group_y = 1 + random_.next() % 8;
        if (!parent || axis == 1) candidate.rows_per_item = choose(std::array{4U, 8U, 16U});
        if (!parent || axis == 2) candidate.cols_per_item = choose(std::array{1U, 2U, 4U});
        if (!parent || axis == 3) candidate.unroll = candidate.tile = choose(std::array{8U, 16U, 32U});
        if (!parent || axis == 4) candidate.schedule = static_cast<OperandSchedule>(random_.next() % 4);
        if (!parent || axis == 5) candidate.grf = choose(std::array{0U, 128U, 256U});
        if (!parent || axis == 6) candidate.row_group = choose(std::array{0U, 2U, 4U, 8U, 16U});
        if (std::ranges::find(visited_, candidate) != visited_.end()) continue;
        visited_.push_back(candidate);
        return Proposal{candidate, parent ? "mutation" : "random", parent};
    }
    return std::nullopt;
}

void AdaptiveSearch::observe(Candidate candidate, double relative_latency) {
    if (candidate.registers != RegisterKernel::block_advanced || !std::isfinite(relative_latency)) return;
    leaders_.emplace_back(candidate, relative_latency);
    std::ranges::stable_sort(leaders_, {}, &std::pair<Candidate, double>::second);
    if (leaders_.size() > 4) leaders_.pop_back();
}

void autoresearch_selftest() {
    const auto candidate = parse_recipe("block_advanced 3 16 1 32 prefetch 128 4");
    if (candidate.row_group != 4 || candidate.group_y != 3 || candidate.tile != 32)
        throw std::runtime_error("recipe parsing test failed");
    for (const auto input : {"shell anything", "block_advanced 3 16 1 32 prefetch 128 3",
                            "block_advanced 3 16 1 32 prefetch 128 0 extra"}) {
        bool rejected = false;
        try { static_cast<void>(parse_recipe(input)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("invalid recipe was accepted");
    }
    AdaptiveSearch a({512,512,512}, 17, true, candidate, {});
    AdaptiveSearch b({512,512,512}, 17, true, candidate, {});
    std::vector<Candidate> visited;
    bool mutated = false;
    for (size_t i = 0; i < 32; ++i) {
        const auto x = a.next(), y = b.next();
        if (!x || !y || x->candidate != y->candidate || x->parent != y->parent ||
            std::ranges::find(visited, x->candidate) != visited.end())
            throw std::runtime_error("adaptive proposal reproducibility test failed");
        x->candidate.validate();
        mutated |= x->parent.has_value();
        visited.push_back(x->candidate);
        a.observe(x->candidate, 1.0 + i);
        b.observe(y->candidate, 1.0 + i);
    }
    if (!mutated) throw std::runtime_error("adaptive search test produced no mutations");
}
}
