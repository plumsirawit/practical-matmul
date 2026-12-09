#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gemm {
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
namespace fs = std::filesystem;

double elapsed_ns(Deadline start);
double timestamp_ns(uint64_t start, uint64_t end, uint32_t bits, double hz);
size_t multiply(size_t a, size_t b);
size_t add(size_t a, size_t b);
uint32_t ceil_div(uint32_t value, uint32_t divisor);
uint64_t integer(std::string_view value, uint64_t maximum, int base = 10);
std::string read_file(const fs::path& path);
void write_file(const fs::path& path, std::string_view contents);
std::string fingerprint(std::string_view contents);
std::string hex(uint64_t number);
std::string utc_now();
void check_cancelled();
void install_signal_handlers();
struct Cancelled : std::runtime_error { Cancelled(); };
struct BudgetExpired : std::runtime_error { BudgetExpired(); };

namespace json {
std::string quote(std::string_view value);
std::string number(double value);
std::string object(std::initializer_list<std::pair<std::string_view, std::string>> fields);
std::string array(std::span<const std::string> values);
std::string samples(std::span<const double> values);
inline std::string boolean(bool value) { return value ? "true" : "false"; }
}
}
