#include "gemm/common.hpp"

#include <charconv>
#include <cmath>
#include <csignal>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace gemm {
namespace {
volatile std::sig_atomic_t cancelled = 0;
void on_signal(int) { cancelled = 1; }
}

double elapsed_ns(Deadline start) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

double timestamp_ns(uint64_t start, uint64_t end, uint32_t bits, double hz) {
    if (!bits || bits > 64 || !(hz > 0) || !std::isfinite(hz)) throw std::invalid_argument("invalid timestamp properties");
    uint64_t delta = end - start;
    if (bits < 64) delta &= (uint64_t{1} << bits) - 1;
    return static_cast<double>(delta) * 1e9 / hz;
}

size_t multiply(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::overflow_error("size multiplication overflow");
    return a * b;
}

size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw std::overflow_error("size addition overflow");
    return a + b;
}

uint32_t ceil_div(uint32_t value, uint32_t divisor) {
    if (!divisor) throw std::invalid_argument("zero workgroup divisor");
    return value / divisor + (value % divisor != 0);
}

uint64_t integer(std::string_view value, uint64_t maximum, int base) {
    uint64_t n = 0;
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n, base);
    if (error != std::errc{} || end != value.data() + value.size() || n > maximum)
        throw std::invalid_argument("invalid integer: " + std::string(value));
    return n;
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream contents;
    contents << in.rdbuf();
    if (in.bad() || (contents.fail() && !fs::is_empty(path)))
        throw std::runtime_error("read failed: " + path.string());
    return contents.str();
}

void write_file(const fs::path& path, std::string_view contents) {
    std::ofstream out(path, std::ios::binary);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    out.close();
    if (!out) throw std::runtime_error("write failed: " + path.string());
}

std::string fingerprint(std::string_view contents) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : contents) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hex(hash);
}

std::string hex(uint64_t number) {
    std::ostringstream out;
    out << std::hex << number;
    return out.str();
}

std::string utc_now() {
    const auto now = std::time(nullptr);
    std::tm utc{};
    gmtime_r(&now, &utc);
    char buffer[32]{};
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return buffer;
}

void install_signal_handlers() {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
}
Cancelled::Cancelled() : std::runtime_error("cancelled") {}
BudgetExpired::BudgetExpired() : std::runtime_error("search deadline reached") {}
void check_cancelled() { if (cancelled) throw Cancelled(); }

namespace json {
std::string quote(std::string_view value) {
    std::string result = "\"";
    constexpr std::string_view digits = "0123456789abcdef";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') {
            result += '\\';
            result += static_cast<char>(c);
        } else if (c < 32 || c >= 127) {
            result += "\\u00";
            result += digits[c >> 4];
            result += digits[c & 15];
        } else {
            result += static_cast<char>(c);
        }
    }
    return result + '"';
}

std::string number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

std::string object(std::initializer_list<std::pair<std::string_view, std::string>> fields) {
    std::string out = "{";
    for (const auto& [key, value] : fields) {
        if (out.size() > 1) out += ',';
        out += quote(key) + ':' + value;
    }
    return out + '}';
}

std::string array(std::span<const std::string> values) {
    std::string out = "[";
    for (const auto& value : values) {
        if (out.size() > 1) out += ',';
        out += value;
    }
    return out + ']';
}

std::string samples(std::span<const double> values) {
    std::vector<std::string> numbers;
    for (double value : values) numbers.push_back(number(value));
    return array(numbers);
}
}
}
