#pragma once

#include "gemm/common.hpp"

namespace gemm {
struct Build {
    std::string key, flags, compiler_log, binary;
    double offline_ns{};
    bool cache_hit{};
};

class Compiler {
public:
    Compiler(fs::path executable, fs::path cache, std::string target,
             std::string device_identity);
    void build(std::string_view source, std::string_view specialization, std::string_view defines,
               Deadline deadline, Build& output) const;
    std::string key(std::string_view source, std::string_view specialization, std::string_view defines) const;
    const std::string& version() const { return version_; }
    const std::string& toolchain() const { return toolchain_; }
    const std::string& target() const { return target_; }
private:
    std::string flags(std::string_view defines) const;
    std::string manifest(std::string_view source, std::string_view specialization, std::string_view flags) const;
    fs::path executable_, cache_;
    std::string target_, identity_, version_, toolchain_;
};
}
