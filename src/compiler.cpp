#include "gemm/compiler.hpp"

#include <array>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace gemm {
namespace {
void system_check(int code, const char* operation) {
    if (code) throw std::system_error(code, std::generic_category(), operation);
}

// Include installed compiler package changes that may leave ocloc --version unchanged.
std::string file_identity(const fs::path& path) {
    std::error_code error;
    const auto resolved = fs::canonical(path, error);
    struct stat details{};
    if (error || stat(resolved.c_str(), &details)) return path.string() + ":unresolved";
    return resolved.string() + ":" + std::to_string(details.st_size) +
           ":" + std::to_string(details.st_mtim.tv_sec) + "." + std::to_string(details.st_mtim.tv_nsec);
}

class TempDir {
public:
    explicit TempDir(const fs::path& base) : path((base / ".work-XXXXXX").string()) {
        if (!mkdtemp(path.data())) system_check(errno, "mkdtemp");
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    std::string path;
};

int run(const fs::path& executable, std::vector<std::string> args, const fs::path& log, Deadline deadline) {
    check_cancelled();
    if (Clock::now() >= deadline) throw BudgetExpired();
    args.insert(args.begin(), executable.string());
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    system_check(posix_spawn_file_actions_init(&actions), "posix_spawn_file_actions_init");
    const auto initialized = posix_spawnattr_init(&attributes);
    if (initialized) {
        posix_spawn_file_actions_destroy(&actions);
        system_check(initialized, "posix_spawnattr_init");
    }
    pid_t pid{};
    try {
        system_check(posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(),
                                                      O_CREAT | O_TRUNC | O_WRONLY, 0600), "spawn log redirection");
        system_check(posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO), "spawn stderr redirection");
        system_check(posix_spawnattr_setpgroup(&attributes, 0), "posix_spawnattr_setpgroup");
        system_check(posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP), "posix_spawnattr_setflags");
        system_check(posix_spawnp(&pid, executable.c_str(), &actions, &attributes, argv.data(), environ), "starting ocloc");
    } catch (...) {
        posix_spawnattr_destroy(&attributes);
        posix_spawn_file_actions_destroy(&actions);
        throw;
    }
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);

    int status = 0;
    try {
        while (true) {
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid) break;
            if (result < 0 && errno != EINTR) system_check(errno, "waitpid ocloc");
            check_cancelled();
            if (Clock::now() >= deadline) throw BudgetExpired();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    } catch (...) {
        kill(-pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        throw;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
}

Compiler::Compiler(fs::path executable, fs::path cache, std::string target,
                   std::string device_identity)
    : executable_(std::move(executable)), cache_(fs::absolute(cache)), target_(std::move(target)),
      identity_(std::move(device_identity)) {
    if (mkdir(cache_.c_str(), 0700) && errno != EEXIST) system_check(errno, "creating private kernel cache");
    struct stat details{};
    if (lstat(cache_.c_str(), &details)) system_check(errno, "checking kernel cache");
    if (!S_ISDIR(details.st_mode) || details.st_uid != geteuid() || (details.st_mode & 077))
        throw std::runtime_error("kernel cache must be an owner-only directory: " + cache_.string());

    std::vector<std::string> files;
    for (const fs::path& path : std::array<fs::path, 5>{executable_, GEMM_OCLOC_LIBRARY, GEMM_IGC_LIBRARY,
                                                       GEMM_IGC_FRONTEND_LIBRARY, GEMM_OPENCL_CLANG_LIBRARY})
        files.push_back(json::quote(file_identity(path)));
    toolchain_ = json::array(files);

    TempDir temp(cache_);
    const auto log = fs::path(temp.path) / "version.log";
    const auto status = run(executable_, {"--version"}, log, Clock::now() + std::chrono::seconds(10));
    version_ = read_file(log);
    while (!version_.empty() && (version_.back() == '\n' || version_.back() == '\r')) version_.pop_back();
    if (status || version_.empty())
        throw std::runtime_error("ocloc --version failed (" + std::to_string(status) + "): " + version_);
}

std::string Compiler::flags(std::string_view defines) const {
    return "-device " + target_ + " -64 --format zebin -exclude_ir -output_no_suffix -options -cl-std=CL1.2" +
           std::string(defines);
}

std::string Compiler::manifest(std::string_view source, std::string_view specialization, std::string_view flags) const {
    return json::object({{"cache_format", "1"}, {"ocloc_path", json::quote(executable_.string())},
        {"ocloc_version", json::quote(version_)}, {"toolchain_files", toolchain_}, {"device", json::quote(identity_)}, {"module_format", json::quote("native-zebin")},
        {"flags", json::quote(flags)}, {"specialization", json::quote(specialization)}, {"source", json::quote(source)}});
}

std::string Compiler::key(std::string_view source, std::string_view specialization, std::string_view defines) const {
    return fingerprint(manifest(source, specialization, flags(defines)));
}

void Compiler::build(std::string_view source, std::string_view specialization, std::string_view defines,
                     Deadline deadline, Build& output) const {
    check_cancelled();
    if (Clock::now() >= deadline) throw BudgetExpired();
    const std::string opencl = "-cl-std=CL1.2" + std::string(defines);
    output.flags = flags(defines);
    const auto manifest = this->manifest(source, specialization, output.flags);
    output.key = fingerprint(manifest);
    const auto entry = cache_ / output.key;
    auto read_entry = [&] {
        if (read_file(entry / "manifest.json") != manifest)
            throw std::runtime_error("kernel cache manifest mismatch for key " + output.key);
        output.binary = read_file(entry / "kernel.bin");
        output.compiler_log = read_file(entry / "ocloc.log");
        if (output.binary.empty()) throw std::runtime_error("empty cached native binary " + output.key);
    };
    if (fs::exists(entry)) {
        output.cache_hit = true;
        read_entry();
        return;
    }

    TempDir temp(cache_);
    const fs::path work = temp.path;
    const auto log = work / "ocloc.log";
    write_file(work / "kernel.cl", source);
    const auto start = Clock::now();
    int status = 0;
    try {
        status = run(executable_, {"compile", "-file", (work / "kernel.cl").string(), "-device", target_,
            "-64", "--format", "zebin", "-exclude_ir", "-output",
            "kernel", "-output_no_suffix", "-out_dir", temp.path, "-options", opencl},
            log, std::min(deadline, start + std::chrono::seconds(30)));
    } catch (...) {
        output.offline_ns = elapsed_ns(start);
        if (fs::exists(log)) output.compiler_log = read_file(log);
        if (Clock::now() < deadline) {
            try { throw; }
            catch (const BudgetExpired&) { throw std::runtime_error("ocloc exceeded its 30-second compile limit"); }
        }
        throw;
    }
    output.offline_ns = elapsed_ns(start);
    output.compiler_log = read_file(log);
    if (status) throw std::runtime_error("ocloc compile exited " + std::to_string(status) + ": " + output.compiler_log);
    output.binary = read_file(work / "kernel.bin");
    if (output.binary.empty()) throw std::runtime_error("ocloc produced an empty native binary");
    write_file(work / "manifest.json", manifest);
    fs::remove(work / "kernel.cl");
    fs::remove(work / "kernel.spv");
    std::error_code error;
    fs::rename(work, entry, error);
    if (error) {
        if (!fs::exists(entry)) throw fs::filesystem_error("publishing kernel cache entry", work, entry, error);
        read_entry();
    }
}
}
