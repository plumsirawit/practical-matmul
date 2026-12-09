#include "gemm/level12.hpp"
#include "gemm/benchmark.hpp"
#include "gemm/reference.hpp"
#include "sycl_device.hpp"

#include <oneapi/mkl/blas.hpp>
#include <mkl_service.h>
#ifdef GEMM_HAS_ONEDNN
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#endif

#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>

namespace {
using namespace gemm;
using gemm::baselines::Usm;
using namespace oneapi::mkl;
namespace mkl = oneapi::mkl::blas::row_major;

enum class Op { dot, asum, nrm2, axpby, gemv, ger, symv, trmv, trsv };
constexpr std::array labels{"dot", "asum", "nrm2", "axpby", "gemv", "ger", "symv", "trmv", "trsv"};
constexpr float alpha = 0.75f, beta = -0.5f;

struct Case {
    Op op;
    uint32_t rows, columns;
    bool column_major{};
    size_t x_size() const { return op >= Op::gemv ? multiply(rows, columns) : columns; }
    size_t y_size() const { return op == Op::ger ? add(rows, columns) : columns; }
    size_t out_size() const {
        if (op == Op::ger) return x_size();
        if (op >= Op::gemv) return rows;
        return op == Op::axpby ? columns : 1;
    }
    MatrixInput matrix(const float* x) const {
        return column_major ? MatrixInput{x, 1, rows} : MatrixInput{x, columns, 1};
    }
};

struct Data {
    std::vector<float> x, y;
    std::vector<double> result, scale;
    Data(Case c, uint64_t seed) : x(c.x_size()), y(c.y_size()), result(c.out_size()), scale(c.out_size()) {
        Random random(seed);
        for (auto* vector : {&x, &y})
            for (auto& v : *vector) v = static_cast<float>(random.next() >> 40) * 0x1p-23f - 1.0f;
        if (c.op == Op::trsv) {
            for (size_t i = 0; i < c.rows; ++i) {
                auto* row = x.data() + i * c.columns;
                for (size_t j = 0; j < c.columns; ++j) row[j] *= 0.25f / c.columns;
                row[i] = 1.25f;
                double value = y[i];
                for (size_t j = 0; j < i; ++j) value -= row[j] * result[j];
                result[i] = value / row[i];
                scale[i] = std::abs(result[i]);
            }
        } else if (c.op == Op::ger) {
            for (size_t i = 0; i < c.rows; ++i) {
                for (size_t j = 0; j < c.columns; ++j) {
                    const auto index = i * c.columns + j;
                    const double product = static_cast<double>(alpha) * y[i] * y[c.rows + j];
                    result[index] = x[index] + product;
                    scale[index] = std::abs(x[index]) + std::abs(product);
                }
            }
        } else if (c.op >= Op::gemv) {
            const auto a = c.matrix(x.data());
            for (size_t i = 0; i < c.rows; ++i)
                for (size_t j = 0; j < (c.op == Op::trmv ? i + 1 : c.columns); ++j) {
                    const auto index = c.op == Op::symv && i < j ? j * a.row + i * a.column : i * a.row + j * a.column;
                    const double v = static_cast<double>(x[index]) * y[j];
                    result[i] += v;
                    scale[i] += std::abs(v);
                }
        } else if (c.op == Op::axpby) {
            for (size_t i = 0; i < c.columns; ++i) {
                const double a = static_cast<double>(x[i]) * alpha, b = static_cast<double>(y[i]) * beta;
                result[i] = a + b;
                scale[i] = std::abs(a) + std::abs(b);
            }
        } else {
            for (size_t i = 0; i < c.columns; ++i) {
                const double v = c.op == Op::asum ? std::abs(x[i]) :
                                 static_cast<double>(x[i]) * (c.op == Op::dot ? y[i] : x[i]);
                result[0] += v;
                scale[0] += std::abs(v);
            }
            if (c.op == Op::nrm2) result[0] = scale[0] = std::sqrt(result[0]);
        }
    }
};

struct Method {
    std::string name;
    std::function<void()> run, poison;
    std::function<const float*()> read;
    std::vector<double> samples;
    double scaled_error{}, absolute_error{};
};

void invoke(Level12& blas, Case c, const float* x, const float* y, float* out) {
    switch (c.op) {
    case Op::dot: blas.reduce(VectorReduction::dot, c.columns, {x, 1}, {y, 1}, out); break;
    case Op::asum: blas.reduce(VectorReduction::absolute_sum, c.columns, {x, 1}, {}, out); break;
    case Op::nrm2: blas.reduce(VectorReduction::norm, c.columns, {x, 1}, {}, out); break;
    case Op::axpby: blas.axpby(c.columns, alpha, {x, 1}, beta, {y, 1}, out); break;
    case Op::gemv: blas.gemv(c.rows, c.columns, 1, c.matrix(x), {y, 1}, 0, {}, out); break;
    case Op::ger: blas.ger(c.rows, c.columns, alpha, {y, 1}, {y + c.rows, 1}, 1, c.matrix(x), out); break;
    case Op::symv:
        blas.gemv(c.rows, c.columns, 1, c.matrix(x), {y, 1}, 0, {}, out, MatrixKind::symmetric_lower);
        break;
    case Op::trmv:
        blas.gemv(c.rows, c.columns, 1, c.matrix(x), {y, 1}, 0, {}, out, MatrixKind::triangular_lower);
        break;
    case Op::trsv: blas.trsv(c.rows, c.matrix(x), {y, 1}, out, false, false); break;
    }
}

void invoke(sycl::queue& queue, Case c, const float* x, const float* y, float* out) {
    switch (c.op) {
    case Op::dot: mkl::dot(queue, c.columns, x, 1, y, 1, out); break;
    case Op::asum: mkl::asum(queue, c.columns, x, 1, out); break;
    case Op::nrm2: mkl::nrm2(queue, c.columns, x, 1, out); break;
    case Op::axpby:
        queue.memcpy(out, y, c.out_size() * sizeof(float));
        mkl::axpby(queue, c.columns, value_or_pointer<float>(alpha), x, 1, value_or_pointer<float>(beta), out, 1);
        break;
    case Op::gemv:
        if (c.column_major)
            mkl::gemv(queue, transpose::trans, c.columns, c.rows, 1.0f, x, c.rows, y, 1, 0.0f, out, 1);
        else mkl::gemv(queue, transpose::nontrans, c.rows, c.columns, 1.0f, x, c.columns, y, 1, 0.0f, out, 1);
        break;
    case Op::ger:
        queue.memcpy(out, x, c.out_size() * sizeof(float));
        mkl::ger(queue, c.rows, c.columns, alpha, y, 1, y + c.rows, 1, out, c.columns);
        break;
    case Op::symv:
        mkl::symv(queue, uplo::lower, c.rows, 1.0f, x, c.columns, y, 1, 0.0f, out, 1);
        break;
    case Op::trmv:
        queue.memcpy(out, y, c.out_size() * sizeof(float));
        mkl::trmv(queue, uplo::lower, transpose::nontrans, diag::nonunit, c.rows, x, c.columns, out, 1);
        break;
    case Op::trsv:
        queue.memcpy(out, y, c.out_size() * sizeof(float));
        mkl::trsv(queue, uplo::lower, transpose::nontrans, diag::nonunit, c.rows, x, c.columns, out, 1);
        break;
    }
    queue.wait_and_throw();
}

#ifdef GEMM_HAS_ONEDNN
struct OneDnnGemv {
    OneDnnGemv(sycl::queue& q, Case c, const float* x, const float* y, float* out)
        : queue(q), engine(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())),
          stream(dnnl::sycl_interop::make_stream(engine, q)),
          descriptor(make_descriptor(engine, c)),
          primitive(descriptor), scratch(q, descriptor.scratchpad_desc().get_size()) {
        using namespace dnnl::sycl_interop;
        args.emplace(DNNL_ARG_SRC, make_memory(descriptor.src_desc(), engine, memory_kind::usm, const_cast<float*>(x)));
        args.emplace(DNNL_ARG_WEIGHTS, make_memory(descriptor.weights_desc(), engine, memory_kind::usm, const_cast<float*>(y)));
        args.emplace(DNNL_ARG_DST, make_memory(descriptor.dst_desc(), engine, memory_kind::usm, out));
        if (scratch.data())
            args.emplace(DNNL_ARG_SCRATCHPAD, make_memory(descriptor.scratchpad_desc(), engine, memory_kind::usm, scratch.data()));
    }
    static dnnl::matmul::primitive_desc make_descriptor(dnnl::engine& engine, Case c) {
        using M = dnnl::memory;
        const M::dims strides = c.column_major ? M::dims{1, c.rows} : M::dims{c.columns, 1};
        dnnl::primitive_attr attr;
        attr.set_fpmath_mode(dnnl::fpmath_mode::strict);
        attr.set_accumulation_mode(dnnl::accumulation_mode::strict);
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        return {engine, M::desc({c.rows, c.columns}, M::data_type::f32, strides),
                M::desc({c.columns, 1}, M::data_type::f32, M::format_tag::ab),
                M::desc({c.rows, 1}, M::data_type::f32, M::format_tag::ab), attr};
    }
    void run() { primitive.execute(stream, args); queue.wait_and_throw(); }
    sycl::queue& queue;
    dnnl::engine engine;
    dnnl::stream stream;
    dnnl::matmul::primitive_desc descriptor;
    dnnl::matmul primitive;
    Usm scratch;
    std::unordered_map<int, dnnl::memory> args;
};
#endif

void benchmark(const Runtime& runtime, sycl::queue& queue, Case c, std::span<Level12*> native,
               std::span<const std::string_view> names, uint64_t seed, size_t repeats, std::ostream& log) {
    const Data data(c, seed);
    const auto x_bytes = c.x_size() * sizeof(float), y_bytes = c.y_size() * sizeof(float),
               result_bytes = c.out_size() * sizeof(float);
    const std::vector<float> poison(c.out_size(), std::numeric_limits<float>::quiet_NaN());
    auto x = runtime.allocate(x_bytes), y = runtime.allocate(y_bytes), out = runtime.allocate(result_bytes);
    const auto host_x = runtime.allocate(x_bytes, AllocationKind::host);
    const auto host_y = runtime.allocate(y_bytes, AllocationKind::host);
    const auto host_out = runtime.allocate(result_bytes, AllocationKind::host);
    std::memcpy(host_x.data(), data.x.data(), x_bytes);
    std::memcpy(host_y.data(), data.y.data(), y_bytes);
    auto upload = runtime.list(), download = runtime.list(), invalidate = runtime.list();
    copy(upload, x, host_x);
    copy(upload, y, host_y);
    barrier(upload);
    close(upload);
    runtime.submit(upload);
    copy(download, host_out, out);
    close(download);
    copy(invalidate, out, host_out);
    close(invalidate);
    const auto f = [](const Buffer& b) { return static_cast<float*>(b.data()); };
    auto methods = std::vector<Method>{};
    for (size_t i = 0; i < native.size(); ++i) {
        methods.push_back({std::string(names[i]), [&, i] { invoke(*native[i], c, f(x), f(y), f(out)); },
            [&] { std::memcpy(host_out.data(), poison.data(), result_bytes); runtime.submit(invalidate); },
            [&] { runtime.submit(download); return f(host_out); }, {}, 0});
    }
    const Usm bx(queue, x_bytes), by(queue, y_bytes), bo(queue, result_bytes), bh(queue, result_bytes, true);
    queue.memcpy(bx.data(), data.x.data(), x_bytes);
    queue.memcpy(by.data(), data.y.data(), y_bytes).wait_and_throw();
    const auto vendor_poison = [&] { queue.memcpy(bo.data(), poison.data(), result_bytes).wait_and_throw(); };
    const auto vendor_read = [&] { queue.memcpy(bh.data(), bo.data(), result_bytes).wait_and_throw(); return bh.data(); };
    methods.push_back({"onemkl", [&] { invoke(queue, c, bx.data(), by.data(), bo.data()); },
                       vendor_poison, vendor_read, {}, 0});
#ifdef GEMM_HAS_ONEDNN
    std::optional<OneDnnGemv> dnnl;
    if (c.op == Op::gemv) {
        dnnl.emplace(queue, c, bx.data(), by.data(), bo.data());
        methods.push_back({"onednn-matmul", [&] { dnnl->run(); }, vendor_poison, vendor_read, {}, 0});
    }
#endif
    for (auto it = methods.begin(); it != methods.end();) {
        auto& method = *it;
        method.poison();
        try {
            method.run();
        } catch (const oneapi::mkl::unimplemented& error) {
            if (method.name != "onemkl") throw;
            queue.wait_and_throw();
            std::cerr << labels[static_cast<size_t>(c.op)] << " oneMKL unavailable on this GPU: " << error.what() << '\n';
            it = methods.erase(it);
            continue;
        }
        const auto* actual = method.read();
        for (size_t i = 0; i < c.out_size(); ++i) {
            const double absolute = std::abs(actual[i] - data.result[i]);
            const double error = absolute / (1e-5 + 1e-5 * data.scale[i]);
            if (!(error <= 1)) throw std::runtime_error(method.name + " failed the Level 1/2 output contract");
            method.scaled_error = std::max(method.scaled_error, error);
            method.absolute_error = std::max(method.absolute_error, absolute);
        }
        ++it;
    }
    Random random(seed);
    for (size_t r = 0; r < 10 + repeats; ++r) {
        for (size_t i = methods.size(); i > 1; --i) std::swap(methods[i-1], methods[random.next() % i]);
        for (auto& method : methods) {
            const auto start = Clock::now();
            method.run();
            if (r >= 10) method.samples.push_back(elapsed_ns(start));
        }
    }
    std::array<char, 256> mkl_version{};
    mkl_get_version_string(mkl_version.data(), mkl_version.size());
    for (auto& method : methods) {
        std::vector<std::string> samples;
        for (const auto value : method.samples) samples.push_back(json::number(value));
        log << json::object({{"method", json::quote(method.name)}, {"op", json::quote(labels[static_cast<size_t>(c.op)])},
            {"rows", std::to_string(c.rows)}, {"columns", std::to_string(c.columns)},
            {"column_major", json::boolean(c.column_major)}, {"seed", std::to_string(seed)},
            {"device", runtime.device().json()}, {"onemkl", json::quote(mkl_version.data())},
#ifdef GEMM_HAS_ONEDNN
            {"onednn", json::quote(std::to_string(dnnl_version()->major) + "." + std::to_string(dnnl_version()->minor) +
                                   "." + std::to_string(dnnl_version()->patch))},
#endif
            {"warmups", "10"}, {"max_scaled_error", json::number(method.scaled_error)},
            {"max_absolute_error", json::number(method.absolute_error)},
            {"median_ns", json::number(median(method.samples))}, {"samples_ns", json::array(samples)}}) << std::endl;
    }
}
}

int main(int argc, char** argv) {
    using namespace gemm;
    try {
        if (argc != 4 && (argc != 5 || std::string_view(argv[4]) != "--structured"))
            throw std::invalid_argument("usage: blas-level12-compare RESULTS_JSONL SEED REPEATS [--structured]");
        install_signal_handlers();
        const auto seed = integer(argv[2], UINT64_MAX), repeats = integer(argv[3], 10000);
        if (!repeats) throw std::invalid_argument("repeats must be positive");
        std::ofstream log(argv[1], std::ios::app);
        if (!log) throw std::runtime_error("cannot open the Level 1/2 benchmark log");
        const auto device = select_device(0x64a0, {});
        const Runtime runtime(device);
        const Compiler compiler(GEMM_OCLOC, GEMM_CACHE_DIR, std::to_string(device.ip_version), device.identity());
        const auto vendor = gemm::baselines::find_sycl_device(device);
        if (!vendor) throw Unavailable("the vendor backends could not select the native GPU");
        sycl::queue queue(*vendor, sycl::property_list{sycl::property::queue::in_order{}});
        Level12 low(runtime, compiler, {64, 256, false, 64}), medium(runtime, compiler, {128, 256, false, 128}),
            wide(runtime, compiler, {256, 512, false, 256}), immediate(runtime, compiler, {128, 256, true, 128});
        std::array<Level12*, 4> native{&low, &medium, &wide, &immediate};
        const std::array<std::string_view, 4> names{
            "queued-64-256-k64", "queued-128-256-k128", "queued-256-512-k256", "immediate-128-256-k128"};
        if (argc == 5) {
            for (const auto c : {Case{Op::ger, 128, 256}, Case{Op::ger, 1024, 1024}, Case{Op::symv, 1024, 1024},
                                 Case{Op::trmv, 1024, 1024}, Case{Op::trsv, 64, 64}, Case{Op::trsv, 256, 256},
                                 Case{Op::trsv, 512, 512}})
                benchmark(runtime, queue, c, native, names, seed, repeats, log);
            return 0;
        }
        for (const auto n : {1024U, 65536U, 1048576U, 4194304U})
            for (const auto op : {Op::dot, Op::asum, Op::nrm2, Op::axpby})
                benchmark(runtime, queue, {op, 1, n}, native, names, seed, repeats, log);
        for (const auto [rows, columns] : {std::pair{128U, 1024U}, {4096U, 1024U}, {1024U, 4096U}, {4096U, 4096U}})
            for (const bool column_major : {false, true})
                benchmark(runtime, queue, {Op::gemv, rows, columns, column_major}, native, names, seed, repeats, log);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
