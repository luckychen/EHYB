// gko_spmv.cpp — Ginkgo SpMV on the CUDA executor.
//
// Written for Ginkgo v1.11.0 (commit 4c77a5d826bd1597fd093f39c47688f8cc735690).
// Build: reproduce/build.sh; run: see the top-level README.
//
// Same protocol as r2_bench:
//   input vector  x[j] = ((j*17+3) mod 257 - 128) / 128        (fill_signed in r2_bench.cu)
//   check         |y - y_ref| <= 1e-12 * s_i + 1e-14 * s_max   (long-double CPU reference)
//   timing        50 warm-up calls, 11 batches of 1000 calls (200 if a call takes > 0.5 ms),
//                 executor synchronised at batch boundaries, median of the batch means
//
// Usage:
//   gko_spmv --matrix <file.mtx> --name <name> --expect-uuid <GPU-...> --output <file.json>
//            [--rotate k]        rotate the variant order left by 3*k (use k = 0, 1, 2)
//            [--variants a,b,c]  run only these variants

#include <ginkgo/ginkgo.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// R3_TEST_ON_REFERENCE: CPU-only functional test (Reference executor, no device
// guard, no executor-specific CSR strategies). Never define it for measurements.
#ifndef R3_TEST_ON_REFERENCE
#include <cuda_runtime.h>
#endif

using Csr = gko::matrix::Csr<double, int>;
using Ell = gko::matrix::Ell<double, int>;
using Sellp = gko::matrix::Sellp<double, int>;
using Hybrid = gko::matrix::Hybrid<double, int>;
using Coo = gko::matrix::Coo<double, int>;
using Dense = gko::matrix::Dense<double>;
using MatData = gko::matrix_data<double, int>;

static double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Returns "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" of logical device 0 and the number of
// visible devices. The process must see exactly one device and it must be the expected one.
static std::string device_uuid(int* ndev, std::string* dev_name)
{
#ifndef R3_TEST_ON_REFERENCE
    *ndev = 0;
    if (cudaGetDeviceCount(ndev) != cudaSuccess) return "unknown";
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return "unknown";
    *dev_name = p.name;
    const unsigned char* b = (const unsigned char*)p.uuid.bytes;
    char buf[64];
    snprintf(buf, sizeof(buf),
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
             b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return buf;
#else
    *ndev = 1;
    *dev_name = "syntax-check";
    return "unchecked";
#endif
}

static double median_of(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    size_t m = v.size();
    return (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

struct Result {
    std::string name;
    std::string status = "NOT_RUN";  // OK | CHECK_FAILED | FAILED
    std::string message;
    double setup_ms = 0, check_max_frac = 0, check_max_abs = 0;
    double ms_median = 0, ms_min = 0, ms_max = 0, gflops = 0;
    int calls_per_batch = 0;
    std::vector<double> batch_ms;
};

int main(int argc, char** argv)
{
    std::string matrix, name = "matrix", expect_uuid, output, only;
    int rotate = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--matrix") matrix = next();
        else if (a == "--name") name = next();
        else if (a == "--expect-uuid") expect_uuid = next();
        else if (a == "--output") output = next();
        else if (a == "--rotate") rotate = atoi(next().c_str());
        else if (a == "--variants") only = next();
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (matrix.empty() || expect_uuid.empty() || output.empty()) {
        fprintf(stderr, "usage: gko_spmv --matrix F --name N --expect-uuid U --output J "
                        "[--rotate k] [--variants a,b]\n");
        return 2;
    }

    // ---- device guard: exactly one visible device, and it is the expected one
    int ndev = 0;
    std::string dev_name;
    std::string uuid = device_uuid(&ndev, &dev_name);
#ifndef R3_TEST_ON_REFERENCE
    if (ndev != 1 || uuid != expect_uuid) {
        fprintf(stderr, "DEVICE GUARD FAILED: visible devices=%d uuid=%s expected=%s\n",
                ndev, uuid.c_str(), expect_uuid.c_str());
        return 3;
    }
#endif
    printf("device: %s  %s\n", dev_name.c_str(), uuid.c_str());

    auto ref = gko::ReferenceExecutor::create();
#ifdef R3_TEST_ON_REFERENCE
    std::shared_ptr<gko::Executor> exec = ref;
#else
    auto exec = gko::CudaExecutor::create(0, ref);
#endif

    // ---- read the matrix (symmetric files are expanded to both triangles by Ginkgo)
    std::ifstream in(matrix);
    if (!in) { fprintf(stderr, "cannot open %s\n", matrix.c_str()); return 4; }
    double t_read = now_ms();
    MatData data = gko::read_raw<double, int>(in);
    data.sort_row_major();
    t_read = now_ms() - t_read;
    const long long n = (long long)data.size[0];
    const long long nnz = (long long)data.nonzeros.size();
    if (data.size[0] != data.size[1]) { fprintf(stderr, "matrix is not square\n"); return 4; }
    printf("matrix %s: n=%lld nnz=%lld (read %.0f ms)\n", name.c_str(), n, nnz, t_read);

    // ---- input vector and long-double reference
    std::vector<double> xh(n);
    for (long long j = 0; j < n; j++)
        xh[j] = (double)((int64_t)(((uint64_t)j * 17u + 3u) % 257u) - 128) / 128.0;
    std::vector<long double> y_ref(n, 0.0L), s_row(n, 0.0L);
    for (const auto& e : data.nonzeros) {
        long double p = (long double)e.value * (long double)xh[e.column];
        y_ref[e.row] += p;
        s_row[e.row] += fabsl(p);
    }
    long double s_max = 0;
    for (long long r = 0; r < n; r++) s_max = std::max(s_max, s_row[r]);

    auto x_host = Dense::create(ref, gko::dim<2>(n, 1));
    for (long long j = 0; j < n; j++) x_host->at(j, 0) = xh[j];
    auto x = gko::clone(exec, x_host);
    auto y = Dense::create(exec, gko::dim<2>(n, 1));

    // ---- variants
    struct Variant { std::string name; std::function<std::shared_ptr<gko::LinOp>()> make; };
    std::vector<Variant> variants = {
        {"GKO_CSR_default", [&] { auto m = Csr::create(exec); m->read(data);
                                  return std::shared_ptr<gko::LinOp>(std::move(m)); }},
        {"GKO_CSR_classical", [&] { auto m = Csr::create(exec, std::make_shared<Csr::classical>());
                                    m->read(data); return std::shared_ptr<gko::LinOp>(std::move(m)); }},
#ifndef R3_TEST_ON_REFERENCE
        {"GKO_CSR_load_balance", [&] { auto m = Csr::create(exec, std::make_shared<Csr::load_balance>(exec));
                                       m->read(data); return std::shared_ptr<gko::LinOp>(std::move(m)); }},
#endif
        {"GKO_CSR_merge_path", [&] { auto m = Csr::create(exec, std::make_shared<Csr::merge_path>());
                                     m->read(data); return std::shared_ptr<gko::LinOp>(std::move(m)); }},
        {"GKO_CSR_sparselib", [&] { auto m = Csr::create(exec, std::make_shared<Csr::sparselib>());
                                    m->read(data); return std::shared_ptr<gko::LinOp>(std::move(m)); }},
#ifndef R3_TEST_ON_REFERENCE
        {"GKO_CSR_automatical", [&] { auto m = Csr::create(exec, std::make_shared<Csr::automatical>(exec));
                                      m->read(data); return std::shared_ptr<gko::LinOp>(std::move(m)); }},
#endif
        {"GKO_ELL", [&] { auto m = Ell::create(exec); m->read(data);
                          return std::shared_ptr<gko::LinOp>(std::move(m)); }},
        {"GKO_SELLP", [&] { auto m = Sellp::create(exec); m->read(data);
                            return std::shared_ptr<gko::LinOp>(std::move(m)); }},
        {"GKO_HYBRID", [&] { auto m = Hybrid::create(exec); m->read(data);
                             return std::shared_ptr<gko::LinOp>(std::move(m)); }},
        {"GKO_COO", [&] { auto m = Coo::create(exec); m->read(data);
                          return std::shared_ptr<gko::LinOp>(std::move(m)); }},
    };
    if (!only.empty()) {
        std::vector<Variant> keep;
        std::string list = "," + only + ",";
        for (auto& v : variants)
            if (list.find("," + v.name + ",") != std::string::npos) keep.push_back(v);
        variants.swap(keep);
    }
    if (!variants.empty()) {
        int r = ((rotate * 3) % (int)variants.size() + (int)variants.size()) % (int)variants.size();
        std::rotate(variants.begin(), variants.begin() + r, variants.end());
    }

    std::vector<Result> results;
    for (auto& v : variants) {
        Result res;
        res.name = v.name;
        try {
            double t0 = now_ms();
            std::shared_ptr<gko::LinOp> A = v.make();
            exec->synchronize();
            res.setup_ms = now_ms() - t0;

            // correctness check (y is pre-filled with NaN so an untouched row is detected)
            y->fill(std::numeric_limits<double>::quiet_NaN());
            A->apply(x, y);
            exec->synchronize();
            auto y_host = gko::clone(ref, y);
            const double* yh = y_host->get_const_values();
            bool pass = true;
            for (long long r = 0; r < n; r++) {
                if (!std::isfinite(yh[r])) { pass = false; continue; }
                long double err = fabsl((long double)yh[r] - y_ref[r]);
                long double allow = 1e-12L * s_row[r] + 1e-14L * s_max;
                res.check_max_abs = std::max(res.check_max_abs, (double)err);
                if (allow > 0) res.check_max_frac = std::max(res.check_max_frac, (double)(err / allow));
                if (err > allow) pass = false;
            }
            if (!pass) {
                res.status = "CHECK_FAILED";
                results.push_back(res);
                printf("%-22s CHECK_FAILED max_frac=%.3g\n", v.name.c_str(), res.check_max_frac);
                continue;
            }

            // warm-up and batch size
            for (int i = 0; i < 50; i++) A->apply(x, y);
            exec->synchronize();
            double te = now_ms();
            for (int i = 0; i < 20; i++) A->apply(x, y);
            exec->synchronize();
            double est = (now_ms() - te) / 20.0;
            res.calls_per_batch = (est > 0.5) ? 200 : 1000;

            for (int b = 0; b < 11; b++) {
                exec->synchronize();
                double tb = now_ms();
                for (int i = 0; i < res.calls_per_batch; i++) A->apply(x, y);
                exec->synchronize();
                res.batch_ms.push_back((now_ms() - tb) / res.calls_per_batch);
            }
            res.ms_median = median_of(res.batch_ms);
            res.ms_min = *std::min_element(res.batch_ms.begin(), res.batch_ms.end());
            res.ms_max = *std::max_element(res.batch_ms.begin(), res.batch_ms.end());
            res.gflops = 2.0 * (double)nnz / (res.ms_median * 1e-3) / 1e9;
            res.status = "OK";
            printf("%-22s OK  %.5f ms/call  %.1f GFLOPS  (setup %.0f ms, check max_frac %.3g)\n",
                   v.name.c_str(), res.ms_median, res.gflops, res.setup_ms, res.check_max_frac);
        } catch (const std::exception& e) {
            res.status = "FAILED";
            res.message = e.what();
            for (auto& c : res.message) if (c == '"' || c == '\\' || c == '\n') c = ' ';
            printf("%-22s FAILED: %s\n", v.name.c_str(), res.message.c_str());
        }
        results.push_back(res);
        fflush(stdout);
    }

    // ---- JSON
    FILE* J = fopen(output.c_str(), "w");
    if (!J) { fprintf(stderr, "cannot write %s\n", output.c_str()); return 5; }
    auto ver = gko::version_info::get();
    fprintf(J, "{\n  \"driver\": \"gko_spmv\",\n  \"ginkgo_version\": \"%d.%d.%d\",\n  \"ginkgo_tag\": \"%s\",\n",
            (int)ver.core_version.major, (int)ver.core_version.minor, (int)ver.core_version.patch,
            ver.core_version.tag);
    fprintf(J, "  \"device_name\": \"%s\",\n  \"device_uuid\": \"%s\",\n", dev_name.c_str(), uuid.c_str());
    fprintf(J, "  \"matrix\": \"%s\",\n  \"path\": \"%s\",\n  \"n\": %lld,\n  \"nnz\": %lld,\n  \"rotate\": %d,\n",
            name.c_str(), matrix.c_str(), n, nnz, rotate);
    fprintf(J, "  \"variants\": [\n");
    for (size_t i = 0; i < results.size(); i++) {
        const Result& r = results[i];
        fprintf(J, "    {\"name\": \"%s\", \"status\": \"%s\", \"message\": \"%s\", \"setup_ms\": %.3f, "
                   "\"check_max_frac\": %.6g, \"check_max_abs\": %.6g, \"calls_per_batch\": %d, "
                   "\"ms_median\": %.9g, \"ms_min\": %.9g, \"ms_max\": %.9g, \"gflops\": %.6g, \"batch_ms\": [",
                r.name.c_str(), r.status.c_str(), r.message.c_str(), r.setup_ms, r.check_max_frac,
                r.check_max_abs, r.calls_per_batch, r.ms_median, r.ms_min, r.ms_max, r.gflops);
        for (size_t b = 0; b < r.batch_ms.size(); b++)
            fprintf(J, "%s%.9g", b ? ", " : "", r.batch_ms[b]);
        fprintf(J, "]}%s\n", (i + 1 < results.size()) ? "," : "");
    }
    fprintf(J, "  ]\n}\n");
    fclose(J);
    return 0;
}
