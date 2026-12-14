// heat_ginkgo.cpp — Ginkgo CG + scalar Jacobi for the heat application. See heat_ginkgo.h.
//
// Written for Ginkgo v1.11.0
// (commit 4c77a5d826bd1597fd093f39c47688f8cc735690). Compile with g++ -std=c++17 (not nvcc).

#include "heat_ginkgo.h"

#include <ginkgo/ginkgo.hpp>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

using Csr = gko::matrix::Csr<double, int>;
using Dense = gko::matrix::Dense<double>;

struct GkoHeat {
    std::shared_ptr<gko::Executor> exec;
    std::shared_ptr<gko::LinOp> A;          // operator used by CG (the chosen format)
    std::shared_ptr<gko::LinOp> solver;
    std::shared_ptr<gko::log::Convergence<double>> logger;
    std::unique_ptr<Dense> b;               // view of rhs_d
    std::unique_ptr<Dense> x;               // view of x_d
};

GkoHeat* gko_heat_init(int n, int nnz, const int* rowPtr, const int* colIdx, const double* vals,
                       const char* format, double tol, int max_iter, double* rhs_d, double* x_d)
{
    auto g = new GkoHeat;
    auto ref = gko::ReferenceExecutor::create();
#ifdef R3_TEST_ON_REFERENCE  // CPU-only functional test; never define it for measurements
    g->exec = ref;
#else
    g->exec = gko::CudaExecutor::create(0, ref);
#endif
    auto exec = g->exec;
    const std::string fmt = format ? format : "csr";

    // Host CSR (copied), sorted by column index, then moved to the device.
    auto A_host = Csr::create(ref, gko::dim<2>(n, n), (gko::size_type)nnz);
    for (int i = 0; i <= n; i++) A_host->get_row_ptrs()[i] = rowPtr[i];
    for (int k = 0; k < nnz; k++) {
        A_host->get_col_idxs()[k] = colIdx[k];
        A_host->get_values()[k] = vals[k];
    }
    A_host->sort_by_column_index();

    // CSR copy on the device: always used to generate the scalar Jacobi preconditioner, so the
    // preconditioner is identical for every operator format.
    std::shared_ptr<Csr> A_csr = Csr::create(exec);
    A_csr->copy_from(A_host);

    if (fmt == "csr") {
        g->A = A_csr;
    } else if (fmt == "csr_classical" || fmt == "csr_load_balance" || fmt == "csr_merge_path" ||
               fmt == "csr_sparselib") {
        std::shared_ptr<Csr::strategy_type> s;
        if (fmt == "csr_classical") s = std::make_shared<Csr::classical>();
        else if (fmt == "csr_load_balance")
#ifdef R3_TEST_ON_REFERENCE
            s = std::make_shared<Csr::classical>();
#else
            s = std::make_shared<Csr::load_balance>(
                std::static_pointer_cast<const gko::CudaExecutor>(exec));
#endif
        else if (fmt == "csr_merge_path") s = std::make_shared<Csr::merge_path>();
        else s = std::make_shared<Csr::sparselib>();
        auto m = Csr::create(exec, s);
        m->copy_from(A_host);
        g->A = std::shared_ptr<gko::LinOp>(std::move(m));
    } else if (fmt == "ell") {
        auto m = gko::matrix::Ell<double, int>::create(exec);
        A_host->convert_to(m);
        g->A = std::shared_ptr<gko::LinOp>(std::move(m));
    } else if (fmt == "sellp") {
        auto m = gko::matrix::Sellp<double, int>::create(exec);
        A_host->convert_to(m);
        g->A = std::shared_ptr<gko::LinOp>(std::move(m));
    } else if (fmt == "hybrid") {
        auto m = gko::matrix::Hybrid<double, int>::create(exec);
        A_host->convert_to(m);
        g->A = std::shared_ptr<gko::LinOp>(std::move(m));
    } else if (fmt == "coo") {
        auto m = gko::matrix::Coo<double, int>::create(exec);
        A_host->convert_to(m);
        g->A = std::shared_ptr<gko::LinOp>(std::move(m));
    } else {
        fprintf(stderr, "gko_heat_init: unknown format '%s'\n", fmt.c_str());
        exit(2);
    }

    // Scalar Jacobi (block size 1) generated from the CSR matrix.
    std::shared_ptr<gko::LinOp> jacobi = gko::preconditioner::Jacobi<double, int>::build()
                                             .with_max_block_size(1u)
                                             .on(exec)
                                             ->generate(A_csr);

    // CG, stop when ||r|| <= tol * ||b|| or after max_iter iterations.
    auto factory = gko::solver::Cg<double>::build()
                       .with_criteria(
                           gko::stop::Iteration::build().with_max_iters(
                               (gko::size_type)max_iter),
                           gko::stop::ResidualNorm<double>::build()
                               .with_baseline(gko::stop::mode::rhs_norm)
                               .with_reduction_factor(tol))
                       .with_generated_preconditioner(jacobi)
                       .on(exec);
    auto solver = factory->generate(g->A);
    g->logger = gko::log::Convergence<double>::create();
    solver->add_logger(g->logger);
    g->solver = std::shared_ptr<gko::LinOp>(std::move(solver));

    // Views of the application's device vectors (no copy, no ownership).
    g->b = Dense::create(exec, gko::dim<2>(n, 1), gko::make_array_view(exec, n, rhs_d), 1);
    g->x = Dense::create(exec, gko::dim<2>(n, 1), gko::make_array_view(exec, n, x_d), 1);

    exec->synchronize();
    auto ver = gko::version_info::get();
    printf("  Ginkgo %d.%d.%d (%s): CG + scalar Jacobi, operator format %s, tol %.1e, max_iter %d\n",
           (int)ver.core_version.major, (int)ver.core_version.minor, (int)ver.core_version.patch,
           ver.core_version.tag, fmt.c_str(), tol, max_iter);
    return g;
}

int gko_heat_solve(GkoHeat* g, int* converged)
{
    g->solver->apply(g->b, g->x);
    g->exec->synchronize();
    if (converged) *converged = g->logger->has_converged() ? 1 : 0;
    return (int)g->logger->get_num_iterations();
}

void gko_heat_free(GkoHeat* g) { delete g; }
