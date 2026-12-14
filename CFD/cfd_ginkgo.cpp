// cfd_ginkgo.cpp — Ginkgo BiCGSTAB for the CFD momentum solve. See cfd_ginkgo.h.
//
// Written for Ginkgo v1.11.0 and tested on Ginkgo's reference executor (including an in-place
// change of the matrix values and of the inverse diagonal between two solves) and on CUDA.
// Compile with g++ -std=c++17 (not nvcc).

#include "cfd_ginkgo.h"

#include <ginkgo/ginkgo.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

using Csr = gko::matrix::Csr<double, int>;
using Dense = gko::matrix::Dense<double>;
using Diag = gko::matrix::Diagonal<double>;

struct GkoCfd {
    std::shared_ptr<gko::Executor> exec;
    std::shared_ptr<Csr> A;                 // view of the application's CSR arrays
    std::shared_ptr<Diag> D;                // view of the application's inverse diagonal
    std::shared_ptr<gko::LinOp> solver;
    std::shared_ptr<gko::log::Convergence<double>> logger;
    std::unique_ptr<Dense> b;               // view of rhs_d
    std::unique_ptr<Dense> x;               // view of x_d
};

GkoCfd* gko_cfd_init(int n, int nnz, int* rowPtr_d, int* colIdx_d, double* val_d, double* inv_diag_d,
                     const char* format, double tol, int max_iter, double* rhs_d, double* x_d)
{
    const auto t0 = std::chrono::steady_clock::now();
    auto g = new GkoCfd;
    auto ref = gko::ReferenceExecutor::create();
#ifdef R3_TEST_ON_REFERENCE  // CPU-only functional test; never define it for measurements
    g->exec = ref;
#else
    g->exec = gko::CudaExecutor::create(0, ref);
#endif
    auto exec = g->exec;
    const std::string fmt = format ? format : "csr";

    std::shared_ptr<Csr::strategy_type> strategy;  // nullptr: Ginkgo's default strategy
    if (fmt == "csr_classical") {
        strategy = std::make_shared<Csr::classical>();
    } else if (fmt != "csr") {
        fprintf(stderr, "gko_cfd_init: unknown format '%s' (use csr or csr_classical)\n", fmt.c_str());
        exit(2);
    }

    g->A = Csr::create(exec, gko::dim<2>(n, n), gko::make_array_view(exec, nnz, val_d),
                       gko::make_array_view(exec, nnz, colIdx_d),
                       gko::make_array_view(exec, n + 1, rowPtr_d), strategy);
    g->D = Diag::create(exec, n, gko::make_array_view(exec, n, inv_diag_d));

    // BiCGSTAB, stop when ||r|| <= tol * ||b|| or after max_iter iterations; the preconditioner is the
    // diagonal matrix D = inverse diagonal of A (scalar Jacobi), applied as Ginkgo applies any
    // preconditioner of its BiCGSTAB.
    auto factory = gko::solver::Bicgstab<double>::build()
                       .with_criteria(
                           gko::stop::Iteration::build().with_max_iters((gko::size_type)max_iter),
                           gko::stop::ResidualNorm<double>::build()
                               .with_baseline(gko::stop::mode::rhs_norm)
                               .with_reduction_factor(tol))
                       .with_generated_preconditioner(g->D)
                       .on(exec);
    auto solver = factory->generate(g->A);
    g->logger = gko::log::Convergence<double>::create();
    solver->add_logger(g->logger);
    g->solver = std::shared_ptr<gko::LinOp>(std::move(solver));

    g->b = Dense::create(exec, gko::dim<2>(n, 1), gko::make_array_view(exec, n, rhs_d), 1);
    g->x = Dense::create(exec, gko::dim<2>(n, 1), gko::make_array_view(exec, n, x_d), 1);

    exec->synchronize();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto ver = gko::version_info::get();
    printf("  Ginkgo %d.%d.%d (%s): BiCGSTAB + scalar Jacobi (the application's inverse diagonal), "
           "operator format %s, CSR strategy %s, tol %.1e, max_iter %d\n",
           (int)ver.core_version.major, (int)ver.core_version.minor, (int)ver.core_version.patch,
           ver.core_version.tag, fmt.c_str(), g->A->get_strategy()->get_name().c_str(), tol, max_iter);
    printf("  Ginkgo setup: %.1f ms\n", ms);
    return g;
}

int gko_cfd_solve(GkoCfd* g, int* converged)
{
    g->x->fill(0.0);                    // zero initial guess, as in the application's BiCGSTAB
    g->solver->apply(g->b, g->x);
    g->exec->synchronize();
    if (converged) *converged = g->logger->has_converged() ? 1 : 0;
    return (int)g->logger->get_num_iterations();
}

void gko_cfd_free(GkoCfd* g) { delete g; }
