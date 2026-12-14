// heat_ginkgo.h — Ginkgo CG + scalar Jacobi for the heat application.
//
// Plain C-style interface so that heat3d_gpu.cu (compiled by nvcc) does not include any Ginkgo
// header. The implementation is heat_ginkgo.cpp (compiled by g++).
#ifndef HEAT_GINKGO_H
#define HEAT_GINKGO_H

struct GkoHeat;  // opaque

// Build the operator and the solver on CUDA device 0 (the only visible device).
//   n, nnz, rowPtr, colIdx, vals : host CSR arrays of the (EHYB-reordered) matrix A — the same
//                                  arrays that cusparse_A_init receives in the cuSPARSE baseline
//   format   : "csr" (copied from the host CSR, so Ginkgo keeps the classical strategy),
//              "csr_classical", "csr_load_balance",
//              "csr_merge_path", "csr_sparselib", "ell", "sellp", "hybrid", "coo"
//   tol      : stop when ||r|| <= tol * ||b||       (same test as the paper's PCG)
//   max_iter : iteration limit
//   rhs_d, x_d : DEVICE pointers (length n) owned by the application; Ginkgo uses them in place.
//                x_d is the initial guess on entry of gko_heat_solve and the solution on exit.
GkoHeat* gko_heat_init(int n, int nnz, const int* rowPtr, const int* colIdx, const double* vals,
                       const char* format, double tol, int max_iter, double* rhs_d, double* x_d);

// Solve A x = rhs. Returns the number of CG iterations; *converged is 1 if the stop test was met.
int gko_heat_solve(GkoHeat* g, int* converged);

void gko_heat_free(GkoHeat* g);

#endif
