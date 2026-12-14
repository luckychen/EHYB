// cfd_ginkgo.h — Ginkgo BiCGSTAB for the momentum (Oseen) solve of the CFD application.
//
// Plain C-style interface so that navier_helmet_cusparse.cu (compiled by nvcc) does not include any
// Ginkgo header. The implementation is cfd_ginkgo.cpp (compiled by g++).
//
// Ginkgo works IN PLACE on the application's device arrays; nothing is copied:
//   - the CSR arrays of the momentum matrix A (row pointers, column indices, values). The assembly
//     kernels of the application overwrite the values every kA steps; Ginkgo reads the new values at
//     the next solve, so the matrix update is the application's CSR assembly and nothing else;
//   - the inverse diagonal of A, which the application recomputes after every assembly. Ginkgo applies
//     it as a diagonal matrix: scalar Jacobi, the same preconditioner as the application's BiCGSTAB.
#ifndef CFD_GINKGO_H
#define CFD_GINKGO_H

struct GkoCfd;  // opaque

// Build the operator and the solver on CUDA device 0 (the only visible device).
//   n, nnz                       : size of A
//   rowPtr_d, colIdx_d, val_d    : DEVICE CSR arrays of A (32-bit indices, zero based), owned by the application
//   inv_diag_d                   : DEVICE array of length n with 1 / diag(A), owned by the application
//   format   : "csr"            Ginkgo's default CSR strategy (automatical on CUDA)
//              "csr_classical"  Ginkgo's classical CSR strategy
//   tol      : stop when ||r|| <= tol * ||b||   (the application's BiCGSTAB test)
//   max_iter : iteration limit                   (the application's -mi value)
//   rhs_d, x_d : DEVICE vectors of length n, owned by the application. gko_cfd_solve sets x_d to zero
//                and then solves (zero initial guess, as the application's BiCGSTAB does).
// Prints one line that starts with "  Ginkgo " (version, solver, format, strategy, tol, max_iter) and one
// line "  Ginkgo setup: <ms> ms".
GkoCfd* gko_cfd_init(int n, int nnz, int* rowPtr_d, int* colIdx_d, double* val_d, double* inv_diag_d,
                     const char* format, double tol, int max_iter, double* rhs_d, double* x_d);

// Solve A x = rhs with the current values of A and inv_diag. Returns the number of BiCGSTAB iterations;
// *converged is 1 if the residual test was met (0 if the iteration limit stopped it).
int gko_cfd_solve(GkoCfd* g, int* converged);

void gko_cfd_free(GkoCfd* g);

#endif
