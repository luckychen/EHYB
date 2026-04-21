// bicgstab_solver.h — Preconditioned BiCGSTAB solver interface
// For non-symmetric matrices (Oseen system A = H + C(u^n))
// EHYB + diagonal (Jacobi) preconditioner, with cuSPARSE comparison

#ifndef BICGSTAB_SOLVER_H
#define BICGSTAB_SOLVER_H

#include <cublas_v2.h>
#include <cusparse.h>
#include "spmv.h"

typedef struct {
    int    iterations;
    double residual_norm;     // Final ||r|| / ||b||
    double solve_time_ms;     // Total BiCGSTAB time (excluding setup)
    double spmv_time_ms;      // Cumulative time in SpMV (2 SpMVs per iter)
    double precond_time_ms;   // Cumulative time in preconditioner
    double blas_time_ms;
} BiCGSTABResult;

// Preconditioned BiCGSTAB (diagonal / Jacobi preconditioner).
// All vectors in REORDERED space. x_d is initial guess (usually 0),
// overwritten with the solution.
BiCGSTABResult bicgstab_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol,
    int sizeER);

// BiCGSTAB with cuSPARSE CSR SpMV (same diagonal preconditioner).
BiCGSTABResult bicgstab_solve_cusparse(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol);

#endif // BICGSTAB_SOLVER_H
