// pcg_solver.h — Preconditioned Conjugate Gradient solver interface
// EHYB + diagonal (Jacobi) preconditioner, with cuSPARSE comparison

#ifndef PCG_SOLVER_H
#define PCG_SOLVER_H

#include <cublas_v2.h>
#include <cusparse.h>
#include "spmv.h"

typedef struct {
    int    iterations;
    double residual_norm;     // Final ||r|| / ||b||
    double solve_time_ms;     // Total PCG time (excluding setup)
    double spmv_time_ms;      // Cumulative time in SpMV
    double precond_time_ms;   // Cumulative time in preconditioner
    double blas_time_ms;      // Cumulative time in dot/axpy/etc
} PCGResult;

// Preconditioned CG (diagonal / Jacobi preconditioner).
// All vectors must be in REORDERED space. x_d is the initial guess (usually 0)
// and is overwritten with the solution.
PCGResult pcg_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol,
    int sizeER);

// Unpreconditioned CG (same EHYB SpMV, no preconditioner).
PCGResult cg_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol);

// Float PCG (diagonal preconditioner) using float EHYB SpMV.
// All CG vectors and arithmetic are float; result struct uses double.
PCGResult pcg_solve_ehyb_float(
    matrixEHYBf*  ehybf_d,
    const float*  inv_diag_d,
    const float*  b_d,
    float*        x_d,
    int dim, int max_iter, double tol);

// PCG with cuSPARSE CSR SpMV for comparison (same diagonal preconditioner).
// rowPtr/colIdx/values are the REORDERED CSR matrix on host; they are
// uploaded to device internally.
PCGResult pcg_solve_cusparse(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol);

// Float PCG with cuSPARSE CSR SpMV (float precision throughout).
// values are double on host, converted to float internally.
PCGResult pcg_solve_cusparse_float(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const float*  inv_diag_d,
    const float*  b_d,
    float*        x_d,
    int dim, int max_iter, double tol);

#endif // PCG_SOLVER_H
