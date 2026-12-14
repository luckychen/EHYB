// cusparse_spmv.h — Comprehensive cuSPARSE SpMV Wrapper Header
// Phase 6.2 GPU_testbench

#ifndef CUSPARSE_SPMV_H
#define CUSPARSE_SPMV_H

#include <cuda_runtime.h>
#include <cusparse.h>
#include <stdbool.h>

// Constants for SpMV
static const double ONE = 1.0;
static const double ZERO = 0.0;

typedef struct {
    double time_ms;          // Average time per iteration (ms)
    double gflops;           // Achieved GFLOPS
    double *result;          // Output vector (host memory)
    const char *name;        // "CSR_ALG1", "CSR_ALG2", etc.
    const char *format_name; // Format name for display
    double max_error;        // Maximum error vs reference
    bool passed;             // Correctness check passed
    int index;               // Index in results array
    double preproc_ms;       // Preprocessing time (format conversion)
} spmv_result_t;

// CSR SpMV benchmark
spmv_result_t cusparse_csr_bench(int dim, int nnz,
                                  int *rowPtr, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, cusparseSpMVAlg_t alg);

// COO SpMV benchmark
spmv_result_t cusparse_coo_bench(int dim, int nnz,
                                  int *rowI, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, cusparseSpMVAlg_t alg);

// BSR SpMV benchmark (real BSR format with block conversion)
spmv_result_t cusparse_bsr_bench(int dim, int nnz,
                                  int *rowPtr, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, int blockSize);

// SELL (Sliced ELLPACK) SpMV benchmark
spmv_result_t cusparse_sell_bench(int dim, int nnz,
                                   int *rowPtr, int *colIdx, double *values,
                                   double *x, double *y_ref,
                                   int max_iter, int sliceSize);

// Comprehensive benchmark: test all configurations
// Returns array of results, sets *count to number of results
spmv_result_t* cusparse_benchmark_all(int dim, int nnz,
                                       int *rowPtr, int *colIdx, double *values,
                                       int *rowI,  // COO row indices (can be NULL)
                                       double *x, double *y_ref,
                                       int max_iter, int *result_count);

// Free result array
void cusparse_free_results(spmv_result_t *results, int count);

// Sort results by performance (GFLOPS descending)
void cusparse_sort_results(spmv_result_t *results, int count);

// Float (FP32) CSR SpMV benchmark — returns the best cuSPARSE CSR float result.
// result.result contains the float output (cast to double for comparison).
spmv_result_t cusparse_benchmark_float_best(int dim, int nnz,
                                              int *rowPtr, int *colIdx, double *values,
                                              double *x, double *y_ref,
                                              int max_iter);

#endif // CUSPARSE_SPMV_H