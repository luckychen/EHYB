// cusparse_spmv.cu — Comprehensive cuSPARSE SpMV Wrapper
// Phase 6.2 GPU_testbench
// Tests ALL cuSPARSE formats: CSR, COO, SELL (Sliced ELLPACK)

#include "cusparse_spmv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <vector>
#include <algorithm>
#include <omp.h>

// Helper to create dense vector
static cusparseStatus_t createDenseVec(cusparseDnVecDescr_t *vec,
                                        double *data, int size)
{
    return cusparseCreateDnVec(vec, size, data, CUDA_R_64F);
}

// Helper to get time in milliseconds
static double get_time_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

// CSR to SELL (Sliced ELLPACK) converter
struct SELLMatrix {
    int rows;
    int cols;
    int nnz;
    int sliceSize;
    int numSlices;
    std::vector<int> slicePtr;     // offset of each slice
    std::vector<int> sliceNNZ;     // max nnz per row per slice
    std::vector<int> colIdx;
    std::vector<double> values;
};

static SELLMatrix csr_to_sell(
    int rows,
    int cols,
    const int *csrRowPtr,
    const int *csrColIdx,
    const double *csrVal,
    int sliceSize)
{
    SELLMatrix sell;
    sell.rows = rows;
    sell.cols = cols;
    sell.nnz  = csrRowPtr[rows];
    sell.sliceSize = sliceSize;

    int numSlices = (rows + sliceSize - 1) / sliceSize;
    sell.numSlices = numSlices;

    sell.slicePtr.resize(numSlices + 1);
    sell.sliceNNZ.resize(numSlices);

    // Step 1: compute max nnz per row inside each slice
    #pragma omp parallel for
    for (int s = 0; s < numSlices; s++) {
        int startRow = s * sliceSize;
        int endRow   = std::min(startRow + sliceSize, rows);

        int maxnnz = 0;
        for (int r = startRow; r < endRow; r++) {
            int rownnz = csrRowPtr[r+1] - csrRowPtr[r];
            if (rownnz > maxnnz) maxnnz = rownnz;
        }
        sell.sliceNNZ[s] = maxnnz;
    }

    // Step 2: compute slice offsets
    sell.slicePtr[0] = 0;
    for (int s = 0; s < numSlices; s++) {
        sell.slicePtr[s+1] = sell.slicePtr[s] + sell.sliceNNZ[s] * sliceSize;
    }

    int totalSellNNZ = sell.slicePtr[numSlices];
    sell.colIdx.resize(totalSellNNZ, -1);
    sell.values.resize(totalSellNNZ, 0.0);

    // Step 3: fill SELL data (column-major within each slice)
    #pragma omp parallel for
    for (int s = 0; s < numSlices; s++) {
        int startRow = s * sliceSize;
        int sliceOffset = sell.slicePtr[s];

        for (int r = 0; r < sliceSize; r++) {
            int globalRow = startRow + r;
            if (globalRow >= rows) continue;

            int rowStart = csrRowPtr[globalRow];
            int rowEnd   = csrRowPtr[globalRow+1];
            int rowNNZ   = rowEnd - rowStart;

            for (int j = 0; j < rowNNZ; j++) {
                int idx = sliceOffset + j * sliceSize + r;
                sell.colIdx[idx] = csrColIdx[rowStart + j];
                sell.values[idx] = csrVal[rowStart + j];
            }
        }
    }

    return sell;
}

// Generic SpMV benchmark using CUDA events
static spmv_result_t run_spmv_benchmark(cusparseHandle_t handle,
                                         cusparseSpMatDescr_t mat,
                                         cusparseDnVecDescr_t vecX,
                                         cusparseDnVecDescr_t vecY,
                                         double *x_dev, double *y_dev,
                                         double *y_host,
                                         int dim, int nnz,
                                         const char *name,
                                         cusparseSpMVAlg_t alg,
                                         int iterations)
{
    spmv_result_t result;
    result.name = name;
    result.time_ms = 0;
    result.gflops = 0;
    result.result = (double*)malloc(dim * sizeof(double));
    result.passed = false;
    result.format_name = name;
    result.max_error = 0;
    result.preproc_ms = 0;

    // Allocate buffer
    size_t bufferSize;
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &ONE, mat, vecX, &ZERO, vecY,
                            CUDA_R_64F, alg, &bufferSize);

    void *buffer = NULL;
    cudaMalloc(&buffer, bufferSize);

    // Warmup (10 iterations)
    for (int i = 0; i < 10; i++) {
        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &ONE, mat, vecX, &ZERO, vecY,
                     CUDA_R_64F, alg, buffer);
    }
    cudaDeviceSynchronize();

    // Timing with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++) {
        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &ONE, mat, vecX, &ZERO, vecY,
                     CUDA_R_64F, alg, buffer);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    result.time_ms = (double)ms / iterations;

    // Copy result back (directly into result.result, not y_host, to avoid
    // overwriting the caller's reference vector)
    cudaMemcpy(result.result, y_dev, dim * sizeof(double), cudaMemcpyDeviceToHost);

    // Calculate GFLOPS: 2 * nnz FLOPs per SpMV
    result.gflops = (2.0 * nnz * iterations) / (ms * 1e6);

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(buffer);

    result.passed = true;
    return result;
}

// CSR benchmark
spmv_result_t cusparse_csr_bench(int dim, int nnz,
                                  int *rowPtr, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, cusparseSpMVAlg_t alg)
{
    spmv_result_t result;
    result.name = "UNKNOWN";
    result.passed = false;

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Allocate device memory
    int *d_rowPtr, *d_colIdx;
    double *d_values, *d_x, *d_y;
    cudaMalloc(&d_rowPtr, (dim + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, nnz * sizeof(int));
    cudaMalloc(&d_values, nnz * sizeof(double));
    cudaMalloc(&d_x, dim * sizeof(double));
    cudaMalloc(&d_y, dim * sizeof(double));

    // Copy to device
    cudaMemcpy(d_rowPtr, rowPtr, (dim + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values, nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, dim * sizeof(double), cudaMemcpyHostToDevice);

    // Create CSR matrix descriptor
    cusparseSpMatDescr_t mat;
    cusparseCreateCsr(&mat, dim, dim, nnz,
                      d_rowPtr, d_colIdx, d_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);

    cusparseDnVecDescr_t vecX, vecY;
    createDenseVec(&vecX, d_x, dim);
    createDenseVec(&vecY, d_y, dim);

    const char *alg_name = (alg == CUSPARSE_SPMV_CSR_ALG1) ? "CSR_ALG1" : "CSR_ALG2";

    // Run benchmark
    result = run_spmv_benchmark(handle, mat, vecX, vecY, d_x, d_y,
                                y_ref, dim, nnz, alg_name, alg, max_iter);

    // Verify
    double max_diff = 0;
    for (int i = 0; i < dim; i++) {
        double diff = fabs(result.result[i] - y_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    result.max_error = max_diff;
    result.passed = (max_diff < 1e-6);

    // Cleanup
    cusparseDestroySpMat(mat);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);
    cusparseDestroy(handle);

    return result;
}

// COO benchmark
spmv_result_t cusparse_coo_bench(int dim, int nnz,
                                  int *rowI, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, cusparseSpMVAlg_t alg)
{
    spmv_result_t result;
    result.name = "UNKNOWN";
    result.passed = false;

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Allocate device memory
    int *d_rowI, *d_colIdx;
    double *d_values, *d_x, *d_y;
    cudaMalloc(&d_rowI, nnz * sizeof(int));
    cudaMalloc(&d_colIdx, nnz * sizeof(int));
    cudaMalloc(&d_values, nnz * sizeof(double));
    cudaMalloc(&d_x, dim * sizeof(double));
    cudaMalloc(&d_y, dim * sizeof(double));

    // Copy to device
    cudaMemcpy(d_rowI, rowI, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values, nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, dim * sizeof(double), cudaMemcpyHostToDevice);

    // Create COO matrix descriptor
    cusparseSpMatDescr_t mat;
    cusparseCreateCoo(&mat, dim, dim, nnz,
                      d_rowI, d_colIdx, d_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);

    cusparseDnVecDescr_t vecX, vecY;
    createDenseVec(&vecX, d_x, dim);
    createDenseVec(&vecY, d_y, dim);

    const char *alg_name = (alg == CUSPARSE_SPMV_COO_ALG1) ? "COO_ALG1" : "COO_ALG2";

    // Run benchmark
    result = run_spmv_benchmark(handle, mat, vecX, vecY, d_x, d_y,
                                y_ref, dim, nnz, alg_name, alg, max_iter);

    // Verify
    double max_diff = 0;
    for (int i = 0; i < dim; i++) {
        double diff = fabs(result.result[i] - y_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    result.max_error = max_diff;
    result.passed = (max_diff < 1e-6);

    // Cleanup
    cusparseDestroySpMat(mat);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_rowI);
    cudaFree(d_colIdx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);
    cusparseDestroy(handle);

    return result;
}

// BSR (Block Sparse Row) benchmark with proper CSR to BSR conversion
spmv_result_t cusparse_bsr_bench(int dim, int nnz,
                                  int *rowPtr, int *colIdx, double *values,
                                  double *x, double *y_ref,
                                  int max_iter, int blockSize)
{
    spmv_result_t result;
    char name_buf[32];
    snprintf(name_buf, sizeof(name_buf), "BSR_%dx%d", blockSize, blockSize);
    result.name = strdup(name_buf);
    result.passed = false;
    result.result = (double*)malloc(dim * sizeof(double));
    result.preproc_ms = 0;

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Check if dimension is divisible by blockSize
    if (dim % blockSize != 0) {
        printf("  Warning: dim=%d not divisible by blockSize=%d, skipping BSR_%dx%d\n",
               dim, blockSize, blockSize, blockSize);
        result.time_ms = 1e9;  // Mark as very slow
        result.gflops = 0;
        result.max_error = 0;
        result.passed = false;
        cusparseDestroy(handle);
        return result;
    }

    double t_start = get_time_ms();

    // Allocate device memory for CSR
    int *d_rowPtr, *d_colIdx;
    double *d_values, *d_x, *d_y;
    cudaMalloc(&d_rowPtr, (dim + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, nnz * sizeof(int));
    cudaMalloc(&d_values, nnz * sizeof(double));
    cudaMalloc(&d_x, dim * sizeof(double));
    cudaMalloc(&d_y, dim * sizeof(double));

    cudaMemcpy(d_rowPtr, rowPtr, (dim + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values, nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, dim * sizeof(double), cudaMemcpyHostToDevice);

    // Convert CSR to BSR
    int mb = dim / blockSize;
    int nb = dim / blockSize;

    // Get BSR nnzb count
    int *d_bsrRowPtr;
    int bsrNnzb;
    cudaMalloc(&d_bsrRowPtr, (mb + 1) * sizeof(int));

    cusparseXcsr2bsrNnz(handle, CUSPARSE_DIRECTION_ROW, dim, dim,
                        NULL, d_rowPtr, d_colIdx,
                        blockSize, NULL, d_bsrRowPtr, &bsrNnzb);

    // Allocate BSR arrays
    int *d_bsrColInd;
    double *d_bsrVal;
    cudaMalloc(&d_bsrColInd, bsrNnzb * sizeof(int));
    cudaMalloc(&d_bsrVal, bsrNnzb * blockSize * blockSize * sizeof(double));

    // Perform CSR to BSR conversion
    cusparseDcsr2bsr(handle, CUSPARSE_DIRECTION_ROW, dim, dim,
                     NULL, d_values, d_rowPtr, d_colIdx,
                     blockSize, NULL, d_bsrVal, d_bsrRowPtr, d_bsrColInd);

    cudaDeviceSynchronize();
    double t_preproc = get_time_ms() - t_start;
    result.preproc_ms = t_preproc;

    // Create BSR matrix descriptor
    cusparseSpMatDescr_t mat;
    cusparseCreateBsr(&mat, mb, nb, bsrNnzb, blockSize, blockSize,
                      d_bsrRowPtr, d_bsrColInd, d_bsrVal,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F,
                      CUSPARSE_ORDER_ROW);

    cusparseDnVecDescr_t vecX, vecY;
    createDenseVec(&vecX, d_x, dim);
    createDenseVec(&vecY, d_y, dim);

    // Run benchmark with default algorithm (BSR uses CSR algorithms)
    result = run_spmv_benchmark(handle, mat, vecX, vecY, d_x, d_y,
                                y_ref, dim, nnz, name_buf,
                                CUSPARSE_SPMV_ALG_DEFAULT, max_iter);

    result.name = strdup(name_buf);
    result.preproc_ms = t_preproc;

    // Verify
    double max_diff = 0;
    for (int i = 0; i < dim; i++) {
        double diff = fabs(result.result[i] - y_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    result.max_error = max_diff;
    result.passed = (max_diff < 1e-6);

    // Cleanup
    cusparseDestroySpMat(mat);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_values);
    cudaFree(d_bsrRowPtr);
    cudaFree(d_bsrColInd);
    cudaFree(d_bsrVal);
    cudaFree(d_x);
    cudaFree(d_y);
    cusparseDestroy(handle);

    return result;
}

// SELL (Sliced ELLPACK) SpMV benchmark with proper CSR→SELL conversion
spmv_result_t cusparse_sell_bench(int dim, int nnz,
                                   int *rowPtr, int *colIdx, double *values,
                                   double *x, double *y_ref,
                                   int max_iter, int sliceSize)
{
    spmv_result_t result;
    char name_buf[32];
    snprintf(name_buf, sizeof(name_buf), "SELL_%d", sliceSize);
    result.name = strdup(name_buf);
    result.passed = false;
    result.result = (double*)malloc(dim * sizeof(double));
    result.preproc_ms = 0;

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Convert CSR to SELL format (timing this as preprocessing)
    double t_start = get_time_ms();
    SELLMatrix sell = csr_to_sell(dim, dim, rowPtr, colIdx, values, sliceSize);
    double t_convert = get_time_ms() - t_start;

    // Allocate device memory for SELL format
    // Note: cuSPARSE requires same index type for both slicePtr and colIdx
    int *d_slicePtr;
    int *d_colIdx;
    double *d_values, *d_x, *d_y;

    cudaMalloc(&d_slicePtr, (sell.numSlices + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, sell.colIdx.size() * sizeof(int));
    cudaMalloc(&d_values, sell.values.size() * sizeof(double));
    cudaMalloc(&d_x, dim * sizeof(double));
    cudaMalloc(&d_y, dim * sizeof(double));

    // Copy to device (slicePtr already int, no conversion needed)
    cudaMemcpy(d_slicePtr, sell.slicePtr.data(), (sell.numSlices + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, sell.colIdx.data(), sell.colIdx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, sell.values.data(), sell.values.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, dim * sizeof(double), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double t_preproc = get_time_ms() - t_start;
    result.preproc_ms = t_preproc;

    // Create SELL matrix descriptor
    // Note: cuSPARSE requires same index type for both offset and column arrays
    cusparseSpMatDescr_t mat;
    cusparseStatus_t status = cusparseCreateSlicedEll(
        &mat,
        dim,                           // rows
        dim,                           // cols
        nnz,                           // nnz (original)
        sell.colIdx.size(),            // sellValuesSize
        sliceSize,                     // sliceSize
        d_slicePtr,                    // sellSliceOffsets
        d_colIdx,                      // sellColInd
        d_values,                      // sellValues
        CUSPARSE_INDEX_32I,            // sellSliceOffsetsType (must match colIndType)
        CUSPARSE_INDEX_32I,            // sellColIndType
        CUSPARSE_INDEX_BASE_ZERO,     // idxBase
        CUDA_R_64F);                   // valueType

    if (status != CUSPARSE_STATUS_SUCCESS) {
        printf("  Error: cusparseCreateSlicedEll failed with status %d\n", status);
        result.time_ms = 1e9;
        result.gflops = 0;
        result.max_error = 0;
        result.passed = false;

        cudaFree(d_slicePtr);
        cudaFree(d_colIdx);
        cudaFree(d_values);
        cudaFree(d_x);
        cudaFree(d_y);
        cusparseDestroy(handle);
        return result;
    }

    cusparseDnVecDescr_t vecX, vecY;
    createDenseVec(&vecX, d_x, dim);
    createDenseVec(&vecY, d_y, dim);

    // Run benchmark with SELL algorithm
    result = run_spmv_benchmark(handle, mat, vecX, vecY, d_x, d_y,
                                y_ref, dim, nnz, name_buf,
                                CUSPARSE_SPMV_SELL_ALG1, max_iter);

    result.name = strdup(name_buf);
    result.preproc_ms = t_preproc;

    // Verify
    double max_diff = 0;
    for (int i = 0; i < dim; i++) {
        double diff = fabs(result.result[i] - y_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    result.max_error = max_diff;
    result.passed = (max_diff < 1e-6);

    // Report conversion statistics
    double padding_ratio = (double)sell.colIdx.size() / nnz;
    printf("    Conversion: %d slices, %.1f%% padding overhead, %.2f ms\n",
           sell.numSlices, (padding_ratio - 1.0) * 100.0, t_convert);

    // Cleanup
    cusparseDestroySpMat(mat);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_slicePtr);
    cudaFree(d_colIdx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);
    cusparseDestroy(handle);

    return result;
}

// Comprehensive benchmark: test all available modern cuSPARSE formats
//
// CUDA 12.x cuSPARSE generic API supports:
// - CSR: 2 algorithms
// - COO: 2 algorithms
// - SELL: 1 algorithm (with parameterized slice size)
//
// NOT supported:
// - BSR: Requires legacy deprecated API
// - Legacy HYB: Completely removed
spmv_result_t* cusparse_benchmark_all(int dim, int nnz,
                                       int *rowPtr, int *colIdx, double *values,
                                       int *rowI,  // COO row indices
                                       double *x, double *y_ref,
                                       int max_iter, int *result_count)
{
    // Allocate result array: CSR(2) + COO(2) + SELL(4 slice sizes) = 8 total
    int max_results = 8;
    spmv_result_t *results = (spmv_result_t*)malloc(max_results * sizeof(spmv_result_t));
    int count = 0;

    printf("\n--- Testing cuSPARSE Formats ---\n");

    // CSR benchmarks
    printf("  Testing CSR_ALG1...\n"); fflush(stdout);
    results[count] = cusparse_csr_bench(dim, nnz, rowPtr, colIdx, values,
                                         x, y_ref, max_iter, CUSPARSE_SPMV_CSR_ALG1);
    results[count].index = count;
    count++;

    printf("  Testing CSR_ALG2...\n"); fflush(stdout);
    results[count] = cusparse_csr_bench(dim, nnz, rowPtr, colIdx, values,
                                         x, y_ref, max_iter, CUSPARSE_SPMV_CSR_ALG2);
    results[count].index = count;
    count++;

    // COO benchmarks
    if (rowI != NULL) {
        printf("  Testing COO_ALG1...\n"); fflush(stdout);
        results[count] = cusparse_coo_bench(dim, nnz, rowI, colIdx, values,
                                             x, y_ref, max_iter, CUSPARSE_SPMV_COO_ALG1);
        results[count].index = count;
        count++;

        printf("  Testing COO_ALG2...\n"); fflush(stdout);
        results[count] = cusparse_coo_bench(dim, nnz, rowI, colIdx, values,
                                             x, y_ref, max_iter, CUSPARSE_SPMV_COO_ALG2);
        results[count].index = count;
        count++;
    }

    // SELL (Sliced ELLPACK) benchmarks with different slice sizes
    // Typical values: 32, 64, 128, 256
    int sliceSizes[] = {32, 64, 128, 256};
    for (int i = 0; i < 4; i++) {
        printf("  Testing SELL (slice=%d)...\n", sliceSizes[i]); fflush(stdout);
        results[count] = cusparse_sell_bench(dim, nnz, rowPtr, colIdx, values,
                                             x, y_ref, max_iter, sliceSizes[i]);
        results[count].index = count;
        count++;
    }

    // Note: BSR format not supported by generic cusparseSpMV() API in CUDA 12.x
    // Legacy HYB format completely removed
    printf("\n  Note: BSR and legacy HYB formats not tested\n");
    printf("        (not supported in modern cuSPARSE generic API)\n");

    *result_count = count;
    return results;
}

// Free result array
void cusparse_free_results(spmv_result_t *results, int count)
{
    for (int i = 0; i < count; i++) {
        if (results[i].result) {
            free(results[i].result);
        }
    }
    free(results);
}

// Float (FP32) CSR SpMV benchmark — converts double arrays to float,
// runs CSR_ALG1 and CSR_ALG2, returns the faster one.
spmv_result_t cusparse_benchmark_float_best(int dim, int nnz,
                                              int *rowPtr, int *colIdx, double *values,
                                              double *x, double *y_ref,
                                              int max_iter)
{
    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Convert double→float on host
    float *values_f = (float*)malloc(nnz * sizeof(float));
    float *x_f      = (float*)malloc(dim * sizeof(float));
    for(int i = 0; i < nnz; i++) values_f[i] = (float)values[i];
    for(int i = 0; i < dim; i++) x_f[i]      = (float)x[i];

    // Allocate device memory
    int *d_rowPtr, *d_colIdx;
    float *d_values, *d_x, *d_y;
    cudaMalloc(&d_rowPtr, (dim + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, nnz * sizeof(int));
    cudaMalloc(&d_values, nnz * sizeof(float));
    cudaMalloc(&d_x, dim * sizeof(float));
    cudaMalloc(&d_y, dim * sizeof(float));

    cudaMemcpy(d_rowPtr, rowPtr, (dim + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values_f, nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x_f, dim * sizeof(float), cudaMemcpyHostToDevice);

    cusparseSpMatDescr_t mat;
    cusparseCreateCsr(&mat, dim, dim, nnz,
                      d_rowPtr, d_colIdx, d_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    cusparseDnVecDescr_t vecX, vecY;
    cusparseCreateDnVec(&vecX, dim, d_x, CUDA_R_32F);
    cusparseCreateDnVec(&vecY, dim, d_y, CUDA_R_32F);

    static const float ONE_F = 1.0f, ZERO_F = 0.0f;

    // Try both algorithms, pick the faster one
    cusparseSpMVAlg_t algs[] = { CUSPARSE_SPMV_CSR_ALG1, CUSPARSE_SPMV_CSR_ALG2 };
    const char* alg_names[]  = { "CSR_ALG1_f32", "CSR_ALG2_f32" };

    spmv_result_t best;
    best.time_ms = 1e30;
    best.gflops  = 0;
    best.result  = NULL;
    best.name    = "none";
    best.passed  = false;

    for(int a = 0; a < 2; a++){
        size_t bufferSize;
        cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &ONE_F, mat, vecX, &ZERO_F, vecY,
                                CUDA_R_32F, algs[a], &bufferSize);
        void *buffer = NULL;
        cudaMalloc(&buffer, bufferSize);

        // Warmup
        for(int i = 0; i < 10; i++){
            cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &ONE_F, mat, vecX, &ZERO_F, vecY,
                         CUDA_R_32F, algs[a], buffer);
        }
        cudaDeviceSynchronize();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for(int i = 0; i < max_iter; i++){
            cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &ONE_F, mat, vecX, &ZERO_F, vecY,
                         CUDA_R_32F, algs[a], buffer);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        double time_per = (double)ms / max_iter;
        double gflops   = (2.0 * nnz * max_iter) / (ms * 1e6);

        printf("  %s: %.4f ms/iter, %.2f GFLOPS\n", alg_names[a], time_per, gflops);

        if(gflops > best.gflops){
            best.time_ms = time_per;
            best.gflops  = gflops;
            best.name    = alg_names[a];
            best.passed  = true;

            // Copy result back as double
            float* tmp = (float*)malloc(dim * sizeof(float));
            cudaMemcpy(tmp, d_y, dim * sizeof(float), cudaMemcpyDeviceToHost);
            if(best.result) free(best.result);
            best.result = (double*)malloc(dim * sizeof(double));
            for(int i = 0; i < dim; i++) best.result[i] = (double)tmp[i];
            free(tmp);
        }

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(buffer);
    }

    cusparseDestroySpMat(mat);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_rowPtr); cudaFree(d_colIdx); cudaFree(d_values);
    cudaFree(d_x); cudaFree(d_y);
    cusparseDestroy(handle);
    free(values_f); free(x_f);

    return best;
}

// Sort results by performance (GFLOPS descending)
void cusparse_sort_results(spmv_result_t *results, int count)
{
    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (results[j].gflops > results[i].gflops) {
                spmv_result_t tmp = results[i];
                results[i] = results[j];
                results[j] = tmp;
            }
        }
    }
}