// testbench.c — GPU SpMV Benchmark Main Driver
// Phase 6.2 GPU_testbench
//
// Comprehensive comparison of EHYB vs cuSPARSE SpMV

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/time.h>
#include <math.h>

#include "gpu_detect.h"
#include "cusparse_spmv.h"
#include "kernel.h"
#include "reordering.h"
#include "spmv.h"
#include "mmio.h"
#include "convert.h"

static double get_time_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

// Matrix reading - handles general format (full matrix including symmetric patterns)
static int matrixRead_general(matrixCOO* mat, double** x_in, double** y_ref, FILE *f)
{
    int _dimension, _N, _nnz_in_file;
    if (mm_read_mtx_crd_size(f, &_dimension, &_N, &_nnz_in_file) != 0)
        exit(1);

    mat->dimension = _dimension;
    *x_in = (double*)malloc(_dimension * sizeof(double));
    *y_ref = (double*)calloc(_dimension, sizeof(double));
    double* x = *x_in;
    double* y = *y_ref;

    // Initialize random input vector
    for (int i = 0; i < _dimension; i++) {
        srand(i);
        x[i] = (double)(rand() % 200 - 100) / 1000.0;
    }

    // Read all entries from file (general format stores all entries)
    int totalNum = _nnz_in_file;

    // First, check if the matrix is actually symmetric (has both i,j and j,i entries)
    // by checking if off-diagonal entries have symmetric counterparts
    int* fileI = (int*)malloc(_nnz_in_file * sizeof(int));
    int* fileJ = (int*)malloc(_nnz_in_file * sizeof(int));
    double* fileV = (double*)malloc(_nnz_in_file * sizeof(double));

    int tempI, tempJ;
    double tempV;
    for (int i = 0; i < _nnz_in_file; i++) {
        if (fscanf(f, "%d %d %lg\n", &tempI, &tempJ, &tempV) != 3) {
            printf("Error reading entry %d\n", i);
            exit(1);
        }
        fileI[i] = tempI - 1;  // 0-based
        fileJ[i] = tempJ - 1;
        fileV[i] = tempV;
    }

    mat->totalNum = totalNum;

    mat->partBoundary = (int*)calloc(_dimension, sizeof(int));
    mat->reorderList = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow2 = (int*)calloc(_dimension, sizeof(int));
    mat->diag = (double*)malloc(_dimension * sizeof(double));

    mat->I = (int*)malloc(totalNum * sizeof(int));
    mat->J = (int*)malloc(totalNum * sizeof(int));
    mat->V = (double*)malloc(totalNum * sizeof(double));

    // Count row sizes
    for (int i = 0; i < _nnz_in_file; i++) {
        mat->numInRow[fileI[i]]++;
    }

    // Build CSR row pointers
    mat->rowIdx = (int*)malloc((_dimension + 1) * sizeof(int));
    mat->rowIdx[0] = 0;
    int maxCol = 0;
    for (int i = 1; i <= _dimension; i++) {
        mat->rowIdx[i] = mat->rowIdx[i-1] + mat->numInRow[i-1];
        if (mat->numInRow[i-1] > maxCol) maxCol = mat->numInRow[i-1];
        mat->numInRow[i-1] = 0;  // Reset for filling
    }

    for (int i = 0; i < _nnz_in_file; i++) {
        int row = fileI[i];
        int col = fileJ[i];
        double val = fileV[i];

        // Place entry at its CSR position so rowIdx[r]..rowIdx[r+1]-1 holds row r
        int pos = mat->rowIdx[row] + mat->numInRow[row];
        mat->I[pos] = row;
        mat->J[pos] = col;
        mat->V[pos] = val;
        mat->numInRow[row]++;
        y[row] += val * x[col];
        if (row == col) mat->diag[row] = val;
    }

    mat->maxCol = maxCol;

    free(fileI);
    free(fileJ);
    free(fileV);

    printf("  Dimension: %d, NNZ: %d, Max row width: %d\n", _dimension, totalNum, maxCol);
    return 1;
}

// Matrix reading - symmetric format (only lower/upper triangle stored, expand to full)
static int matrixRead_symmetric(matrixCOO* mat, double** x_in, double** y_ref, FILE *f)
{
    int _dimension, _N, _nnz_in_file;
    if (mm_read_mtx_crd_size(f, &_dimension, &_N, &_nnz_in_file) != 0)
        exit(1);

    mat->dimension = _dimension;
    *x_in = (double*)malloc(_dimension * sizeof(double));
    *y_ref = (double*)calloc(_dimension, sizeof(double));
    double* x = *x_in;
    double* y = *y_ref;

    for (int i = 0; i < _dimension; i++) {
        srand(i);
        x[i] = (double)(rand() % 200 - 100) / 1000.0;
    }

    // Read file entries (only triangle)
    int* fileI = (int*)malloc(_nnz_in_file * sizeof(int));
    int* fileJ = (int*)malloc(_nnz_in_file * sizeof(int));
    double* fileV = (double*)malloc(_nnz_in_file * sizeof(double));

    int nOffDiag = 0;
    for (int i = 0; i < _nnz_in_file; i++) {
        int ti, tj; double tv;
        if (fscanf(f, "%d %d %lg\n", &ti, &tj, &tv) != 3) {
            printf("Error reading entry %d\n", i); exit(1);
        }
        fileI[i] = ti - 1;
        fileJ[i] = tj - 1;
        fileV[i] = tv;
        if (fileI[i] != fileJ[i]) nOffDiag++;
    }

    // Total NNZ after expansion: file entries + off-diagonal mirrors
    int totalNum = _nnz_in_file + nOffDiag;
    mat->totalNum = totalNum;

    mat->partBoundary = (int*)calloc(_dimension, sizeof(int));
    mat->reorderList = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow2 = (int*)calloc(_dimension, sizeof(int));
    mat->diag = (double*)malloc(_dimension * sizeof(double));

    // Count row sizes (both triangle + mirror)
    for (int i = 0; i < _nnz_in_file; i++) {
        mat->numInRow[fileI[i]]++;
        if (fileI[i] != fileJ[i]) mat->numInRow[fileJ[i]]++;
    }

    mat->rowIdx = (int*)malloc((_dimension + 1) * sizeof(int));
    mat->rowIdx[0] = 0;
    int maxCol = 0;
    for (int i = 1; i <= _dimension; i++) {
        mat->rowIdx[i] = mat->rowIdx[i-1] + mat->numInRow[i-1];
        if (mat->numInRow[i-1] > maxCol) maxCol = mat->numInRow[i-1];
        mat->numInRow[i-1] = 0;
    }

    mat->I = (int*)malloc(totalNum * sizeof(int));
    mat->J = (int*)malloc(totalNum * sizeof(int));
    mat->V = (double*)malloc(totalNum * sizeof(double));

    for (int i = 0; i < _nnz_in_file; i++) {
        int row = fileI[i], col = fileJ[i];
        double val = fileV[i];

        int pos = mat->rowIdx[row] + mat->numInRow[row];
        mat->I[pos] = row; mat->J[pos] = col; mat->V[pos] = val;
        mat->numInRow[row]++;
        y[row] += val * x[col];
        if (row == col) mat->diag[row] = val;

        if (row != col) {
            pos = mat->rowIdx[col] + mat->numInRow[col];
            mat->I[pos] = col; mat->J[pos] = row; mat->V[pos] = val;
            mat->numInRow[col]++;
            y[col] += val * x[row];
        }
    }

    mat->maxCol = maxCol;
    free(fileI); free(fileJ); free(fileV);

    printf("  Dimension: %d, NNZ (expanded): %d, Max row width: %d\n", _dimension, totalNum, maxCol);
    printf("  (File had %d entries, %d off-diagonal mirrored)\n", _nnz_in_file, nOffDiag);
    return 1;
}

static void verify_result(double* y_result, double* y_ref, int dim, double threshold)
{
    double max_diff = 0;
    double max_rel_diff = 0;
    for (int i = 0; i < dim; i++) {
        double diff = fabs(y_result[i] - y_ref[i]);
        double rel = (fabs(y_ref[i]) > 1e-15) ? diff / fabs(y_ref[i]) : diff;
        if (diff > max_diff) max_diff = diff;
        if (rel > max_rel_diff) max_rel_diff = rel;
    }
    printf("  Verification: max_abs_err=%.2e, max_rel_err=%.2e", max_diff, max_rel_diff);
    if (max_rel_diff < threshold) printf(" [PASSED]\n");
    else printf(" [FAILED]\n");
}

int main(int argc, char* argv[])
{
    printf("=== Starting testbench ===\n"); fflush(stdout);
    static MM_typecode matcode;
    int MAXIter = 1000;
    char fileName[256] = {0};
    int override_nParts = 0;      // 0 = auto
    int override_vecCache = 0;    // 0 = auto
    int preprocess_only = 0;      // -p flag: metis + COO2EHYB only, skip GPU
    int force_unsym = 0;          // -u flag: force unsymmetric reordering
    int oc;

    while ((oc = getopt(argc, argv, "m:i:n:v:pu")) != -1) {
        switch (oc) {
            case 'm':
                snprintf(fileName, sizeof(fileName), "./read/%s.mtx", optarg);
                break;
            case 'i':
                MAXIter = atoi(optarg);
                break;
            case 'n':
                override_nParts = atoi(optarg);
                break;
            case 'v':
                override_vecCache = atoi(optarg);
                break;
            case 'p':
                preprocess_only = 1;
                break;
            case 'u':
                force_unsym = 1;
                break;
            default:
                printf("Usage: %s -m <matrix_name> -i <iterations> [-n nParts] [-v vectorCacheSize] [-p] [-u]\n", argv[0]);
                exit(1);
        }
    }

    if (fileName[0] == '\0') {
        printf("Error: Matrix name required (-m option)\n");
        exit(1);
    }

    printf("=================================================================\n");
    printf("GPU SpMV Benchmark - EHYB vs cuSPARSE\n");
    printf("=================================================================\n");
    printf("Matrix file: %s\n", fileName);
    printf("Iterations: %d\n", MAXIter);

    // GPU Detection
    printf("\n=== GPU Detection ===\n"); fflush(stdout);
    GPUConfig gpuConfig = detectGPU(0);
    printGPUInfo(&gpuConfig);
    validateGPU(&gpuConfig);
    printf("GPU detection complete.\n"); fflush(stdout);

    // Read Matrix
    printf("\n=== Loading Matrix ===\n"); fflush(stdout);
    FILE *f = fopen(fileName, "r");
    if (!f) { printf("Error: Cannot open %s\n", fileName); exit(1); }

    if (mm_read_banner(f, &matcode) != 0) { printf("Error: Invalid Matrix Market file\n"); exit(1); }

    printf("Reading matrix data...\n"); fflush(stdout);
    matrixCOO localMatrixCOO;
    double *x, *y_ref;
    if (mm_is_symmetric(matcode))
        matrixRead_symmetric(&localMatrixCOO, &x, &y_ref, f);
    else
        matrixRead_general(&localMatrixCOO, &x, &y_ref, f);
    fclose(f);
    printf("Matrix loaded.\n"); fflush(stdout);

    int dim = localMatrixCOO.dimension;
    int nnz = localMatrixCOO.totalNum;

    // Calculate EHYB parameters
    EHYBParams ehybParams = calculateEHYBParams(&gpuConfig, dim);
    if (override_nParts > 0) {
        ehybParams.nParts = override_nParts;
        // Recalculate vectorCacheSize for the given nParts
        ehybParams.vectorCacheSize = (int)ceil((double)dim / (override_nParts * 1024)) * 1024;
        ehybParams.kernelPerPart = 1;
    }
    if (override_vecCache > 0) {
        ehybParams.vectorCacheSize = override_vecCache;
    }
    localMatrixCOO.nParts = ehybParams.nParts;
    localMatrixCOO.vectorCacheSize = ehybParams.vectorCacheSize;
    localMatrixCOO.kernelPerPart = ehybParams.kernelPerPart;
    printf("  EHYB config: nParts=%d, vectorCacheSize=%d (%.1f KB shared mem)\n",
           ehybParams.nParts, ehybParams.vectorCacheSize,
           ehybParams.vectorCacheSize * sizeof(double) / 1024.0);

    // Build CSR from original (pre-reorder) COO for cuSPARSE
    int *rowPtr = (int*)malloc((dim + 1) * sizeof(int));
    int *colIdx_csr = (int*)malloc(nnz * sizeof(int));
    double *values_csr = (double*)malloc(nnz * sizeof(double));

    for (int i = 0; i <= dim; i++) rowPtr[i] = 0;
    for (int i = 0; i < nnz; i++) rowPtr[localMatrixCOO.I[i] + 1]++;
    for (int i = 1; i <= dim; i++) rowPtr[i] += rowPtr[i-1];

    int *rowStart = (int*)calloc(dim, sizeof(int));
    for (int i = 0; i < nnz; i++) {
        int row = localMatrixCOO.I[i];
        int idx = rowPtr[row] + rowStart[row];
        colIdx_csr[idx] = localMatrixCOO.J[i];
        values_csr[idx] = localMatrixCOO.V[i];
        rowStart[row]++;
    }
    free(rowStart);

    // EHYB Benchmark
    printf("\n=== EHYB SpMV Benchmark ===\n"); fflush(stdout);

    printf("  Allocating reorder vectors...\n"); fflush(stdout);
    double *xReorder = (double*)calloc(dim, sizeof(double));
    double *yReorder = (double*)calloc(dim, sizeof(double));
    double *yResult = (double*)calloc(dim, sizeof(double));
    printf("  Vectors allocated.\n"); fflush(stdout);

    printf("  Starting matrix reorder (mt-metis)...\n"); fflush(stdout);
    double t_preproc_start = get_time_ms();
    if (force_unsym || mm_is_skew(matcode))
        matrixReorder_unsym(&localMatrixCOO);
    else
        matrixReorder(&localMatrixCOO);
    printf("  Matrix reorder done.\n"); fflush(stdout);
    vectorReorder(dim, x, xReorder, localMatrixCOO.reorderList);
    double t_preproc_end = get_time_ms();
    double t_preproc = t_preproc_end - t_preproc_start;
    printf("  Preprocessing time: %.2f ms\n", t_preproc); fflush(stdout);

    if (preprocess_only) {
        // Run COO2EHYB to get ER statistics, then exit
        printf("\n  === Preprocess-only mode: running COO2EHYB for ER analysis ===\n");
        matrixEHYB ehybOut;
        int sizeBlockELL, sizeER;
        COO2EHYB(&localMatrixCOO, &ehybOut, &sizeBlockELL, &sizeER);
        int blockELL_nnz = localMatrixCOO.totalNum - sizeER;
        printf("\n  === ER Analysis Summary ===\n");
        printf("  nParts=%d, vectorCacheSize=%d (%.1f KB)\n",
               localMatrixCOO.nParts, localMatrixCOO.vectorCacheSize,
               localMatrixCOO.vectorCacheSize * sizeof(double) / 1024.0);
        printf("  Total NNZ:       %d\n", localMatrixCOO.totalNum);
        printf("  BlockELL NNZ:    %d (%.1f%%)\n", localMatrixCOO.totalNum - sizeER,
               100.0 * (localMatrixCOO.totalNum - sizeER) / localMatrixCOO.totalNum);
        printf("  ER NNZ:          %d (%.1f%%)\n", sizeER,
               100.0 * sizeER / localMatrixCOO.totalNum);
        printf("  ER rows:         %d (%.1f%% of %d)\n", ehybOut.numOfRowER,
               100.0 * ehybOut.numOfRowER / dim, dim);
        printf("  Avg NNZ/ER row:  %.2f\n", ehybOut.numOfRowER > 0 ?
               (double)sizeER / ehybOut.numOfRowER : 0.0);
        // printf("  Long vectors:    (not in this struct version)\n");
        printf("=================================================================\n");

        // Cleanup
        free(x); free(y_ref); free(yResult);
        free(xReorder); free(yReorder);
        free(localMatrixCOO.I); free(localMatrixCOO.J); free(localMatrixCOO.V);
        free(localMatrixCOO.rowIdx); free(localMatrixCOO.numInRow);
        free(localMatrixCOO.numInRow2); free(localMatrixCOO.partBoundary);
        free(localMatrixCOO.reorderList); free(localMatrixCOO.diag);
        return 0;
    }

    printf("  About to call spmvGPuEHYB...\n"); fflush(stdout);
    int realIter;
    spmvGPuEHYB(&localMatrixCOO, xReorder, yReorder, MAXIter, &realIter);
    printf("  spmvGPuEHYB returned.\n"); fflush(stdout);

    // Get actual EHYB timing from the function
    double t_ehyb_per_iter = getEHYB_TimeMs();
    double gflops_ehyb = getEHYB_GFLOPS();

    vectorRecover(dim, yReorder, yResult, localMatrixCOO.reorderList);
    verify_result(yResult, y_ref, dim, 1e-6);

    // cuSPARSE Benchmark (uses pre-reorder CSR built above)
    printf("\n=== cuSPARSE SpMV Benchmark ===\n");

    int cusparse_count;
    spmv_result_t* cusparse_results = cusparse_benchmark_all(
        dim, nnz, rowPtr, colIdx_csr, values_csr,
        NULL, x, y_ref, MAXIter, &cusparse_count);

    cusparse_sort_results(cusparse_results, cusparse_count);

    printf("\n--- cuSPARSE Results (sorted by GFLOPS) ---\n");
    printf("Rank | Format    | Time (ms/iter) | GFLOPS  | Preproc (ms) | Error    | Status\n");
    printf("-----|-----------|----------------|---------|--------------|----------|--------\n");
    for (int i = 0; i < cusparse_count; i++) {
        printf("%4d | %-9s | %14.4f | %7.2f | %12.2f | %.2e | %s\n",
               i+1, cusparse_results[i].name, cusparse_results[i].time_ms,
               cusparse_results[i].gflops, cusparse_results[i].preproc_ms,
               cusparse_results[i].max_error,
               cusparse_results[i].passed ? "PASS" : "FAIL");
    }

    // Summary
    printf("\n=================================================================\n");
    printf("Performance Summary\n");
    printf("=================================================================\n");
    printf("Matrix: %s (dim=%d, nnz=%d)\n", fileName, dim, nnz);
    printf("Iterations: %d\n\n", MAXIter);

    // Report actual EHYB timing
    printf("EHYB Results:\n");
    printf("  SpMV time:      %.4f ms/iter\n", t_ehyb_per_iter);
    printf("  GFLOPS:         %.2f\n", gflops_ehyb);
    printf("  Preprocessing:  %.2f ms\n", t_preproc);
    printf("  Preproc ratio:  %.0fx single SpMV\n\n", t_preproc / t_ehyb_per_iter);

    printf("Best cuSPARSE: %s\n", cusparse_results[0].name);
    printf("  SpMV time:      %.4f ms/iter\n", cusparse_results[0].time_ms);
    printf("  GFLOPS:         %.2f\n", cusparse_results[0].gflops);
    if (cusparse_results[0].preproc_ms > 0) {
        printf("  Preprocessing:  %.2f ms\n", cusparse_results[0].preproc_ms);
        printf("  Preproc ratio:  %.0fx single SpMV\n", cusparse_results[0].preproc_ms / cusparse_results[0].time_ms);
    }
    printf("\n");

    double speedup = gflops_ehyb / cusparse_results[0].gflops;
    printf("EHYB vs Best cuSPARSE (%s): %.2fx speedup\n", cusparse_results[0].name, speedup);

    // Amortization analysis
    double spmv_diff = cusparse_results[0].time_ms - t_ehyb_per_iter;
    if (spmv_diff > 0) {
        int amort_iters = (int)ceil(t_preproc / spmv_diff);
        printf("\nAmortization Analysis:\n");
        printf("  EHYB preprocessing:   %.2f ms\n", t_preproc);
        printf("  SpMV time savings:    %.4f ms/iter\n", spmv_diff);
        printf("  Break-even point:     %d iterations\n", amort_iters);

        // For transient simulation context
        int cg_iters_per_step = 200;  // Typical for this problem
        int steps_to_amortize = (int)ceil((double)amort_iters / cg_iters_per_step);
        printf("  For %d CG iters/step:  ~%d time steps to amortize\n", cg_iters_per_step, steps_to_amortize);
    }
    printf("=================================================================\n");

    // Cleanup
    free(x); free(y_ref); free(yResult);
    free(xReorder); free(yReorder);
    free(rowPtr); free(colIdx_csr); free(values_csr);
    cusparse_free_results(cusparse_results, cusparse_count);
    free(localMatrixCOO.I); free(localMatrixCOO.J); free(localMatrixCOO.V);
    free(localMatrixCOO.rowIdx); free(localMatrixCOO.numInRow);
    free(localMatrixCOO.numInRow2); free(localMatrixCOO.partBoundary);
    free(localMatrixCOO.reorderList); free(localMatrixCOO.diag);

    return 0;
}