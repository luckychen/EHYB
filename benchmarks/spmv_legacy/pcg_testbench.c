// pcg_testbench.c — PCG solver benchmark driver
// Validates EHYB in a real solver context with diagonal preconditioner.
// Usage: ./pcg_test -m <matrix_name> -i <max_iters> [-t <tol>]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/time.h>
#include <math.h>

#include <cuda_runtime.h>
#include "gpu_detect.h"
#include "kernel.h"
#include "reordering.h"
#include "spmv.h"
#include "mmio.h"
#include "pcg_solver.h"

static double get_time_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

// Matrix reading.
// is_sym=0: general (all entries in file), is_sym=1: symmetric (lower/upper
// triangle only — off-diagonal entries are mirrored to produce full matrix).
static int matrixRead_general(matrixCOO* mat, FILE* f, int is_sym)
{
    int _dimension, _N, _nnz_in_file;
    if (mm_read_mtx_crd_size(f, &_dimension, &_N, &_nnz_in_file) != 0)
        exit(1);

    mat->dimension = _dimension;

    int* fileI = (int*)malloc(_nnz_in_file * sizeof(int));
    int* fileJ = (int*)malloc(_nnz_in_file * sizeof(int));
    double* fileV = (double*)malloc(_nnz_in_file * sizeof(double));

    int tempI, tempJ; double tempV;
    for (int i = 0; i < _nnz_in_file; i++) {
        if (fscanf(f, "%d %d %lg\n", &tempI, &tempJ, &tempV) != 3) {
            printf("Error reading entry %d\n", i); exit(1);
        }
        fileI[i] = tempI - 1;
        fileJ[i] = tempJ - 1;
        fileV[i] = tempV;
    }

    int totalNum = _nnz_in_file;
    if (is_sym)
        for (int i = 0; i < _nnz_in_file; i++)
            if (fileI[i] != fileJ[i]) totalNum++;

    mat->totalNum     = totalNum;
    mat->partBoundary = (int*)calloc(_dimension, sizeof(int));
    mat->reorderList  = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow     = (int*)calloc(_dimension, sizeof(int));
    mat->numInRow2    = (int*)calloc(_dimension, sizeof(int));
    mat->diag         = (double*)malloc(_dimension * sizeof(double));
    mat->I            = (int*)malloc(totalNum * sizeof(int));
    mat->J            = (int*)malloc(totalNum * sizeof(int));
    mat->V            = (double*)malloc(totalNum * sizeof(double));

    for (int i = 0; i < _nnz_in_file; i++) {
        mat->numInRow[fileI[i]]++;
        if (is_sym && fileI[i] != fileJ[i])
            mat->numInRow[fileJ[i]]++;
    }

    mat->rowIdx = (int*)malloc((_dimension + 1) * sizeof(int));
    mat->rowIdx[0] = 0;
    int maxCol = 0;
    for (int i = 1; i <= _dimension; i++) {
        mat->rowIdx[i] = mat->rowIdx[i-1] + mat->numInRow[i-1];
        if (mat->numInRow[i-1] > maxCol) maxCol = mat->numInRow[i-1];
        mat->numInRow[i-1] = 0;
    }

    // Position-based CSR fill so rowIdx is consistent with I/J/V layout.
    int* rowFill = (int*)calloc(_dimension, sizeof(int));
    for (int i = 0; i < _nnz_in_file; i++) {
        int row = fileI[i], col = fileJ[i]; double val = fileV[i];
        int pos = mat->rowIdx[row] + rowFill[row];
        mat->I[pos] = row; mat->J[pos] = col; mat->V[pos] = val;
        rowFill[row]++;
        if (row == col) mat->diag[row] = val;
        if (is_sym && row != col) {
            int pos2 = mat->rowIdx[col] + rowFill[col];
            mat->I[pos2] = col; mat->J[pos2] = row; mat->V[pos2] = val;
            rowFill[col]++;
        }
    }
    free(rowFill);

    for (int i = 0; i < _dimension; i++)
        mat->numInRow[i] = mat->rowIdx[i+1] - mat->rowIdx[i];
    mat->maxCol = maxCol;

    free(fileI); free(fileJ); free(fileV);
    printf("  Dimension: %d, NNZ: %d%s, Max row width: %d\n",
           _dimension, totalNum, is_sym ? " (expanded from symmetric)" : "", maxCol);
    return 1;
}

// Build reordered CSR from reordered COO (for cuSPARSE comparison)
static void coo_to_csr(const matrixCOO* mat,
                        int** rowPtr_out, int** colIdx_out, double** values_out)
{
    int dim = mat->dimension, nnz = mat->totalNum;
    int* rowPtr  = (int*)calloc(dim + 1, sizeof(int));
    int* colIdx  = (int*)malloc(nnz * sizeof(int));
    double* vals = (double*)malloc(nnz * sizeof(double));

    for (int i = 0; i < nnz; i++) rowPtr[mat->I[i] + 1]++;
    for (int i = 1; i <= dim; i++) rowPtr[i] += rowPtr[i-1];

    int* cnt = (int*)calloc(dim, sizeof(int));
    for (int i = 0; i < nnz; i++) {
        int row = mat->I[i];
        int pos = rowPtr[row] + cnt[row]++;
        colIdx[pos] = mat->J[i];
        vals[pos]   = mat->V[i];
    }
    free(cnt);
    *rowPtr_out  = rowPtr;
    *colIdx_out  = colIdx;
    *values_out  = vals;
}

static void print_pcg_result(const char* name, PCGResult* r)
{
    printf("  %-24s | %5d | %.2e | %9.2f | %7.2f | %8.2f\n",
           name, r->iterations, r->residual_norm,
           r->solve_time_ms, r->spmv_time_ms, r->precond_time_ms);
}

int main(int argc, char* argv[])
{
    int    max_iter = 500;
    double tol      = 1e-12;
    int    deviceId = 0;
    char   matName[256] = {0};
    int    oc;

    while ((oc = getopt(argc, argv, "m:i:t:d:")) != -1) {
        switch (oc) {
            case 'm': snprintf(matName, sizeof(matName), "./read/%s.mtx", optarg); break;
            case 'i': max_iter = atoi(optarg); break;
            case 't': tol = atof(optarg); break;
            case 'd': deviceId = atoi(optarg); break;
            default:
                printf("Usage: %s -m <matrix_name> -i <max_iters> [-t <tol>] [-d <device_id>]\n", argv[0]);
                exit(1);
        }
    }
    if (matName[0] == '\0') {
        printf("Error: -m <matrix_name> required\n"); exit(1);
    }

    // Set CUDA device before any GPU operations
    cudaSetDevice(deviceId);

    printf("=================================================================\n");
    printf("GPU PCG Solver Benchmark — EHYB + Diagonal Preconditioner\n");
    printf("=================================================================\n");
    printf("Matrix: %s\n", matName);
    printf("max_iter: %d, tol: %.2e, device: %d\n\n", max_iter, tol, deviceId);

    // GPU Detection
    GPUConfig gpuConfig = detectGPU(deviceId);
    printGPUInfo(&gpuConfig);
    printf("\n");

    // Read matrix
    printf("=== Loading Matrix ===\n");
    FILE* f = fopen(matName, "r");
    if (!f) { printf("Error: cannot open %s\n", matName); exit(1); }
    static MM_typecode matcode;
    if (mm_read_banner(f, &matcode) != 0) { printf("Invalid MTX file\n"); exit(1); }

    matrixCOO coo;
    matrixRead_general(&coo, f, mm_is_symmetric(matcode));
    fclose(f);
    int dim = coo.dimension, nnz = coo.totalNum;

    // EHYB params
    EHYBParams ehybParams = calculateEHYBParams(&gpuConfig, dim);
    coo.nParts         = ehybParams.nParts;
    coo.vectorCacheSize = ehybParams.vectorCacheSize;
    coo.kernelPerPart  = ehybParams.kernelPerPart;
    printf("  EHYB config: nParts=%d, vectorCacheSize=%d\n\n",
           ehybParams.nParts, ehybParams.vectorCacheSize);

    // === Preprocessing ===
    printf("=== Preprocessing ===\n");
    double t0 = get_time_ms();

    matrixReorder(&coo);
    double t_reorder = get_time_ms() - t0;
    printf("  Matrix reorder (mt-metis): %.1f ms\n", t_reorder);

    // Reorder diagonal
    double* diagReorder = (double*)malloc(dim * sizeof(double));
    vectorReorder(dim, coo.diag, diagReorder, coo.reorderList);

    // Compute inv_diag on host, upload to GPU
    double* inv_diag_h = (double*)malloc(dim * sizeof(double));
    for (int i = 0; i < dim; i++)
        inv_diag_h[i] = (diagReorder[i] != 0.0) ? 1.0 / diagReorder[i] : 1.0;

    double* inv_diag_d;
    cudaMalloc(&inv_diag_d, dim * sizeof(double));
    cudaMemcpy(inv_diag_d, inv_diag_h, dim * sizeof(double), cudaMemcpyHostToDevice);

    // Prepare float inv_diag for float PCG (before freeing inv_diag_h)
    float* inv_diag_f_h = (float*)malloc(dim * sizeof(float));
    for (int i = 0; i < dim; i++)
        inv_diag_f_h[i] = (float)inv_diag_h[i];
    float* inv_diag_f_d;
    cudaMalloc(&inv_diag_f_d, dim * sizeof(float));
    cudaMemcpy(inv_diag_f_d, inv_diag_f_h, dim * sizeof(float), cudaMemcpyHostToDevice);
    free(inv_diag_f_h);

    free(inv_diag_h); free(diagReorder);

    // Setup EHYB (fp64) on device
    double t1 = get_time_ms();
    matrixEHYB ehyb_d;
    int* biasIdxBlock_d;
    int sizeER = 0;
    ehybSetupDevice(&coo, &ehyb_d, &biasIdxBlock_d, NULL, &sizeER);
    double t_setup = get_time_ms() - t1;
    printf("  EHYB fp64 conversion + upload: %.1f ms\n", t_setup);

    // Setup EHYB (fp32) on device
    double t2 = get_time_ms();
    matrixEHYBf ehybf_d;
    ehybSetupDeviceF(&coo, &ehybf_d);
    double t_setupf = get_time_ms() - t2;
    printf("  EHYB fp32 conversion + upload: %.1f ms\n", t_setupf);
    printf("  Total preprocessing:           %.1f ms\n\n", t_reorder + t_setup + t_setupf);

    // === Generate RHS: b = A * ones (exact solution = ones) ===
    double* ones_h   = (double*)malloc(dim * sizeof(double));
    double* x_exact_h = (double*)malloc(dim * sizeof(double));
    for (int i = 0; i < dim; i++) ones_h[i] = 1.0;

    // ones in reordered space
    double* ones_reorder = (double*)malloc(dim * sizeof(double));
    vectorReorder(dim, ones_h, ones_reorder, coo.reorderList);

    double *ones_d, *b_d;
    cudaMalloc(&ones_d, dim * sizeof(double));
    cudaMalloc(&b_d,    dim * sizeof(double));
    cudaMemcpy(ones_d, ones_reorder, dim * sizeof(double), cudaMemcpyHostToDevice);
    free(ones_reorder);

    // b = A * ones  (warmup + RHS generation)
    ehybSpMV(&ehyb_d, biasIdxBlock_d, ones_d, b_d);
    cudaDeviceSynchronize();
    cudaFree(ones_d);

    // Float RHS: b_f = (float)b
    float *b_f_d;
    cudaMalloc(&b_f_d, dim * sizeof(float));
    {
        double* b_h_tmp = (double*)malloc(dim * sizeof(double));
        cudaMemcpy(b_h_tmp, b_d, dim * sizeof(double), cudaMemcpyDeviceToHost);
        float* b_f_tmp = (float*)malloc(dim * sizeof(float));
        for (int i = 0; i < dim; i++) b_f_tmp[i] = (float)b_h_tmp[i];
        cudaMemcpy(b_f_d, b_f_tmp, dim * sizeof(float), cudaMemcpyHostToDevice);
        free(b_h_tmp); free(b_f_tmp);
    }

    // === PCG runs ===
    printf("=== PCG Results (tol=%.2e) ===\n", tol);
    printf("  %-24s | %5s | %-10s | %9s | %7s | %8s\n",
           "Method", "Iters", "Residual", "Solve(ms)", "SpMV(ms)", "Pre(ms)");
    printf("  %s\n", "------------------------+-------+------------+-----------+---------+----------");

    // Allocate solution vector (zero-init)
    double* x_d;
    cudaMalloc(&x_d, dim * sizeof(double));

    // Run 1: EHYB + Diagonal Preconditioner
    cudaMemset(x_d, 0, dim * sizeof(double));
    PCGResult r_pcg = pcg_solve_ehyb(&ehyb_d, biasIdxBlock_d,
                                      inv_diag_d, b_d, x_d,
                                      dim, max_iter, tol, sizeER);
    print_pcg_result("EHYB + Diag Precond", &r_pcg);

    // Run 2: EHYB Unpreconditioned CG
    cudaMemset(x_d, 0, dim * sizeof(double));
    PCGResult r_cg = cg_solve_ehyb(&ehyb_d, biasIdxBlock_d,
                                    b_d, x_d,
                                    dim, max_iter, tol);
    print_pcg_result("EHYB Unprecond CG", &r_cg);

    // Run 3: cuSPARSE PCG fp64 (reordered CSR)
    int *rowPtr_csr, *colIdx_csr; double *vals_csr;
    coo_to_csr(&coo, &rowPtr_csr, &colIdx_csr, &vals_csr);
    cudaMemset(x_d, 0, dim * sizeof(double));
    PCGResult r_csp = pcg_solve_cusparse(rowPtr_csr, colIdx_csr, vals_csr, nnz,
                                          inv_diag_d, b_d, x_d,
                                          dim, max_iter, tol);
    print_pcg_result("cuSPARSE fp64 + Diag", &r_csp);

    // Run 4: Float EHYB + Diagonal Preconditioner
    float* xf_d;
    cudaMalloc(&xf_d, dim * sizeof(float));
    cudaMemset(xf_d, 0, dim * sizeof(float));
    PCGResult r_pcgf = pcg_solve_ehyb_float(&ehybf_d,
                                              inv_diag_f_d, b_f_d, xf_d,
                                              dim, max_iter, tol);
    print_pcg_result("EHYBf + Diag Precond", &r_pcgf);

    // Run 5: Float cuSPARSE PCG (same reordered CSR, converted to float)
    cudaMemset(xf_d, 0, dim * sizeof(float));
    PCGResult r_cspf = pcg_solve_cusparse_float(rowPtr_csr, colIdx_csr, vals_csr, nnz,
                                                 inv_diag_f_d, b_f_d, xf_d,
                                                 dim, max_iter, tol);
    print_pcg_result("cuSPARSE fp32 + Diag", &r_cspf);
    cudaFree(xf_d);
    free(rowPtr_csr); free(colIdx_csr); free(vals_csr);

    // === SpMV Time Breakdown ===
    printf("\n=== SpMV Time Breakdown ===\n");
    if (r_pcg.solve_time_ms > 0)
        printf("  EHYB PCG:      SpMV %.2f ms / %.2f ms total (%.1f%%), %.4f ms/iter\n",
               r_pcg.spmv_time_ms, r_pcg.solve_time_ms,
               100.0 * r_pcg.spmv_time_ms / r_pcg.solve_time_ms,
               r_pcg.spmv_time_ms / r_pcg.iterations);
    if (r_cg.solve_time_ms > 0)
        printf("  EHYB CG:       SpMV %.2f ms / %.2f ms total (%.1f%%), %.4f ms/iter\n",
               r_cg.spmv_time_ms, r_cg.solve_time_ms,
               100.0 * r_cg.spmv_time_ms / r_cg.solve_time_ms,
               r_cg.spmv_time_ms / r_cg.iterations);
    if (r_csp.solve_time_ms > 0)
        printf("  cuSPARSE PCG:  SpMV %.2f ms / %.2f ms total (%.1f%%), %.4f ms/iter\n",
               r_csp.spmv_time_ms, r_csp.solve_time_ms,
               100.0 * r_csp.spmv_time_ms / r_csp.solve_time_ms,
               r_csp.spmv_time_ms / r_csp.iterations);
    if (r_pcgf.solve_time_ms > 0)
        printf("  EHYBf PCG:     SpMV %.2f ms / %.2f ms total (%.1f%%), %.4f ms/iter\n",
               r_pcgf.spmv_time_ms, r_pcgf.solve_time_ms,
               100.0 * r_pcgf.spmv_time_ms / r_pcgf.solve_time_ms,
               r_pcgf.spmv_time_ms / r_pcgf.iterations);
    if (r_cspf.solve_time_ms > 0)
        printf("  cuSPARSE f32:  SpMV %.2f ms / %.2f ms total (%.1f%%), %.4f ms/iter\n",
               r_cspf.spmv_time_ms, r_cspf.solve_time_ms,
               100.0 * r_cspf.spmv_time_ms / r_cspf.solve_time_ms,
               r_cspf.spmv_time_ms / r_cspf.iterations);

    // === Speedup Analysis ===
    printf("\n=== Speedup Analysis ===\n");
    if (r_pcg.solve_time_ms > 0 && r_csp.solve_time_ms > 0)
        printf("  EHYB PCG vs cuSPARSE PCG:   %.2fx (same preconditioner)\n",
               r_csp.solve_time_ms / r_pcg.solve_time_ms);
    if (r_pcg.spmv_time_ms > 0 && r_csp.spmv_time_ms > 0)
        printf("  EHYB SpMV vs cuSPARSE SpMV: %.2fx (within PCG)\n",
               r_csp.spmv_time_ms / r_pcg.spmv_time_ms);
    if (r_pcg.solve_time_ms > 0 && r_cg.solve_time_ms > 0 &&
        r_pcg.iterations > 0 && r_cg.iterations > 0) {
        printf("  Precond vs Unprecond (iters): %d vs %d (%.2fx reduction)\n",
               r_pcg.iterations, r_cg.iterations,
               (double)r_cg.iterations / r_pcg.iterations);
    }
    if (r_pcgf.solve_time_ms > 0 && r_pcg.solve_time_ms > 0)
        printf("  EHYBf PCG vs EHYB PCG:      %.2fx (fp32 vs fp64)\n",
               r_pcg.solve_time_ms / r_pcgf.solve_time_ms);
    if (r_pcgf.spmv_time_ms > 0 && r_pcg.spmv_time_ms > 0)
        printf("  EHYBf SpMV vs EHYB SpMV:    %.2fx (fp32 vs fp64)\n",
               r_pcg.spmv_time_ms / r_pcgf.spmv_time_ms);
    if (r_pcgf.solve_time_ms > 0 && r_cspf.solve_time_ms > 0)
        printf("  EHYBf PCG vs cuSPARSE f32:  %.2fx (fp32 SpMV comparison)\n",
               r_cspf.solve_time_ms / r_pcgf.solve_time_ms);
    if (r_pcgf.spmv_time_ms > 0 && r_cspf.spmv_time_ms > 0)
        printf("  EHYBf SpMV vs cuSPARSE f32: %.2fx (fp32 SpMV within PCG)\n",
               r_cspf.spmv_time_ms / r_pcgf.spmv_time_ms);

    // === Solution Verification ===
    printf("\n=== Solution Verification (EHYB PCG) ===\n");
    // Re-run PCG to get the solution, then verify ||Ax - b|| / ||b||
    cudaMemset(x_d, 0, dim * sizeof(double));
    pcg_solve_ehyb(&ehyb_d, biasIdxBlock_d, inv_diag_d, b_d, x_d,
                   dim, max_iter, tol, sizeER);

    // Compute Ax on device
    double* Ax_d;
    cudaMalloc(&Ax_d, dim * sizeof(double));
    ehybSpMV(&ehyb_d, biasIdxBlock_d, x_d, Ax_d);
    cudaDeviceSynchronize();

    // Download and compare
    double* Ax_h = (double*)malloc(dim * sizeof(double));
    double* b_h  = (double*)malloc(dim * sizeof(double));
    cudaMemcpy(Ax_h, Ax_d, dim * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(b_h,  b_d,  dim * sizeof(double), cudaMemcpyDeviceToHost);

    double res_norm = 0, b_norm = 0;
    for (int i = 0; i < dim; i++) {
        double diff = Ax_h[i] - b_h[i];
        res_norm += diff * diff;
        b_norm   += b_h[i] * b_h[i];
    }
    res_norm = sqrt(res_norm);
    b_norm   = sqrt(b_norm);
    printf("  ||Ax - b|| / ||b|| = %.2e  [%s]\n",
           res_norm / b_norm,
           (res_norm / b_norm < tol * 100) ? "PASSED" : "FAILED");

    // Also check ||x - x_exact||_inf  (x_exact = ones in reordered space)
    double* x_h = (double*)malloc(dim * sizeof(double));
    double* x_orig = (double*)malloc(dim * sizeof(double));
    cudaMemcpy(x_h, x_d, dim * sizeof(double), cudaMemcpyDeviceToHost);
    vectorRecover(dim, x_h, x_orig, coo.reorderList);
    double max_err = 0;
    for (int i = 0; i < dim; i++) {
        double e = fabs(x_orig[i] - 1.0);
        if (e > max_err) max_err = e;
    }
    printf("  ||x - x_exact||_inf = %.2e  [%s]\n",
           max_err, (max_err < 1e-6) ? "PASSED" : "CHECK TOL");

    printf("=================================================================\n");

    // Cleanup
    free(ones_h); free(x_exact_h); free(x_h); free(x_orig);
    free(Ax_h); free(b_h);
    cudaFree(x_d); cudaFree(Ax_d); cudaFree(b_d); cudaFree(inv_diag_d);
    cudaFree(b_f_d); cudaFree(inv_diag_f_d);
    ehybFreeDevice(&ehyb_d, biasIdxBlock_d);
    ehybFreeDeviceF(&ehybf_d);

    return 0;
}
