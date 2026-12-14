// pcg_solver.cu — PCG solver implementation
// EHYB + diagonal preconditioner, unpreconditioned CG, cuSPARSE comparison
// Optimized: device-side scalar math, minimal CPU-GPU syncs

#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include "pcg_solver.h"
#include "kernel.h"

// =====================================================================
// Device-side scalar kernels — keep alpha/beta/convergence on GPU
// =====================================================================

// alpha = rz / pAp;  neg_alpha = -alpha
__global__ void kernelComputeAlpha(const double* rz, const double* pAp,
                                   double* alpha, double* neg_alpha)
{
    double a = *rz / *pAp;
    *alpha = a;
    *neg_alpha = -a;
}

// beta = rz_new / rz_old;  then rz_old = rz_new
__global__ void kernelComputeBeta(double* rz, const double* rz_new, double* beta)
{
    double b = *rz_new / *rz;
    *beta = b;
    *rz = *rz_new;
}

// converged[0] = (rnorm < tol * bnorm) ? 1 : 0
__global__ void kernelCheckConvergence(const double* rnorm, const double* bnorm,
                                       double tol, int* converged)
{
    *converged = (*rnorm < tol * (*bnorm)) ? 1 : 0;
}

// one = 1.0 (constant on device)
__global__ void kernelSetOne(double* p) { *p = 1.0; }

// =====================================================================
// L2 cache persistence helpers (sm_80+)
// =====================================================================
static int setupL2Persist(const void* ptr, size_t bytes, cudaStream_t stream)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major * 10 + prop.minor < 80) return 0;

    size_t l2Reserve = (size_t)(prop.l2CacheSize * 0.75);
    if (l2Reserve > bytes) l2Reserve = bytes;

    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2Reserve);

    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr  = (void*)ptr;
    attr.accessPolicyWindow.num_bytes  = bytes;
    attr.accessPolicyWindow.hitRatio   = 1.0f;
    attr.accessPolicyWindow.hitProp    = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp   = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);

    printf("  L2 persistence: reserving %.2f MB for vector (%.2f MB), L2 total %.2f MB\n",
           l2Reserve / (1024.0*1024.0), bytes / (1024.0*1024.0),
           prop.l2CacheSize / (1024.0*1024.0));
    return 1;
}

static void teardownL2Persist(cudaStream_t stream)
{
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaCtxResetPersistingL2Cache();
}

// =====================================================================
// pcg_solve_ehyb — Preconditioned CG (diagonal preconditioner)
// Optimized: all scalar math on GPU, single sync per iteration
// =====================================================================
PCGResult pcg_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol,
    int sizeER)
{
    PCGResult res = {0};

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    // Device pointer mode: dot/nrm2 write results to device memory
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // Working vectors
    double *r_d, *z_d, *p_d, *Ap_d;
    cudaMalloc(&r_d,  dim * sizeof(double));
    cudaMalloc(&z_d,  dim * sizeof(double));
    cudaMalloc(&p_d,  dim * sizeof(double));
    cudaMalloc(&Ap_d, dim * sizeof(double));

    // Device-side scalars
    double *rz_d, *rz_new_d, *pAp_d, *alpha_d, *neg_alpha_d, *beta_d;
    double *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rz_d,        sizeof(double));
    cudaMalloc(&rz_new_d,    sizeof(double));
    cudaMalloc(&pAp_d,       sizeof(double));
    cudaMalloc(&alpha_d,     sizeof(double));
    cudaMalloc(&neg_alpha_d, sizeof(double));
    cudaMalloc(&beta_d,      sizeof(double));
    cudaMalloc(&rnorm_d,     sizeof(double));
    cudaMalloc(&bnorm_d,     sizeof(double));
    cudaMalloc(&one_d,       sizeof(double));
    kernelSetOne<<<1,1>>>(one_d);

    // Convergence flag (device + pinned host for async copy)
    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // --- Initialize (use host-mode temporarily for setup) ---
    // Switch to host mode for the initial copy
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, b_d, 1, r_d, 1); // r = b (x0=0)
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // z = inv_diag .* r
    applyDiagScale(dim, inv_diag_d, r_d, z_d);

    // p = z
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, z_d, 1, p_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // rz = dot(r, z), bnorm = ||b||
    cublasDdot(cublas, dim, r_d, 1, z_d, 1, rz_d);
    cublasDnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 cache persistence for p_d (SpMV input vector)
    // Tested: pinning ER arrays (colER 5.9MB + valER 11.8MB) in L2 alongside
    // the input vector caused ~6% slowdown on A100 (A2 matrix, 1.55M ER NNZ
    // = 3.6% of total). The ER L2 reservation evicts BlockELL streaming data,
    // which is the dominant kernel. Input vector pinning alone is optimal.
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_d, dim * sizeof(double), stream);
    (void)sizeER;

    cudaDeviceSynchronize(); // ensure setup is done before timing

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_stop);

    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s);
    cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        // Ap = A * p
        cudaEventRecord(spmv_s);
        ehybSpMV(ehyb_d, biasIdxBlock_d, p_d, Ap_d);
        cudaEventRecord(spmv_e);

        // pAp = dot(p, Ap)
        cublasDdot(cublas, dim, p_d, 1, Ap_d, 1, pAp_d);

        // alpha = rz / pAp;  neg_alpha = -alpha
        kernelComputeAlpha<<<1,1>>>(rz_d, pAp_d, alpha_d, neg_alpha_d);

        // x += alpha * p
        cublasDaxpy(cublas, dim, alpha_d, p_d, 1, x_d, 1);

        // r -= alpha * Ap
        cublasDaxpy(cublas, dim, neg_alpha_d, Ap_d, 1, r_d, 1);

        // rnorm = ||r||
        cublasDnrm2(cublas, dim, r_d, 1, rnorm_d);

        // Check convergence on device, copy flag to pinned host
        kernelCheckConvergence<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize(); // single sync per iteration

        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        if (*conv_h) { ++iter; break; }

        // z = inv_diag .* r
        applyDiagScale(dim, inv_diag_d, r_d, z_d);

        // rz_new = dot(r, z)
        cublasDdot(cublas, dim, r_d, 1, z_d, 1, rz_new_d);

        // beta = rz_new / rz;  rz = rz_new
        kernelComputeBeta<<<1,1>>>(rz_d, rz_new_d, beta_d);

        // p = z + beta * p  =>  p *= beta; p += z
        cublasDscal(cublas, dim, beta_d, p_d, 1);
        cublasDaxpy(cublas, dim, one_d, z_d, 1, p_d, 1);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    // Read final residual norm back
    double rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(double), cudaMemcpyDeviceToHost);

    res.iterations     = iter;
    res.residual_norm  = rnorm_h / bnorm_h;
    res.solve_time_ms  = (double)total_ms;
    res.spmv_time_ms   = (double)spmv_accum;
    res.precond_time_ms = 0;
    res.blas_time_ms   = 0;

    cudaFree(r_d); cudaFree(z_d); cudaFree(p_d); cudaFree(Ap_d);
    cudaFree(rz_d); cudaFree(rz_new_d); cudaFree(pAp_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    cublasDestroy(cublas);
    return res;
}

// =====================================================================
// cg_solve_ehyb — Unpreconditioned CG (optimized)
// =====================================================================
PCGResult cg_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol)
{
    PCGResult res = {0};

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    double *r_d, *p_d, *Ap_d;
    cudaMalloc(&r_d,  dim * sizeof(double));
    cudaMalloc(&p_d,  dim * sizeof(double));
    cudaMalloc(&Ap_d, dim * sizeof(double));

    // Device scalars
    double *rr_d, *rr_new_d, *pAp_d, *alpha_d, *neg_alpha_d, *beta_d;
    double *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rr_d,        sizeof(double));
    cudaMalloc(&rr_new_d,    sizeof(double));
    cudaMalloc(&pAp_d,       sizeof(double));
    cudaMalloc(&alpha_d,     sizeof(double));
    cudaMalloc(&neg_alpha_d, sizeof(double));
    cudaMalloc(&beta_d,      sizeof(double));
    cudaMalloc(&rnorm_d,     sizeof(double));
    cudaMalloc(&bnorm_d,     sizeof(double));
    cudaMalloc(&one_d,       sizeof(double));
    kernelSetOne<<<1,1>>>(one_d);

    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // r = b,  p = b  (x0 = 0)
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, b_d, 1, r_d, 1);
    cublasDcopy(cublas, dim, b_d, 1, p_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // rr = dot(r, r), bnorm = ||b||
    cublasDdot(cublas, dim, r_d, 1, r_d, 1, rr_d);
    cublasDnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 cache persistence for p_d (SpMV input vector)
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_d, dim * sizeof(double), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start); cudaEventCreate(&t_stop);

    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s);
    cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        cudaEventRecord(spmv_s);
        ehybSpMV(ehyb_d, biasIdxBlock_d, p_d, Ap_d);
        cudaEventRecord(spmv_e);

        cublasDdot(cublas, dim, p_d, 1, Ap_d, 1, pAp_d);

        // alpha = rr / pAp  (reuse same kernel — rr plays role of rz)
        kernelComputeAlpha<<<1,1>>>(rr_d, pAp_d, alpha_d, neg_alpha_d);

        cublasDaxpy(cublas, dim, alpha_d, p_d, 1, x_d, 1);
        cublasDaxpy(cublas, dim, neg_alpha_d, Ap_d, 1, r_d, 1);

        cublasDnrm2(cublas, dim, r_d, 1, rnorm_d);

        kernelCheckConvergence<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        if (*conv_h) { ++iter; break; }

        cublasDdot(cublas, dim, r_d, 1, r_d, 1, rr_new_d);

        // beta = rr_new / rr;  rr = rr_new
        kernelComputeBeta<<<1,1>>>(rr_d, rr_new_d, beta_d);

        cublasDscal(cublas, dim, beta_d, p_d, 1);
        cublasDaxpy(cublas, dim, one_d, r_d, 1, p_d, 1);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    double rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(double), cudaMemcpyDeviceToHost);

    res.iterations     = iter;
    res.residual_norm  = rnorm_h / bnorm_h;
    res.solve_time_ms  = (double)total_ms;
    res.spmv_time_ms   = (double)spmv_accum;
    res.precond_time_ms = 0;
    res.blas_time_ms   = 0;

    cudaFree(r_d); cudaFree(p_d); cudaFree(Ap_d);
    cudaFree(rr_d); cudaFree(rr_new_d); cudaFree(pAp_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    cublasDestroy(cublas);
    return res;
}

// =====================================================================
// pcg_solve_ehyb_float — Float PCG (diagonal preconditioner)
// All vectors and SpMV in float; scalar GPU kernels in float.
// =====================================================================

// Float scalar kernels
__global__ void kernelComputeAlphaF(const float* rz, const float* pAp,
                                     float* alpha, float* neg_alpha)
{
    float a = *rz / *pAp;
    *alpha = a;
    *neg_alpha = -a;
}

__global__ void kernelComputeBetaF(float* rz, const float* rz_new, float* beta)
{
    float b = *rz_new / *rz;
    *beta = b;
    *rz = *rz_new;
}

__global__ void kernelCheckConvergenceF(const float* rnorm, const float* bnorm,
                                         float tol, int* converged)
{
    *converged = (*rnorm < tol * (*bnorm)) ? 1 : 0;
}

__global__ void kernelSetOneF(float* p) { *p = 1.0f; }

PCGResult pcg_solve_ehyb_float(
    matrixEHYBf*  ehybf_d,
    const float*  inv_diag_d,
    const float*  b_d,
    float*        x_d,
    int dim, int max_iter, double tol)
{
    PCGResult res = {0};

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    float *r_d, *z_d, *p_d, *Ap_d;
    cudaMalloc(&r_d,  dim * sizeof(float));
    cudaMalloc(&z_d,  dim * sizeof(float));
    cudaMalloc(&p_d,  dim * sizeof(float));
    cudaMalloc(&Ap_d, dim * sizeof(float));

    float *rz_d, *rz_new_d, *pAp_d, *alpha_d, *neg_alpha_d, *beta_d;
    float *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rz_d,        sizeof(float));
    cudaMalloc(&rz_new_d,    sizeof(float));
    cudaMalloc(&pAp_d,       sizeof(float));
    cudaMalloc(&alpha_d,     sizeof(float));
    cudaMalloc(&neg_alpha_d, sizeof(float));
    cudaMalloc(&beta_d,      sizeof(float));
    cudaMalloc(&rnorm_d,     sizeof(float));
    cudaMalloc(&bnorm_d,     sizeof(float));
    cudaMalloc(&one_d,       sizeof(float));
    kernelSetOneF<<<1,1>>>(one_d);

    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // r = b (x0=0)
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasScopy(cublas, dim, b_d, 1, r_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // z = inv_diag .* r
    applyDiagScaleF(dim, inv_diag_d, r_d, z_d);

    // p = z
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasScopy(cublas, dim, z_d, 1, p_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // rz = dot(r, z), bnorm = ||b||
    cublasSdot(cublas, dim, r_d, 1, z_d, 1, rz_d);
    cublasSnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 cache persistence for p_d
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_d, dim * sizeof(float), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_stop);

    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s);
    cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        // Ap = A * p
        cudaEventRecord(spmv_s);
        ehybSpMVf(ehybf_d, p_d, Ap_d);
        cudaEventRecord(spmv_e);

        // pAp = dot(p, Ap)
        cublasSdot(cublas, dim, p_d, 1, Ap_d, 1, pAp_d);

        kernelComputeAlphaF<<<1,1>>>(rz_d, pAp_d, alpha_d, neg_alpha_d);

        // x += alpha * p
        cublasSaxpy(cublas, dim, alpha_d, p_d, 1, x_d, 1);

        // r -= alpha * Ap
        cublasSaxpy(cublas, dim, neg_alpha_d, Ap_d, 1, r_d, 1);

        // rnorm = ||r||
        cublasSnrm2(cublas, dim, r_d, 1, rnorm_d);

        kernelCheckConvergenceF<<<1,1>>>(rnorm_d, bnorm_d, (float)tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        if (*conv_h) { ++iter; break; }

        // z = inv_diag .* r
        applyDiagScaleF(dim, inv_diag_d, r_d, z_d);

        cublasSdot(cublas, dim, r_d, 1, z_d, 1, rz_new_d);

        kernelComputeBetaF<<<1,1>>>(rz_d, rz_new_d, beta_d);

        // p = z + beta * p
        cublasSscal(cublas, dim, beta_d, p_d, 1);
        cublasSaxpy(cublas, dim, one_d, z_d, 1, p_d, 1);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    float rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(float), cudaMemcpyDeviceToHost);

    res.iterations     = iter;
    res.residual_norm  = (double)rnorm_h / (double)bnorm_h;
    res.solve_time_ms  = (double)total_ms;
    res.spmv_time_ms   = (double)spmv_accum;
    res.precond_time_ms = 0;
    res.blas_time_ms   = 0;

    cudaFree(r_d); cudaFree(z_d); cudaFree(p_d); cudaFree(Ap_d);
    cudaFree(rz_d); cudaFree(rz_new_d); cudaFree(pAp_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    cublasDestroy(cublas);
    return res;
}

// =====================================================================
// pcg_solve_cusparse — PCG with cuSPARSE CSR SpMV (optimized)
// =====================================================================
PCGResult pcg_solve_cusparse(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol)
{
    PCGResult res = {0};

    // Upload CSR matrix to device
    int    *rowPtr_d, *colIdx_d;
    double *values_d;
    cudaMalloc(&rowPtr_d, (dim + 1) * sizeof(int));
    cudaMalloc(&colIdx_d, nnz * sizeof(int));
    cudaMalloc(&values_d, nnz * sizeof(double));
    cudaMemcpy(rowPtr_d, rowPtr, (dim + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(colIdx_d, colIdx, nnz * sizeof(int),       cudaMemcpyHostToDevice);
    cudaMemcpy(values_d, values, nnz * sizeof(double),    cudaMemcpyHostToDevice);

    // cuSPARSE setup
    cusparseHandle_t sp;
    cusparseCreate(&sp);

    cusparseSpMatDescr_t matA;
    cusparseCreateCsr(&matA, dim, dim, nnz,
                      rowPtr_d, colIdx_d, values_d,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);

    double *p_vec_d, *Ap_vec_d;
    cudaMalloc(&p_vec_d,  dim * sizeof(double));
    cudaMalloc(&Ap_vec_d, dim * sizeof(double));

    cusparseDnVecDescr_t vecP, vecAp;
    cusparseCreateDnVec(&vecP,  dim, p_vec_d,  CUDA_R_64F);
    cusparseCreateDnVec(&vecAp, dim, Ap_vec_d, CUDA_R_64F);

    double alpha_sp = 1.0, beta_sp = 0.0;
    size_t bufSize = 0;
    cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha_sp, matA, vecP, &beta_sp, vecAp,
                            CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufSize);
    void *spBuf = NULL;
    if (bufSize > 0) cudaMalloc(&spBuf, bufSize);

    // cuBLAS — device pointer mode
    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    double *r_d, *z_d;
    cudaMalloc(&r_d, dim * sizeof(double));
    cudaMalloc(&z_d, dim * sizeof(double));

    // Device scalars
    double *rz_d, *rz_new_d, *pAp_d, *alpha_d, *neg_alpha_d, *beta_d;
    double *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rz_d,        sizeof(double));
    cudaMalloc(&rz_new_d,    sizeof(double));
    cudaMalloc(&pAp_d,       sizeof(double));
    cudaMalloc(&alpha_d,     sizeof(double));
    cudaMalloc(&neg_alpha_d, sizeof(double));
    cudaMalloc(&beta_d,      sizeof(double));
    cudaMalloc(&rnorm_d,     sizeof(double));
    cudaMalloc(&bnorm_d,     sizeof(double));
    cudaMalloc(&one_d,       sizeof(double));
    kernelSetOne<<<1,1>>>(one_d);

    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // r = b, z = inv_diag.*r, p = z
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, b_d, 1, r_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
    applyDiagScale(dim, inv_diag_d, r_d, z_d);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, z_d, 1, p_vec_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    cublasDdot(cublas, dim, r_d, 1, z_d, 1, rz_d);
    cublasDnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 cache persistence for p_vec_d (SpMV input vector)
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_vec_d, dim * sizeof(double), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start); cudaEventCreate(&t_stop);

    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s);
    cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        // Ap = A * p  (cuSPARSE)
        cudaEventRecord(spmv_s);
        cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha_sp, matA, vecP, &beta_sp, vecAp,
                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, spBuf);
        cudaEventRecord(spmv_e);

        cublasDdot(cublas, dim, p_vec_d, 1, Ap_vec_d, 1, pAp_d);

        kernelComputeAlpha<<<1,1>>>(rz_d, pAp_d, alpha_d, neg_alpha_d);

        cublasDaxpy(cublas, dim, alpha_d, p_vec_d, 1, x_d, 1);
        cublasDaxpy(cublas, dim, neg_alpha_d, Ap_vec_d, 1, r_d, 1);

        cublasDnrm2(cublas, dim, r_d, 1, rnorm_d);

        kernelCheckConvergence<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        if (*conv_h) { ++iter; break; }

        // z = inv_diag .* r
        applyDiagScale(dim, inv_diag_d, r_d, z_d);

        cublasDdot(cublas, dim, r_d, 1, z_d, 1, rz_new_d);

        kernelComputeBeta<<<1,1>>>(rz_d, rz_new_d, beta_d);

        cublasDscal(cublas, dim, beta_d, p_vec_d, 1);
        cublasDaxpy(cublas, dim, one_d, z_d, 1, p_vec_d, 1);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    double rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(double), cudaMemcpyDeviceToHost);

    res.iterations     = iter;
    res.residual_norm  = rnorm_h / bnorm_h;
    res.solve_time_ms  = (double)total_ms;
    res.spmv_time_ms   = (double)spmv_accum;
    res.precond_time_ms = 0;
    res.blas_time_ms   = 0;

    // Cleanup
    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecAp);
    cusparseDestroySpMat(matA);
    cusparseDestroy(sp);
    cublasDestroy(cublas);
    cudaFree(r_d); cudaFree(z_d);
    cudaFree(p_vec_d); cudaFree(Ap_vec_d);
    cudaFree(rowPtr_d); cudaFree(colIdx_d); cudaFree(values_d);
    if (spBuf) cudaFree(spBuf);
    cudaFree(rz_d); cudaFree(rz_new_d); cudaFree(pAp_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    return res;
}

// =====================================================================
// pcg_solve_cusparse_float — Float PCG with cuSPARSE CSR SpMV
// =====================================================================
PCGResult pcg_solve_cusparse_float(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const float*  inv_diag_d,
    const float*  b_d,
    float*        x_d,
    int dim, int max_iter, double tol)
{
    PCGResult res = {0};

    // Upload CSR as float
    int *rowPtr_d, *colIdx_d;
    float *values_f_d;
    cudaMalloc(&rowPtr_d, (dim + 1) * sizeof(int));
    cudaMalloc(&colIdx_d, nnz * sizeof(int));
    cudaMalloc(&values_f_d, nnz * sizeof(float));
    cudaMemcpy(rowPtr_d, rowPtr, (dim + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(colIdx_d, colIdx, nnz * sizeof(int),       cudaMemcpyHostToDevice);

    // Convert values double→float on host then upload
    float* vals_f_h = (float*)malloc(nnz * sizeof(float));
    for (int i = 0; i < nnz; i++) vals_f_h[i] = (float)values[i];
    cudaMemcpy(values_f_d, vals_f_h, nnz * sizeof(float), cudaMemcpyHostToDevice);
    free(vals_f_h);

    // cuSPARSE setup (float)
    cusparseHandle_t sp;
    cusparseCreate(&sp);

    cusparseSpMatDescr_t matA;
    cusparseCreateCsr(&matA, dim, dim, nnz,
                      rowPtr_d, colIdx_d, values_f_d,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    float *p_vec_d, *Ap_vec_d;
    cudaMalloc(&p_vec_d,  dim * sizeof(float));
    cudaMalloc(&Ap_vec_d, dim * sizeof(float));

    cusparseDnVecDescr_t vecP, vecAp;
    cusparseCreateDnVec(&vecP,  dim, p_vec_d,  CUDA_R_32F);
    cusparseCreateDnVec(&vecAp, dim, Ap_vec_d, CUDA_R_32F);

    float alpha_sp = 1.0f, beta_sp = 0.0f;
    size_t bufSize = 0;
    cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha_sp, matA, vecP, &beta_sp, vecAp,
                            CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &bufSize);
    void *spBuf = NULL;
    if (bufSize > 0) cudaMalloc(&spBuf, bufSize);

    // cuBLAS — device pointer mode, float
    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    float *r_d, *z_d;
    cudaMalloc(&r_d, dim * sizeof(float));
    cudaMalloc(&z_d, dim * sizeof(float));

    float *rz_d, *rz_new_d, *pAp_d, *alpha_d, *neg_alpha_d, *beta_d;
    float *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rz_d,        sizeof(float));
    cudaMalloc(&rz_new_d,    sizeof(float));
    cudaMalloc(&pAp_d,       sizeof(float));
    cudaMalloc(&alpha_d,     sizeof(float));
    cudaMalloc(&neg_alpha_d, sizeof(float));
    cudaMalloc(&beta_d,      sizeof(float));
    cudaMalloc(&rnorm_d,     sizeof(float));
    cudaMalloc(&bnorm_d,     sizeof(float));
    cudaMalloc(&one_d,       sizeof(float));
    kernelSetOneF<<<1,1>>>(one_d);

    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // r = b, z = inv_diag.*r, p = z
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasScopy(cublas, dim, b_d, 1, r_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
    applyDiagScaleF(dim, inv_diag_d, r_d, z_d);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasScopy(cublas, dim, z_d, 1, p_vec_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    cublasSdot(cublas, dim, r_d, 1, z_d, 1, rz_d);
    cublasSnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 cache persistence for p_vec_d
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_vec_d, dim * sizeof(float), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start); cudaEventCreate(&t_stop);

    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s);
    cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        cudaEventRecord(spmv_s);
        cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha_sp, matA, vecP, &beta_sp, vecAp,
                     CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, spBuf);
        cudaEventRecord(spmv_e);

        cublasSdot(cublas, dim, p_vec_d, 1, Ap_vec_d, 1, pAp_d);

        kernelComputeAlphaF<<<1,1>>>(rz_d, pAp_d, alpha_d, neg_alpha_d);

        cublasSaxpy(cublas, dim, alpha_d, p_vec_d, 1, x_d, 1);
        cublasSaxpy(cublas, dim, neg_alpha_d, Ap_vec_d, 1, r_d, 1);

        cublasSnrm2(cublas, dim, r_d, 1, rnorm_d);

        kernelCheckConvergenceF<<<1,1>>>(rnorm_d, bnorm_d, (float)tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        if (*conv_h) { ++iter; break; }

        applyDiagScaleF(dim, inv_diag_d, r_d, z_d);

        cublasSdot(cublas, dim, r_d, 1, z_d, 1, rz_new_d);

        kernelComputeBetaF<<<1,1>>>(rz_d, rz_new_d, beta_d);

        cublasSscal(cublas, dim, beta_d, p_vec_d, 1);
        cublasSaxpy(cublas, dim, one_d, z_d, 1, p_vec_d, 1);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    float rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(float), cudaMemcpyDeviceToHost);

    res.iterations     = iter;
    res.residual_norm  = (double)rnorm_h / (double)bnorm_h;
    res.solve_time_ms  = (double)total_ms;
    res.spmv_time_ms   = (double)spmv_accum;
    res.precond_time_ms = 0;
    res.blas_time_ms   = 0;

    cusparseDestroyDnVec(vecP);
    cusparseDestroyDnVec(vecAp);
    cusparseDestroySpMat(matA);
    cusparseDestroy(sp);
    cublasDestroy(cublas);
    cudaFree(r_d); cudaFree(z_d);
    cudaFree(p_vec_d); cudaFree(Ap_vec_d);
    cudaFree(rowPtr_d); cudaFree(colIdx_d); cudaFree(values_f_d);
    if (spBuf) cudaFree(spBuf);
    cudaFree(rz_d); cudaFree(rz_new_d); cudaFree(pAp_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    return res;
}
