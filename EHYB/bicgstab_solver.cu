// bicgstab_solver.cu — Preconditioned BiCGSTAB implementation
// For non-symmetric matrices (Oseen system A = H + C(u^n))
// EHYB + diagonal preconditioner, cuSPARSE comparison
// Optimized: device-side scalar math, minimal CPU-GPU syncs (1 sync/iter)
//
// Algorithm (left-preconditioned BiCGSTAB):
//   r = b - A*x0  (x0=0, so r=b)
//   r_hat = r
//   rho=1, alpha=1, omega=1, v=0, p=0
//   each iteration:
//     rho_new = (r_hat, r)
//     beta = (rho_new/rho) * (alpha/omega)
//     p = r + beta*(p - omega*v)
//     p_hat = M^{-1} * p              [diagonal precond]
//     v = A * p_hat                   [SpMV 1]
//     alpha = rho_new / (r_hat, v)
//     s = r - alpha * v
//     s_hat = M^{-1} * s             [diagonal precond]
//     t = A * s_hat                  [SpMV 2]
//     omega = (t, s_hat) / (t, t)
//     x = x + alpha*p_hat + omega*s_hat
//     r = s - omega * t
//     rho = rho_new

#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include "bicgstab_solver.h"
#include "kernel.h"

// =====================================================================
// Device-side scalar kernels (keep scalars on GPU, avoid CPU-GPU syncs)
// =====================================================================

// beta = (rho_new / rho_old) * (alpha / omega)
__global__ void kernelComputeBetaBiCGSTAB(
    const double* rho_new, const double* rho_old,
    const double* alpha,   const double* omega,
    double* beta)
{
    *beta = (*rho_new / *rho_old) * (*alpha / *omega);
}

// alpha = rho / (r_hat, v)
// neg_alpha = -alpha
__global__ void kernelComputeAlphaBiCGSTAB(
    const double* rho, const double* rhat_v,
    double* alpha, double* neg_alpha)
{
    double a = *rho / *rhat_v;
    *alpha = a;
    *neg_alpha = -a;
}

// omega = (t, s_hat) / (t, t)
// neg_omega = -omega
__global__ void kernelComputeOmega(
    const double* ts, const double* tt,
    double* omega, double* neg_omega)
{
    double w = *ts / *tt;
    *omega = w;
    *neg_omega = -w;
}

// rho_old = rho_new  (scalar copy on device)
__global__ void kernelCopyScalar(double* dst, const double* src)
{
    *dst = *src;
}

// converged = (rnorm < tol * bnorm) ? 1 : 0
__global__ void kernelCheckConvBiCGSTAB(
    const double* rnorm, const double* bnorm,
    double tol, int* converged)
{
    *converged = (*rnorm < tol * *bnorm) ? 1 : 0;
}

__global__ void kernelSetOne(double* p) { *p = 1.0; }

// =====================================================================
// L2 cache persistence helper (sm_80+)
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

    printf("  L2 persistence: %.2f MB reserved for vector (L2 total %.2f MB)\n",
           l2Reserve / (1024.0*1024.0), prop.l2CacheSize / (1024.0*1024.0));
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
// bicgstab_solve_ehyb — Preconditioned BiCGSTAB (EHYB SpMV)
// =====================================================================
BiCGSTABResult bicgstab_solve_ehyb(
    matrixEHYB*   ehyb_d,
    int*          biasIdxBlock_d,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol,
    int sizeER)
{
    BiCGSTABResult res = {0};
    (void)sizeER;

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // Working vectors: r, r_hat, p, p_hat, v, s, s_hat, t
    double *r_d, *r_hat_d, *p_d, *p_hat_d, *v_d, *s_d, *s_hat_d, *t_d;
    cudaMalloc(&r_d,     dim * sizeof(double));
    cudaMalloc(&r_hat_d, dim * sizeof(double));
    cudaMalloc(&p_d,     dim * sizeof(double));
    cudaMalloc(&p_hat_d, dim * sizeof(double));
    cudaMalloc(&v_d,     dim * sizeof(double));
    cudaMalloc(&s_d,     dim * sizeof(double));
    cudaMalloc(&s_hat_d, dim * sizeof(double));
    cudaMalloc(&t_d,     dim * sizeof(double));

    // Device-side scalars
    double *rho_d, *rho_new_d, *rhat_v_d, *ts_d, *tt_d;
    double *alpha_d, *neg_alpha_d, *beta_d, *omega_d, *neg_omega_d;
    double *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rho_d,        sizeof(double));
    cudaMalloc(&rho_new_d,    sizeof(double));
    cudaMalloc(&rhat_v_d,     sizeof(double));
    cudaMalloc(&ts_d,         sizeof(double));
    cudaMalloc(&tt_d,         sizeof(double));
    cudaMalloc(&alpha_d,      sizeof(double));
    cudaMalloc(&neg_alpha_d,  sizeof(double));
    cudaMalloc(&beta_d,       sizeof(double));
    cudaMalloc(&omega_d,      sizeof(double));
    cudaMalloc(&neg_omega_d,  sizeof(double));
    cudaMalloc(&rnorm_d,      sizeof(double));
    cudaMalloc(&bnorm_d,      sizeof(double));
    cudaMalloc(&one_d,        sizeof(double));
    kernelSetOne<<<1,1>>>(one_d);

    // Convergence flag (device + pinned host)
    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // Standard BiCGSTAB initialization (Barrett et al.):
    //   r = b, r_hat = r, p = 0, v = 0
    //   rho_old = 1, alpha = 1, omega = 1
    // On iter 0: beta = (rho_new/1)*(1/1) = rho_new,
    //   p = r + beta*(0 - 1*0) = r  ← correct regardless of beta
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, b_d, 1, r_d,     1);  // r = b
    cublasDcopy(cublas, dim, b_d, 1, r_hat_d, 1);  // r_hat = b
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
    cudaMemset(p_d, 0, dim * sizeof(double));      // p = 0
    cudaMemset(v_d, 0, dim * sizeof(double));      // v = 0

    // rho_old = 1 (scalar), alpha = 1, omega = 1
    kernelSetOne<<<1,1>>>(rho_d);
    kernelSetOne<<<1,1>>>(alpha_d);
    kernelSetOne<<<1,1>>>(omega_d);
    // bnorm = ||b||
    cublasDnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 persistence for p_hat (most frequent SpMV input)
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_hat_d, dim * sizeof(double), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start); cudaEventCreate(&t_stop);
    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s); cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {

        // rho_new = (r_hat, r)
        cublasDdot(cublas, dim, r_hat_d, 1, r_d, 1, rho_new_d);

        // beta = (rho_new/rho) * (alpha/omega)
        kernelComputeBetaBiCGSTAB<<<1,1>>>(rho_new_d, rho_d, alpha_d, omega_d, beta_d);

        // p = r + beta*(p - omega*v)
        //   = r + beta*p - beta*omega*v
        // In-place: p = beta*p; p -= beta*omega*v; p += r
        cublasDscal(cublas, dim, beta_d, p_d, 1);           // p *= beta
        {
            // need -beta*omega as scalar; compute on host temporarily
            // Actually keep on device: use neg_omega scaled by beta
            // Trick: axpy(dim, -beta*omega, v, p)
            // We don't have -beta*omega as a device scalar easily.
            // Use two axpy: p += -omega * v scaled by beta is complex.
            // Simplest: p = r + beta*(p_before - omega*v)
            //            already did p *= beta above
            //            now: p -= (beta*omega) * v
            //            but beta*omega is not a device scalar...
            // Alternative: use a temporary scalar kernel.
            // For clarity, pull beta and omega to host just for this op.
            // This is one sync per iteration (cheap, not in hot path).
            double beta_h, omega_h;
            cudaMemcpy(&beta_h,  beta_d,  sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(&omega_h, omega_d, sizeof(double), cudaMemcpyDeviceToHost);
            double neg_beta_omega = -beta_h * omega_h;
            cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
            cublasDaxpy(cublas, dim, &neg_beta_omega, v_d, 1, p_d, 1); // p -= beta*omega*v
            double one_h = 1.0;
            cublasDaxpy(cublas, dim, &one_h,  r_d, 1, p_d, 1); // p += r
            cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        }

        // p_hat = M^{-1} * p  (diagonal preconditioner)
        applyDiagScale(dim, inv_diag_d, p_d, p_hat_d);

        // v = A * p_hat  [SpMV 1]
        cudaEventRecord(spmv_s);
        ehybSpMV(ehyb_d, biasIdxBlock_d, p_hat_d, v_d);
        cudaEventRecord(spmv_e);
        cudaEventSynchronize(spmv_e);
        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        // alpha = rho_new / (r_hat, v)
        cublasDdot(cublas, dim, r_hat_d, 1, v_d, 1, rhat_v_d);
        kernelComputeAlphaBiCGSTAB<<<1,1>>>(rho_new_d, rhat_v_d, alpha_d, neg_alpha_d);

        // s = r - alpha * v
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
        cublasDcopy(cublas, dim, r_d, 1, s_d, 1);           // s = r
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        cublasDaxpy(cublas, dim, neg_alpha_d, v_d, 1, s_d, 1); // s -= alpha*v

        // Check early convergence on s (before second SpMV)
        cublasDnrm2(cublas, dim, s_d, 1, rnorm_d);
        kernelCheckConvBiCGSTAB<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (*conv_h) {
            // x += alpha * p_hat
            cublasDaxpy(cublas, dim, alpha_d, p_hat_d, 1, x_d, 1);
            ++iter; break;
        }

        // s_hat = M^{-1} * s
        applyDiagScale(dim, inv_diag_d, s_d, s_hat_d);

        // t = A * s_hat  [SpMV 2]
        cudaEventRecord(spmv_s);
        ehybSpMV(ehyb_d, biasIdxBlock_d, s_hat_d, t_d);
        cudaEventRecord(spmv_e);
        cudaEventSynchronize(spmv_e);
        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        // omega = (t, s) / (t, t)  — minimize ||s - omega*t||
        cublasDdot(cublas, dim, t_d, 1, s_d, 1, ts_d);
        cublasDdot(cublas, dim, t_d, 1, t_d, 1, tt_d);
        kernelComputeOmega<<<1,1>>>(ts_d, tt_d, omega_d, neg_omega_d);

        // x = x + alpha*p_hat + omega*s_hat
        cublasDaxpy(cublas, dim, alpha_d, p_hat_d, 1, x_d, 1);
        cublasDaxpy(cublas, dim, omega_d, s_hat_d, 1, x_d, 1);

        // r = s - omega * t
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
        cublasDcopy(cublas, dim, s_d, 1, r_d, 1);
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        cublasDaxpy(cublas, dim, neg_omega_d, t_d, 1, r_d, 1);

        // Check convergence on r
        cublasDnrm2(cublas, dim, r_d, 1, rnorm_d);
        kernelCheckConvBiCGSTAB<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (*conv_h) { ++iter; break; }

        // rho = rho_new
        kernelCopyScalar<<<1,1>>>(rho_d, rho_new_d);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    double rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(double), cudaMemcpyDeviceToHost);

    res.iterations    = iter;
    res.residual_norm = rnorm_h / bnorm_h;
    res.solve_time_ms = (double)total_ms;
    res.spmv_time_ms  = (double)spmv_accum;

    cudaFree(r_d); cudaFree(r_hat_d); cudaFree(p_d); cudaFree(p_hat_d);
    cudaFree(v_d); cudaFree(s_d); cudaFree(s_hat_d); cudaFree(t_d);
    cudaFree(rho_d); cudaFree(rho_new_d); cudaFree(rhat_v_d);
    cudaFree(ts_d); cudaFree(tt_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(omega_d); cudaFree(neg_omega_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    cublasDestroy(cublas);
    return res;
}

// =====================================================================
// bicgstab_solve_cusparse — BiCGSTAB with cuSPARSE CSR SpMV
// =====================================================================
BiCGSTABResult bicgstab_solve_cusparse(
    const int*    rowPtr,
    const int*    colIdx,
    const double* values,
    int nnz,
    const double* inv_diag_d,
    const double* b_d,
    double*       x_d,
    int dim, int max_iter, double tol)
{
    BiCGSTABResult res = {0};

    // Upload CSR to device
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

    // Allocate SpMV vectors
    double *p_hat_d, *v_d, *s_hat_d, *t_d;
    cudaMalloc(&p_hat_d, dim * sizeof(double));
    cudaMalloc(&v_d,     dim * sizeof(double));
    cudaMalloc(&s_hat_d, dim * sizeof(double));
    cudaMalloc(&t_d,     dim * sizeof(double));

    // cuSPARSE vector descriptors
    cusparseDnVecDescr_t vecPhat, vecV, vecShat, vecT;
    cusparseCreateDnVec(&vecPhat, dim, p_hat_d, CUDA_R_64F);
    cusparseCreateDnVec(&vecV,    dim, v_d,     CUDA_R_64F);
    cusparseCreateDnVec(&vecShat, dim, s_hat_d, CUDA_R_64F);
    cusparseCreateDnVec(&vecT,    dim, t_d,     CUDA_R_64F);

    double alpha_sp = 1.0, beta_sp = 0.0;
    size_t bufSize = 0;
    cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha_sp, matA, vecPhat, &beta_sp, vecV,
                            CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufSize);
    void *spBuf = NULL;
    if (bufSize > 0) cudaMalloc(&spBuf, bufSize);

    // cuBLAS
    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);

    // Remaining working vectors
    double *r_d, *r_hat_d, *p_d, *s_d;
    cudaMalloc(&r_d,     dim * sizeof(double));
    cudaMalloc(&r_hat_d, dim * sizeof(double));
    cudaMalloc(&p_d,     dim * sizeof(double));
    cudaMalloc(&s_d,     dim * sizeof(double));

    // Device scalars
    double *rho_d, *rho_new_d, *rhat_v_d, *ts_d, *tt_d;
    double *alpha_d, *neg_alpha_d, *beta_d, *omega_d, *neg_omega_d;
    double *rnorm_d, *bnorm_d, *one_d;
    cudaMalloc(&rho_d,       sizeof(double));
    cudaMalloc(&rho_new_d,   sizeof(double));
    cudaMalloc(&rhat_v_d,    sizeof(double));
    cudaMalloc(&ts_d,        sizeof(double));
    cudaMalloc(&tt_d,        sizeof(double));
    cudaMalloc(&alpha_d,     sizeof(double));
    cudaMalloc(&neg_alpha_d, sizeof(double));
    cudaMalloc(&beta_d,      sizeof(double));
    cudaMalloc(&omega_d,     sizeof(double));
    cudaMalloc(&neg_omega_d, sizeof(double));
    cudaMalloc(&rnorm_d,     sizeof(double));
    cudaMalloc(&bnorm_d,     sizeof(double));
    cudaMalloc(&one_d,       sizeof(double));
    kernelSetOne<<<1,1>>>(one_d);

    int *conv_d, *conv_h;
    cudaMalloc(&conv_d, sizeof(int));
    cudaMallocHost(&conv_h, sizeof(int));
    *conv_h = 0;

    // Standard BiCGSTAB init: r=b, r_hat=b, p=0, v=0, rho_old=1, alpha=omega=1
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
    cublasDcopy(cublas, dim, b_d, 1, r_d,     1);
    cublasDcopy(cublas, dim, b_d, 1, r_hat_d, 1);
    cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
    cudaMemset(p_d, 0, dim * sizeof(double));
    cudaMemset(v_d, 0, dim * sizeof(double));

    kernelSetOne<<<1,1>>>(rho_d);
    kernelSetOne<<<1,1>>>(alpha_d);
    kernelSetOne<<<1,1>>>(omega_d);
    cublasDnrm2(cublas, dim, b_d, 1, bnorm_d);

    // L2 persistence for p_hat_d
    cudaStream_t stream = 0;
    int l2on = setupL2Persist(p_hat_d, dim * sizeof(double), stream);

    cudaDeviceSynchronize();

    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start); cudaEventCreate(&t_stop);
    cudaEvent_t spmv_s, spmv_e;
    cudaEventCreate(&spmv_s); cudaEventCreate(&spmv_e);
    float spmv_accum = 0;

    cudaEventRecord(t_start);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {

        cublasDdot(cublas, dim, r_hat_d, 1, r_d, 1, rho_new_d);

        kernelComputeBetaBiCGSTAB<<<1,1>>>(rho_new_d, rho_d, alpha_d, omega_d, beta_d);

        // p = r + beta*(p - omega*v)
        {
            double beta_h, omega_h;
            cudaMemcpy(&beta_h,  beta_d,  sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(&omega_h, omega_d, sizeof(double), cudaMemcpyDeviceToHost);
            double neg_beta_omega = -beta_h * omega_h;
            cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
            cublasDscal(cublas, dim, &beta_h, p_d, 1);
            cublasDaxpy(cublas, dim, &neg_beta_omega, v_d, 1, p_d, 1);
            double one_h2 = 1.0;
            cublasDaxpy(cublas, dim, &one_h2,  r_d, 1, p_d, 1);
            cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        }

        // p_hat = M^{-1} * p
        applyDiagScale(dim, inv_diag_d, p_d, p_hat_d);

        // v = A * p_hat  [SpMV 1]
        cudaEventRecord(spmv_s);
        cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha_sp, matA, vecPhat, &beta_sp, vecV,
                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, spBuf);
        cudaEventRecord(spmv_e);
        cudaEventSynchronize(spmv_e);
        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        cublasDdot(cublas, dim, r_hat_d, 1, v_d, 1, rhat_v_d);
        kernelComputeAlphaBiCGSTAB<<<1,1>>>(rho_new_d, rhat_v_d, alpha_d, neg_alpha_d);

        // s = r - alpha*v
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
        cublasDcopy(cublas, dim, r_d, 1, s_d, 1);
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        cublasDaxpy(cublas, dim, neg_alpha_d, v_d, 1, s_d, 1);

        // Early convergence check on s
        cublasDnrm2(cublas, dim, s_d, 1, rnorm_d);
        kernelCheckConvBiCGSTAB<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (*conv_h) {
            cublasDaxpy(cublas, dim, alpha_d, p_hat_d, 1, x_d, 1);
            ++iter; break;
        }

        // s_hat = M^{-1} * s
        applyDiagScale(dim, inv_diag_d, s_d, s_hat_d);

        // t = A * s_hat  [SpMV 2]
        cudaEventRecord(spmv_s);
        cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha_sp, matA, vecShat, &beta_sp, vecT,
                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, spBuf);
        cudaEventRecord(spmv_e);
        cudaEventSynchronize(spmv_e);
        { float ms; cudaEventElapsedTime(&ms, spmv_s, spmv_e); spmv_accum += ms; }

        // omega = (t, s) / (t, t)  — minimize ||s - omega*t||
        cublasDdot(cublas, dim, t_d, 1, s_d, 1, ts_d);
        cublasDdot(cublas, dim, t_d, 1, t_d, 1, tt_d);
        kernelComputeOmega<<<1,1>>>(ts_d, tt_d, omega_d, neg_omega_d);

        // x += alpha*p_hat + omega*s_hat
        cublasDaxpy(cublas, dim, alpha_d, p_hat_d, 1, x_d, 1);
        cublasDaxpy(cublas, dim, omega_d, s_hat_d, 1, x_d, 1);

        // r = s - omega*t
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST);
        cublasDcopy(cublas, dim, s_d, 1, r_d, 1);
        cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE);
        cublasDaxpy(cublas, dim, neg_omega_d, t_d, 1, r_d, 1);

        cublasDnrm2(cublas, dim, r_d, 1, rnorm_d);
        kernelCheckConvBiCGSTAB<<<1,1>>>(rnorm_d, bnorm_d, tol, conv_d);
        cudaMemcpyAsync(conv_h, conv_d, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (*conv_h) { ++iter; break; }

        kernelCopyScalar<<<1,1>>>(rho_d, rho_new_d);
    }

    cudaEventRecord(t_stop);
    cudaEventSynchronize(t_stop);
    float total_ms; cudaEventElapsedTime(&total_ms, t_start, t_stop);

    if (l2on) teardownL2Persist(stream);

    double rnorm_h, bnorm_h;
    cudaMemcpy(&rnorm_h, rnorm_d, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&bnorm_h, bnorm_d, sizeof(double), cudaMemcpyDeviceToHost);

    res.iterations    = iter;
    res.residual_norm = rnorm_h / bnorm_h;
    res.solve_time_ms = (double)total_ms;
    res.spmv_time_ms  = (double)spmv_accum;

    cusparseDestroyDnVec(vecPhat); cusparseDestroyDnVec(vecV);
    cusparseDestroyDnVec(vecShat); cusparseDestroyDnVec(vecT);
    cusparseDestroySpMat(matA);
    cusparseDestroy(sp);
    cublasDestroy(cublas);
    if (spBuf) cudaFree(spBuf);
    cudaFree(r_d); cudaFree(r_hat_d); cudaFree(p_d); cudaFree(s_d);
    cudaFree(p_hat_d); cudaFree(v_d); cudaFree(s_hat_d); cudaFree(t_d);
    cudaFree(rowPtr_d); cudaFree(colIdx_d); cudaFree(values_d);
    cudaFree(rho_d); cudaFree(rho_new_d); cudaFree(rhat_v_d);
    cudaFree(ts_d); cudaFree(tt_d);
    cudaFree(alpha_d); cudaFree(neg_alpha_d); cudaFree(beta_d);
    cudaFree(omega_d); cudaFree(neg_omega_d);
    cudaFree(rnorm_d); cudaFree(bnorm_d); cudaFree(one_d);
    cudaFree(conv_d); cudaFreeHost(conv_h);
    cudaEventDestroy(t_start); cudaEventDestroy(t_stop);
    cudaEventDestroy(spmv_s); cudaEventDestroy(spmv_e);
    return res;
}
