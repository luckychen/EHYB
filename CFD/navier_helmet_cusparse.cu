// navier_helmet_cusparse.cu — Phase 4_3: MFEM setup + GPU Navier-Stokes (cuSPARSE CSR)
//
// Same MFEM initialization as navier_helmet_gpu.cu (EHYB variant),
// but uses cuSPARSE CSR for momentum SpMV — no EHYB/mt-metis reordering.
// GPU hot loop identical to phase4_2/navier_helmet_cusparse.cu.
//
// Reads: only mesh file (-m) + optional IC file (-ic)
// No .txt data files.

#include "mfem.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include "r3_cusparse.h"
#ifdef USE_GINKGO
#include "cfd_ginkgo.h"
#endif
// cusolverDn.h no longer needed (S_p uses iterative CG, not dense Cholesky)

#include "gpu_detect.h"
#include "assemble_c.cuh"
#include "assemble_hs_csr.cuh"
#include "smagorinsky.cuh"

using namespace mfem;

#define CHECK_CUDA(x)  { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} }
#define CHECK_CUSPARSE(x) { cusparseStatus_t e=(x); if(e!=CUSPARSE_STATUS_SUCCESS){ \
    fprintf(stderr,"cuSPARSE error %s:%d: %d\n",__FILE__,__LINE__,(int)e);exit(1);} }
#define CHECK_CUBLAS(x)   { cublasStatus_t e=(x); if(e!=CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr,"cuBLAS error %s:%d: %d\n",__FILE__,__LINE__,(int)e);exit(1);} }

// =====================================================================
// Device kernels (identical to phase4_2 cuSPARSE variant)
// =====================================================================
__global__ void jacobi_apply_csr(int n, const double* inv_diag,
                                   const double* x, double* z) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) z[i] = inv_diag[i] * x[i];
}

__global__ void build_rhs_consistent_csr(double* rhs, const double* u_n,
    const double* elem_jac, const int* dof_map, double inv_dt, int ne) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ne * ND) return;
    int e = tid / ND, i = tid % ND;
    double detJ = elem_jac[e * 10 + 9];
    for (int ci = 0; ci < NDIM; ci++) {
        int gi = dof_map[(long long)e*NDOF + ci*ND + i];
        double val = 0.0;
        for (int j = 0; j < ND; j++)
            val += d_M_ref_csr[i*ND + j] * u_n[dof_map[(long long)e*NDOF + ci*ND + j]];
        atomicAdd(&rhs[gi], inv_dt * detJ * val);
    }
}

__global__ void apply_bc_csr(double* v, const int* ess_dofs,
                               const double* bc_vals, int n) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n) v[ess_dofs[k]] = bc_vals[k];
}

__global__ void zero_bc_csr(double* v, const int* ess_dofs, int n) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n) v[ess_dofs[k]] = 0.0;
}

__global__ void set_ess_diag_csr(double* A_val, const int* ess_diag_pos, int n) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n && ess_diag_pos[k] >= 0) A_val[ess_diag_pos[k]] = 1.0;
}

__global__ void extract_inv_diag_csr(double* inv_diag, const double* A_val,
                                      const int* diag_pos, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        int p = diag_pos[i];
        inv_diag[i] = (p >= 0 && A_val[p] != 0.0) ? 1.0 / A_val[p] : 1.0;
    }
}

__global__ void add_csr_vals(double* A, const double* H, const double* C, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) A[i] = H[i] + C[i];
}

__global__ void project_csr(double* u_np1, const double* u_star,
                              const double* Bt_phi, const double* M_diag,
                              double dt, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) u_np1[i] = u_star[i] - dt * Bt_phi[i] / M_diag[i];
}

__global__ void compute_h_e_kernel(double* h_e, const double* elem_jac, int ne) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) h_e[e] = cbrt(elem_jac[e * 10 + 9]);
}

// BiCGSTAB scalar kernels
__global__ void kCsrSetOne(double* x) { if (threadIdx.x == 0) *x = 1.0; }
__global__ void kCsrComputeBeta(double* beta, const double* rho_new, const double* rho,
                                  const double* alpha, const double* omega) {
    if (threadIdx.x == 0)
        beta[0] = (*rho_new / (*rho + 1e-300)) * (*alpha / (*omega + 1e-300));
}
__global__ void kCsrComputeAlpha(double* alpha, double* neg_alpha,
                                   const double* rho_new, const double* rhat_v) {
    if (threadIdx.x == 0) {
        alpha[0]     =  *rho_new / (*rhat_v + 1e-300);
        neg_alpha[0] = -alpha[0];
    }
}
__global__ void kCsrComputeOmega(double* omega, double* neg_omega,
                                   const double* ts, const double* tt) {
    if (threadIdx.x == 0) {
        omega[0]     =  *ts / (*tt + 1e-300);
        neg_omega[0] = -omega[0];
    }
}
__global__ void kCsrNegScalar(double* neg, const double* pos) {
    if (threadIdx.x == 0) neg[0] = -pos[0];
}
__global__ void kCsrCopyScalar(double* dst, const double* src) {
    if (threadIdx.x == 0) dst[0] = src[0];
}

// =====================================================================
// cuSPARSE CSR matrix wrapper
// =====================================================================
struct CsrSpMat {
    int    dim_r, dim_c, nnz;
    int*   rowPtr_d;
    int*   colIdx_d;
    double* val_d;
    cusparseSpMatDescr_t sp;
    cusparseDnVecDescr_t vx_desc, vy_desc;
    void*  spmv_buf;
    size_t spmv_buf_size;

    void spmv(cusparseHandle_t sp_handle, double alpha, double* x_d,
              double beta, double* y_d) {
        cusparseDnVecSetValues(vx_desc, x_d);
        cusparseDnVecSetValues(vy_desc, y_d);
        cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, sp, vx_desc, &beta, vy_desc,
            CUDA_R_64F, R3_SPMV_ALG, spmv_buf);
    }
};

static void build_csr_spmv(cusparseHandle_t sp_h, CsrSpMat& mat,
    int n, int m, int nnz,
    const std::vector<int>& rp, const std::vector<int>& ci,
    const std::vector<double>& v)
{
    mat.dim_r = n; mat.dim_c = m; mat.nnz = nnz;
    CHECK_CUDA(cudaMalloc(&mat.rowPtr_d, (n+1)*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&mat.colIdx_d, nnz*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&mat.val_d,    nnz*sizeof(double)));
    CHECK_CUDA(cudaMemcpy(mat.rowPtr_d, rp.data(), (n+1)*sizeof(int),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(mat.colIdx_d, ci.data(), nnz*sizeof(int),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(mat.val_d,    v.data(),  nnz*sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUSPARSE(cusparseCreateCsr(&mat.sp, n, m, nnz,
        mat.rowPtr_d, mat.colIdx_d, mat.val_d,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&mat.vx_desc, m, nullptr, CUDA_R_64F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&mat.vy_desc, n, nullptr, CUDA_R_64F));
    double one=1.0, zero=0.0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &one, mat.sp, mat.vx_desc, &zero, mat.vy_desc,
        CUDA_R_64F, R3_SPMV_ALG, &mat.spmv_buf_size));
    CHECK_CUDA(cudaMalloc(&mat.spmv_buf, mat.spmv_buf_size));
    r3_preprocess(sp_h, mat.sp, mat.vx_desc, mat.vy_desc, n, m, mat.spmv_buf,
                  nullptr, nullptr, "cfd_B/Bt");
}

// =====================================================================
// Zero-malloc BiCGSTAB with cuSPARSE CSR SpMV (identical to phase4_2)
// =====================================================================
struct BiCGSTABCSR {
    double *r, *r_hat, *p, *p_hat, *v, *s, *s_hat, *t;
    double *rho, *rho_new, *rhat_v, *ts, *tt;
    double *alpha, *neg_alpha, *beta, *omega, *neg_omega;
    double *bnorm, *one;
    int dim;

    void init(int _dim) {
        dim = _dim;
        size_t sz = (size_t)dim * sizeof(double);
        for (double** pp : {&r,&r_hat,&this->p,&p_hat,&v,&s,&s_hat,&t})
            cudaMalloc(pp, sz);
        for (double** pp : {&rho,&rho_new,&rhat_v,&ts,&tt,
                             &alpha,&neg_alpha,&beta,&omega,&neg_omega,&bnorm,&one})
            cudaMalloc(pp, sizeof(double));
    }

    int solve(cublasHandle_t bl, cusparseHandle_t sp, CsrSpMat* A,
              const double* inv_diag_d, const double* b_d, double* x_d,
              double tol, int max_iter, int conv_check_freq)
    {
        int tpb=256, blks=(dim+tpb-1)/tpb;

        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
        CHECK_CUBLAS(cublasDcopy(bl, dim, b_d, 1, r,     1));
        CHECK_CUBLAS(cublasDcopy(bl, dim, b_d, 1, r_hat, 1));
        CHECK_CUDA(cudaMemset(x_d, 0, (size_t)dim*sizeof(double)));
        CHECK_CUDA(cudaMemset(p,   0, (size_t)dim*sizeof(double)));
        CHECK_CUDA(cudaMemset(v,   0, (size_t)dim*sizeof(double)));
        kCsrSetOne<<<1,1>>>(rho);
        kCsrSetOne<<<1,1>>>(alpha);
        kCsrSetOne<<<1,1>>>(omega);
        kCsrSetOne<<<1,1>>>(one);

        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(cublasDnrm2(bl, dim, b_d, 1, bnorm));

        for (int it = 0; it < max_iter; it++) {
            CHECK_CUBLAS(cublasDdot(bl, dim, r_hat, 1, r, 1, rho_new));
            kCsrComputeBeta<<<1,1>>>(beta, rho_new, rho, alpha, omega);
            kCsrNegScalar<<<1,1>>>(neg_omega, omega);
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_omega, v, 1, p, 1));
            CHECK_CUBLAS(cublasDscal(bl, dim, beta,      p, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, one,       r, 1, p, 1));
            jacobi_apply_csr<<<blks,tpb>>>(dim, inv_diag_d, p, p_hat);
            A->spmv(sp, 1.0, p_hat, 0.0, v);
            CHECK_CUBLAS(cublasDdot(bl, dim, r_hat, 1, v, 1, rhat_v));
            kCsrComputeAlpha<<<1,1>>>(alpha, neg_alpha, rho_new, rhat_v);
            CHECK_CUBLAS(cublasDcopy(bl, dim, r, 1, s, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_alpha, v, 1, s, 1));
            jacobi_apply_csr<<<blks,tpb>>>(dim, inv_diag_d, s, s_hat);
            A->spmv(sp, 1.0, s_hat, 0.0, t);
            CHECK_CUBLAS(cublasDdot(bl, dim, t, 1, s, 1, ts));
            CHECK_CUBLAS(cublasDdot(bl, dim, t, 1, t, 1, tt));
            kCsrComputeOmega<<<1,1>>>(omega, neg_omega, ts, tt);
            CHECK_CUBLAS(cublasDaxpy(bl, dim, alpha, p_hat, 1, x_d, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, omega, s_hat, 1, x_d, 1));
            CHECK_CUBLAS(cublasDcopy(bl, dim, s, 1, r, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_omega, t, 1, r, 1));
            kCsrCopyScalar<<<1,1>>>(rho, rho_new);

            if ((it+1) % conv_check_freq == 0 || it == max_iter-1) {
                double rnorm_h, bnorm_h;
                CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
                CHECK_CUBLAS(cublasDnrm2(bl, dim, r, 1, &rnorm_h));
                CHECK_CUDA(cudaMemcpy(&bnorm_h, bnorm, sizeof(double), cudaMemcpyDeviceToHost));
                if (rnorm_h < tol * bnorm_h) return it+1;
                if (it == max_iter-1)
                    fprintf(stderr, "  [BiCGSTAB-CSR WARNING] max_iter=%d: rel=%.4e\n",
                            max_iter, rnorm_h/(bnorm_h+1e-300));
                CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_DEVICE));
            }
        }
        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
        return max_iter;
    }

    void free_all() {
        for (double** pp : {&r,&r_hat,&this->p,&p_hat,&v,&s,&s_hat,&t,
                             &rho,&rho_new,&rhat_v,&ts,&tt,&alpha,&neg_alpha,
                             &beta,&omega,&neg_omega,&bnorm,&one})
            cudaFree(*pp);
    }
};

// ── Tiny device kernels for scalar arithmetic in CG ───────────────────────
__global__ void sp_cg_alpha(double* alpha, double* neg_alpha,
                             const double* rz, const double* pAp)
{ *alpha = (*rz)/(*pAp);  *neg_alpha = -(*alpha); }

__global__ void sp_cg_beta(double* beta, double* rz, const double* rz_new)
{ *beta = (*rz_new)/(*rz);  *rz = *rz_new; }  // also updates rz for next iter

// ── Jacobi-PCG — fully device-side scalars (no host sync per iteration) ───
// Note: ILU(0) via cusparseSpSV was tested but is ~7x slower than Jacobi for small n
// due to GPU sparse triangular solve overhead. Jacobi remains fastest for n<100K.
struct SpCGSolver {
    int n, nnz;
    int    *d_rp, *d_ci;
    double *d_val, *d_invdiag;
    double *d_r, *d_p, *d_Ap, *d_z;
    // device scalars: rz, rz_new, pAp, alpha, neg_alpha, beta, one
    double *d_rz, *d_rz_new, *d_pAp, *d_alpha, *d_neg_alpha, *d_beta, *d_one;
    cusparseSpMatDescr_t sp_mat;
    cusparseDnVecDescr_t dn_p, dn_Ap;
    void  *spmv_buf;

    void init(cusparseHandle_t sp_h, int n_, int nnz_,
              const int* h_rp, const int* h_ci, const double* h_val)
    {
        n = n_; nnz = nnz_;
        CHECK_CUDA(cudaMalloc(&d_rp,       (n+1)*sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci,       nnz  *sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_val,      nnz  *sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_invdiag,  n    *sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_r,  n*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_p,  n*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_Ap, n*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_z,  n*sizeof(double)));
        for (double** s : {&d_rz, &d_rz_new, &d_pAp, &d_alpha, &d_neg_alpha, &d_beta, &d_one})
            CHECK_CUDA(cudaMalloc(s, sizeof(double)));

        CHECK_CUDA(cudaMemcpy(d_rp,  h_rp,  (n+1)*sizeof(int),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci,  h_ci,  nnz  *sizeof(int),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_val, h_val, nnz  *sizeof(double), cudaMemcpyHostToDevice));

        // Jacobi preconditioner: 1/diag(S_p)
        std::vector<double> invd(n, 1.0);
        for (int i = 0; i < n; i++)
            for (int k = h_rp[i]; k < h_rp[i+1]; k++)
                if (h_ci[k] == i) { invd[i] = 1.0/h_val[k]; break; }
        CHECK_CUDA(cudaMemcpy(d_invdiag, invd.data(), n*sizeof(double), cudaMemcpyHostToDevice));
        double one_h = 1.0;
        CHECK_CUDA(cudaMemcpy(d_one, &one_h, sizeof(double), cudaMemcpyHostToDevice));

        CHECK_CUSPARSE(cusparseCreateCsr(&sp_mat, n, n, nnz,
            d_rp, d_ci, d_val,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CHECK_CUSPARSE(cusparseCreateDnVec(&dn_p,  n, d_p,  CUDA_R_64F));
        CHECK_CUSPARSE(cusparseCreateDnVec(&dn_Ap, n, d_Ap, CUDA_R_64F));

        double one=1.0, zero=0.0; size_t buf_sz=0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp_h,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &one, sp_mat, dn_p, &zero, dn_Ap,
            CUDA_R_64F, R3_SPMV_ALG, &buf_sz));
        spmv_buf = nullptr;
        if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&spmv_buf, buf_sz));
        r3_preprocess(sp_h, sp_mat, dn_p, dn_Ap, n, n, spmv_buf, d_p, d_Ap, "cfd_Sp");
    }

    // Jacobi-PCG with device-side scalars — only syncs every cf iters for convergence
    int solve(cusparseHandle_t sp_h, cublasHandle_t bl_h,
              const double* d_rhs, double* d_phi,
              double tol, int max_iter, int cf)
    {
        const double sp_one=1.0, sp_zero=0.0;
        const int tpb=256, blks=(n+tpb-1)/tpb;

        // Initialise in HOST mode (one sync to get rhs_norm on host)
        CHECK_CUBLAS(cublasSetPointerMode(bl_h, CUBLAS_POINTER_MODE_HOST));
        double rhs_norm;
        CHECK_CUBLAS(cublasDnrm2(bl_h, n, d_rhs, 1, &rhs_norm));        // sync
        CHECK_CUDA(cudaMemset(d_phi, 0, n*sizeof(double)));
        CHECK_CUBLAS(cublasDcopy(bl_h, n, d_rhs, 1, d_r, 1));
        jacobi_apply_csr<<<blks,tpb>>>(n, d_invdiag, d_r, d_z);         // z = M^{-1}r
        CHECK_CUBLAS(cublasDcopy(bl_h, n, d_z,   1, d_p, 1));           // p = z

        // Switch to DEVICE mode — all scalar results stay on GPU
        CHECK_CUBLAS(cublasSetPointerMode(bl_h, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(cublasDdot(bl_h, n, d_r, 1, d_z, 1, d_rz));        // rz = r·z (async)

        for (int it = 0; it < max_iter; it++) {
            // Ap = Sp * p  (cusparseSpMV always takes host alpha/beta)
            CHECK_CUSPARSE(cusparseSpMV(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &sp_one, sp_mat, dn_p, &sp_zero, dn_Ap,
                CUDA_R_64F, R3_SPMV_ALG, spmv_buf));
            CHECK_CUBLAS(cublasDdot(bl_h, n, d_p, 1, d_Ap, 1, d_pAp)); // pAp = p·Ap
            sp_cg_alpha<<<1,1>>>(d_alpha, d_neg_alpha, d_rz, d_pAp);    // α, -α on device
            CHECK_CUBLAS(cublasDaxpy(bl_h, n, d_alpha,     d_p,  1, d_phi, 1)); // x+=α*p
            CHECK_CUBLAS(cublasDaxpy(bl_h, n, d_neg_alpha, d_Ap, 1, d_r,   1)); // r-=α*Ap

            // Convergence check — only sync every cf iters
            if ((it+1) % cf == 0 || it == max_iter-1) {
                double rnorm;
                CHECK_CUBLAS(cublasSetPointerMode(bl_h, CUBLAS_POINTER_MODE_HOST));
                CHECK_CUBLAS(cublasDnrm2(bl_h, n, d_r, 1, &rnorm));     // sync
                if (rnorm <= tol * rhs_norm) return it+1;                // returns HOST mode
                if (it == max_iter-1)
                    printf("  [SpCG WARNING] max_iter=%d: rel=%.4e\n",
                           max_iter, rnorm/(rhs_norm+1e-300));
                CHECK_CUBLAS(cublasSetPointerMode(bl_h, CUBLAS_POINTER_MODE_DEVICE));
            }

            jacobi_apply_csr<<<blks,tpb>>>(n, d_invdiag, d_r, d_z);    // z = M^{-1}r
            CHECK_CUBLAS(cublasDdot(bl_h, n, d_r, 1, d_z, 1, d_rz_new)); // rz_new = r·z
            sp_cg_beta<<<1,1>>>(d_beta, d_rz, d_rz_new);                // β = rz_new/rz; rz=rz_new
            CHECK_CUBLAS(cublasDscal(bl_h, n, d_beta, d_p,   1));       // p = β*p
            CHECK_CUBLAS(cublasDaxpy(bl_h, n, d_one,  d_z, 1, d_p, 1)); // p += z
        }
        CHECK_CUBLAS(cublasSetPointerMode(bl_h, CUBLAS_POINTER_MODE_HOST));
        return max_iter;
    }

    void free_all() {
        cusparseDestroySpMat(sp_mat);
        cusparseDestroyDnVec(dn_p); cusparseDestroyDnVec(dn_Ap);
        if (spmv_buf) cudaFree(spmv_buf);
        cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_val); cudaFree(d_invdiag);
        cudaFree(d_r); cudaFree(d_p); cudaFree(d_Ap); cudaFree(d_z);
        for (double* s : {d_rz, d_rz_new, d_pAp, d_alpha, d_neg_alpha, d_beta, d_one})
            cudaFree(s);
    }
};

// =====================================================================
// Inlet velocity BC
// =====================================================================
class InletVelCoeff : public VectorCoefficient {
    double u_in;
public:
    InletVelCoeff(int dim, double u) : VectorCoefficient(dim), u_in(u) {}
    void Eval(Vector &v, ElementTransformation &, const IntegrationPoint &) override
    { v.SetSize(vdim); v = 0.0; v(2) = -u_in; }
};
class ZeroVelCoeff : public VectorCoefficient {
public:
    ZeroVelCoeff(int dim) : VectorCoefficient(dim) {}
    void Eval(Vector &v, ElementTransformation &, const IntegrationPoint &) override
    { v.SetSize(vdim); v = 0.0; }
};

static void usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("  -m  <mesh>  mesh file (required)\n");
    printf("  -ic <file>  initial condition file (optional restart)\n");
    printf("  -n  <N>     number of time steps (default: 4000)\n");
    printf("  -dt <dt>    time step (default: 1e-3)\n");
    printf("  -kA <k>     assembly frequency (default: 5)\n");
    printf("  -cf <f>     BiCGSTAB conv check freq (default: 8)\n");
    printf("  -tol <t>    BiCGSTAB tolerance (default: 1e-8)\n");
    printf("  -mi <m>     BiCGSTAB max iters (default: 100)\n");
    printf("  -pf <p>     print frequency (default: 100)\n");
    printf("  -nu <nu>    kinematic viscosity (default: 1.5e-5)\n");
    printf("  -Cs <Cs>    Smagorinsky constant (default: 0.1)\n");
    printf("  -u  <u>     inlet velocity [m/s] (default: 1.0)\n");
    printf("  -cd <cd>    crosswind diffusion scale (default: 0.1)\n");
    printf("  -es <N>     save ParaView output every N steps; 0=disabled (default: 0)\n");
    printf("  -od <dir>   output directory for ParaView files (default: output)\n");
    printf("  -bin        write binary .vtu files (default: ASCII)\n");
#ifdef USE_GINKGO
    printf("  -g  <fmt>   momentum solve with Ginkgo BiCGSTAB; fmt = csr or csr_classical\n");
#endif
    printf("  Note: use -es 0 for pure timing benchmarks (no I/O overhead)\n");
}

// =====================================================================
// MAIN
// =====================================================================
int main(int argc, char* argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);

    const char* mesh_file  = nullptr;
    const char* ic_file    = nullptr;
    int    n_steps         = 4000;
    double dt              = 1e-3;
    int    k_assemble      = 5;
    int    conv_freq       = 8;
    double bicg_tol        = 1e-8;
    int    bicg_max_iter   = 100;
    int    print_freq      = 100;
    double nu_lam          = 1.5e-5;
    double Cs              = 0.1;
    double u_inlet         = 1.0;
    double cd_scale        = 0.1;
    int    export_step     = 0;       // 0 = disabled; use -es N to enable
    const char* output_dir = "output";
    bool   binary_output   = false;   // -bin: write binary .vtu; default: ASCII
#ifdef USE_GINKGO
    const char* gko_format = "";      // -g: Ginkgo operator format; empty = the program's BiCGSTAB
#endif

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i],"-m")   && i+1<argc) mesh_file      = argv[++i];
        else if (!strcmp(argv[i],"-ic")  && i+1<argc) ic_file        = argv[++i];
        else if (!strcmp(argv[i],"-n")   && i+1<argc) n_steps        = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-dt")  && i+1<argc) dt             = atof(argv[++i]);
        else if (!strcmp(argv[i],"-kA")  && i+1<argc) k_assemble     = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-cf")  && i+1<argc) conv_freq      = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-tol") && i+1<argc) bicg_tol       = atof(argv[++i]);
        else if (!strcmp(argv[i],"-mi")  && i+1<argc) bicg_max_iter  = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-pf")  && i+1<argc) print_freq     = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-nu")  && i+1<argc) nu_lam         = atof(argv[++i]);
        else if (!strcmp(argv[i],"-Cs")  && i+1<argc) Cs             = atof(argv[++i]);
        else if (!strcmp(argv[i],"-u")   && i+1<argc) u_inlet        = atof(argv[++i]);
        else if (!strcmp(argv[i],"-cd")  && i+1<argc) cd_scale       = atof(argv[++i]);
        else if (!strcmp(argv[i],"-es")  && i+1<argc) export_step    = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-od")  && i+1<argc) output_dir     = argv[++i];
        else if (!strcmp(argv[i],"-bin"))              binary_output  = true;
#ifdef USE_GINKGO
        else if (!strcmp(argv[i],"-g")   && i+1<argc) gko_format     = argv[++i];
#endif
        else if (!strcmp(argv[i],"-h"))  { usage(argv[0]); return 0; }
        else { printf("Unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!mesh_file) {
        fprintf(stderr, "ERROR: -m <mesh_file> is required\n");
        usage(argv[0]); return 1;
    }

    printf("=== navier_helmet_cusparse: MFEM + GPU Navier-Stokes LES (cuSPARSE CSR) ===\n");
    printf("  Mesh: %s\n", mesh_file);
    if (ic_file) printf("  IC:   %s\n", ic_file);
    printf("  u_inlet=%.2f m/s, nu=%.2e, Cs=%.2f\n", u_inlet, nu_lam, Cs);
    printf("  Steps: %d, dt=%.2e, t_end=%.3f s\n\n", n_steps, dt, n_steps*dt);

    r3_device_guard();
    cudaSetDevice(0);
    GPUConfig gpuCfg = detectGPU(0); printGPUInfo(&gpuCfg); printf("\n");

    cublasHandle_t   bl_handle; cublasCreate(&bl_handle);
    cusparseHandle_t sp_handle; cusparseCreate(&sp_handle);

    // =================================================================
    // MFEM SETUP (identical preprocessing to EHYB variant)
    // =================================================================
    printf("=== MFEM Setup ===\n");

    Mesh mesh(mesh_file, 1, 1);
    int dim = mesh.Dimension();
    mesh.Transform([&](const Vector &x_in, Vector &x_out) {
        x_out.SetSize(dim);
        for (int d2 = 0; d2 < dim; d2++) x_out(d2) = x_in(d2) * 1e-3;
    });
    int ne = mesh.GetNE();
    printf("  Elements: %d   Vertices: %d\n", ne, mesh.GetNV());

    H1_FECollection fec_vel(2, dim);
    H1_FECollection fec_pres(1, dim);
    FiniteElementSpace vfes(&mesh, &fec_vel, dim);
    FiniteElementSpace pfes(&mesh, &fec_pres);
    int dim_vel  = vfes.GetTrueVSize();
    int dim_pres = pfes.GetTrueVSize();
    printf("  DOFs: velocity=%d  pressure=%d\n", dim_vel, dim_pres);

    int max_bdr = mesh.bdr_attributes.Max();
    Array<int> inlet_attr(max_bdr), helmet_attr(max_bdr),
               outlet_attr(max_bdr), all_vel_attr(max_bdr);
    inlet_attr=0; helmet_attr=0; outlet_attr=0; all_vel_attr=0;
    if (mesh.bdr_attributes.Find(1) >= 0) { inlet_attr[0]  = 1; all_vel_attr[0] = 1; }
    if (mesh.bdr_attributes.Find(4) >= 0) { helmet_attr[3] = 1; all_vel_attr[3] = 1; }
    if (mesh.bdr_attributes.Find(2) >= 0) outlet_attr[1] = 1;

    Array<int> vel_ess_arr, pres_ess_arr;
    vfes.GetEssentialTrueDofs(all_vel_attr, vel_ess_arr);
    pfes.GetEssentialTrueDofs(outlet_attr,  pres_ess_arr);
    if (pres_ess_arr.Size() == 0) pres_ess_arr.Append(0);
    printf("  vel_ess: %d   pres_ess: %d\n", vel_ess_arr.Size(), pres_ess_arr.Size());

    std::vector<int> vel_ess(vel_ess_arr.GetData(), vel_ess_arr.GetData() + vel_ess_arr.Size());
    std::vector<int> pres_ess(pres_ess_arr.GetData(), pres_ess_arr.GetData() + pres_ess_arr.Size());

    InletVelCoeff inlet_coeff(dim, u_inlet);
    ZeroVelCoeff  zero_coeff(dim);

    std::vector<double> u_n_h(dim_vel, 0.0);
    {
        GridFunction u_bc(&vfes); u_bc = 0.0;
        if (mesh.bdr_attributes.Find(1) >= 0)
            u_bc.ProjectBdrCoefficient(inlet_coeff, inlet_attr);
        if (mesh.bdr_attributes.Find(4) >= 0)
            u_bc.ProjectBdrCoefficient(zero_coeff, helmet_attr);
        for (int i = 0; i < vel_ess_arr.Size(); i++)
            u_n_h[vel_ess_arr[i]] = u_bc[vel_ess_arr[i]];
    }
    if (ic_file) {
        FILE* fi = fopen(ic_file, "r");
        if (!fi) { fprintf(stderr, "ERROR: cannot open IC file %s\n", ic_file); return 1; }
        for (int i = 0; i < dim_vel; i++)
            if (fscanf(fi, "%lf", &u_n_h[i]) != 1) {
                fprintf(stderr, "ERROR: short read in IC at %d\n", i); return 1;
            }
        fclose(fi); printf("  Loaded IC from %s\n", ic_file);
    }

    std::vector<double> bc_vel(vel_ess.size());
    for (size_t i = 0; i < vel_ess.size(); i++) bc_vel[i] = u_n_h[vel_ess[i]];

    // =================================================================
    // REFERENCE TENSORS
    // =================================================================
    printf("\n=== Reference Tensors ===\n");
    const FiniteElement* fe_ref = fec_vel.FiniteElementForGeometry(Geometry::TETRAHEDRON);
    int nd = fe_ref->GetDof();
    const IntegrationRule& ir = IntRules.Get(Geometry::TETRAHEDRON, 2*2 + 1);
    int nq = ir.GetNPoints();
    printf("  P2 tet: nd=%d, NQ=%d\n", nd, nq);

    std::vector<double> T1(nd*nd*nd*dim, 0.0), T2(nd*nd*nd*dim, 0.0);
    std::vector<double> M_ref_h(nd*nd, 0.0), K_ref_h(nd*nd*9, 0.0);
    std::vector<double> N_quad_h(nq*nd, 0.0), dNdxi_q_h(nq*nd*dim, 0.0), wq_h(nq, 0.0);

    for (int q = 0; q < nq; q++) {
        const IntegrationPoint& ip = ir.IntPoint(q);
        double w = ip.weight; wq_h[q] = w;
        Vector shape(nd); DenseMatrix dshape(nd, dim);
        fe_ref->CalcShape(ip, shape);
        fe_ref->CalcDShape(ip, dshape);
        for (int k2 = 0; k2 < nd; k2++) {
            N_quad_h[q*nd + k2] = shape[k2];
            for (int p = 0; p < dim; p++)
                dNdxi_q_h[q*nd*dim + k2*dim + p] = dshape(k2, p);
        }
        for (int i = 0; i < nd; i++)
            for (int j = 0; j < nd; j++) {
                M_ref_h[i*nd + j] += w * shape[i] * shape[j];
                for (int m = 0; m < dim; m++)
                    for (int n = 0; n < dim; n++)
                        K_ref_h[(i*nd+j)*9 + m*dim+n] += w * dshape(i,m) * dshape(j,n);
                for (int k2 = 0; k2 < nd; k2++)
                    for (int n = 0; n < dim; n++) {
                        T1[((i*nd+j)*nd+k2)*dim+n] += w * shape[i] * shape[k2] * dshape(j, n);
                        T2[((i*nd+j)*nd+k2)*dim+n] += w * shape[i] * shape[j]  * dshape(k2, n);
                    }
            }
    }

    std::vector<double> dNdxi_c_h(nd*dim, 0.0);
    {
        IntegrationPoint ip_c; ip_c.Set3(0.25, 0.25, 0.25);
        DenseMatrix dshape_c(nd, dim);
        fe_ref->CalcDShape(ip_c, dshape_c);
        for (int k2 = 0; k2 < nd; k2++)
            for (int p = 0; p < dim; p++)
                dNdxi_c_h[k2*dim + p] = dshape_c(k2, p);
    }

    upload_T_ref(T1.data(), T2.data());
    upload_HS_ref_csr(M_ref_h.data(), K_ref_h.data(), N_quad_h.data(),
                      dNdxi_q_h.data(), wq_h.data(), nq);
    upload_dNdxi_ref(dNdxi_c_h.data());
    printf("  T1/T2, HS-CSR refs, dNdxi uploaded.\n");

    // =================================================================
    // MESH DATA: elem_jacobians, elem_dof_map
    // =================================================================
    printf("\n=== Mesh Data ===\n");
    std::vector<double> elem_jac(ne * 10);
    {
        IntegrationPoint ip_ref; ip_ref.Set3(0.25, 0.25, 0.25);
        for (int e = 0; e < ne; e++) {
            ElementTransformation* T = mesh.GetElementTransformation(e);
            T->SetIntPoint(&ip_ref);
            const DenseMatrix& J = T->Jacobian();
            for (int i2 = 0; i2 < 3; i2++)
                for (int j = 0; j < 3; j++)
                    elem_jac[e*10 + i2*3 + j] = J(i2, j);
            elem_jac[e*10 + 9] = T->Weight();
        }
    }

    std::vector<int> dof_map(ne * 30);
    {
        Array<int> vdofs;
        for (int e = 0; e < ne; e++) {
            vfes.GetElementVDofs(e, vdofs);
            for (int i2 = 0; i2 < vdofs.Size(); i2++) {
                int dof = vdofs[i2];
                if (dof < 0) dof = -1 - dof;
                dof_map[e*30 + i2] = dof;
            }
        }
    }
    printf("  Elements: %d, elem_jac and dof_map computed.\n", ne);

    // =================================================================
    // MATRIX ASSEMBLY: M, B, Bt, S_p, A_oseen sparsity
    // =================================================================
    printf("\n=== Matrix Assembly ===\n");

    BilinearForm M_form(&vfes);
    M_form.AddDomainIntegrator(new VectorMassIntegrator());
    M_form.Assemble(); M_form.Finalize();
    SparseMatrix& M_sp = M_form.SpMat();
    std::vector<double> M_diag_h(dim_vel);
    for (int i = 0; i < dim_vel; i++) M_diag_h[i] = M_sp(i, i);

    MixedBilinearForm B_form(&vfes, &pfes);
    B_form.AddDomainIntegrator(new VectorDivergenceIntegrator());
    B_form.Assemble(); B_form.Finalize();
    SparseMatrix& B_sp = B_form.SpMat();
    SparseMatrix* Bt_sp = Transpose(B_sp);

    SparseMatrix* W = new SparseMatrix(*Bt_sp);
    for (int i = 0; i < dim_vel; i++) {
        double* vals = W->GetRowEntries(i);
        for (int j = 0; j < W->RowSize(i); j++) vals[j] /= M_diag_h[i];
    }
    SparseMatrix* Sp_sp = mfem::Mult(B_sp, *W);
    delete W;
    for (int i = 0; i < pres_ess_arr.Size(); i++)
        Sp_sp->EliminateRowCol(pres_ess_arr[i]);
    printf("  M, B (%dx%d), Bt, S_p assembled.\n", B_sp.Height(), B_sp.Width());

    // A_oseen sparsity: H at u=0
    ConstantCoefficient inv_dt_coeff(1.0 / dt);
    Vector nu_eff_mfem(ne); nu_eff_mfem = nu_lam;
    class PWElemCoeff2 : public Coefficient {
        const Vector& v;
    public:
        PWElemCoeff2(const Vector& v_) : v(v_) {}
        double Eval(ElementTransformation& T, const IntegrationPoint&) override
        { return v[T.ElementNo]; }
    } nu_eff_coeff(nu_eff_mfem);

    BilinearForm H_form(&vfes);
    H_form.AddDomainIntegrator(new VectorMassIntegrator(inv_dt_coeff));
    H_form.AddDomainIntegrator(new VectorDiffusionIntegrator(nu_eff_coeff));
    H_form.Assemble(); H_form.Finalize();
    SparseMatrix& H_sp = H_form.SpMat();
    H_sp.SortColumnIndices();   // binary search in scatter map requires sorted columns

    int nnz_A = H_sp.NumNonZeroElems();
    std::vector<int>    A_rp(dim_vel + 1), A_ci(nnz_A);
    std::vector<double> A_v(nnz_A);
    {
        int* rp_ptr = H_sp.GetI(); int* ci_ptr = H_sp.GetJ(); double* v_ptr = H_sp.GetData();
        for (int i = 0; i <= dim_vel; i++) A_rp[i] = rp_ptr[i];
        for (int k = 0; k < nnz_A; k++) { A_ci[k] = ci_ptr[k]; A_v[k] = v_ptr[k]; }
    }
    printf("  A_oseen (H at u=0): %d x %d, NNZ=%d\n", dim_vel, dim_vel, nnz_A);

    // =================================================================
    // BUILD BC-MASKED SCATTER MAP (CSR flat indices)
    // =================================================================
    printf("\n=== Scatter Map ===\n");
    std::vector<char> is_ess(dim_vel, 0);
    for (int d2 : vel_ess) if (d2 >= 0 && d2 < dim_vel) is_ess[d2] = 1;

    const int ND_loc=10, NDIM_loc=3, NDOF_loc=30, NENTRY_loc=900;
    long long total_smap = (long long)ne * NENTRY_loc;
    std::vector<int> scat_csr(total_smap, -1);

    for (int e = 0; e < ne; e++) {
        for (int ci = 0; ci < NDIM_loc; ci++) {
            for (int i2 = 0; i2 < ND_loc; i2++) {
                int gi = dof_map[e*NDOF_loc + ci*ND_loc + i2];
                for (int cj = 0; cj < NDIM_loc; cj++) {
                    for (int j = 0; j < ND_loc; j++) {
                        int gj = dof_map[e*NDOF_loc + cj*ND_loc + j];
                        long long sidx = (long long)e*NENTRY_loc
                                       + (ci*ND_loc+i2)*NDOF_loc
                                       + (cj*ND_loc+j);
                        if (is_ess[gi] || is_ess[gj]) { scat_csr[sidx]=-1; continue; }
                        // Binary search for column gj in row gi
                        int lo = A_rp[gi], hi = A_rp[gi+1], csr_flat = -1;
                        while (lo < hi) {
                            int mid = (lo+hi)/2;
                            if      (A_ci[mid] == gj) { csr_flat = mid; break; }
                            else if (A_ci[mid]  < gj)   lo = mid+1;
                            else                         hi = mid;
                        }
                        scat_csr[sidx] = csr_flat;
                    }
                }
            }
        }
    }
    printf("  scatter_map_csr: %d x %d entries.\n", ne, NENTRY_loc);

    // CSR diagonal positions
    std::vector<int> csr_diag_pos(dim_vel, -1);
    for (int i = 0; i < dim_vel; i++)
        for (int k = A_rp[i]; k < A_rp[i+1]; k++)
            if (A_ci[k] == i) { csr_diag_pos[i] = k; break; }

    std::vector<int> ess_diag_pos(vel_ess.size(), -1);
    for (size_t k = 0; k < vel_ess.size(); k++) {
        int d2 = vel_ess[k];
        if (d2 >= 0 && d2 < dim_vel) ess_diag_pos[k] = csr_diag_pos[d2];
    }

    // =================================================================
    // UPLOAD TO GPU
    // =================================================================
    printf("\n=== GPU Setup ===\n");

    // A CSR (mutable values, structure fixed)
    int *A_rp_d, *A_ci_d; double *A_val_d;
    CHECK_CUDA(cudaMalloc(&A_rp_d, (dim_vel+1)*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&A_ci_d, nnz_A*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&A_val_d, nnz_A*sizeof(double)));
    CHECK_CUDA(cudaMemcpy(A_rp_d, A_rp.data(), (dim_vel+1)*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(A_ci_d, A_ci.data(), nnz_A*sizeof(int),       cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(A_val_d, A_v.data(), nnz_A*sizeof(double),    cudaMemcpyHostToDevice));

    CsrSpMat A_csr;
    A_csr.dim_r=dim_vel; A_csr.dim_c=dim_vel; A_csr.nnz=nnz_A;
    A_csr.rowPtr_d=A_rp_d; A_csr.colIdx_d=A_ci_d; A_csr.val_d=A_val_d;
    CHECK_CUSPARSE(cusparseCreateCsr(&A_csr.sp, dim_vel, dim_vel, nnz_A,
        A_rp_d, A_ci_d, A_val_d,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&A_csr.vx_desc, dim_vel, nullptr, CUDA_R_64F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&A_csr.vy_desc, dim_vel, nullptr, CUDA_R_64F));
    { double one=1.0, zero=0.0;
      CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
          &one, A_csr.sp, A_csr.vx_desc, &zero, A_csr.vy_desc,
          CUDA_R_64F, R3_SPMV_ALG, &A_csr.spmv_buf_size));
      CHECK_CUDA(cudaMalloc(&A_csr.spmv_buf, A_csr.spmv_buf_size)); }
    r3_preprocess(sp_handle, A_csr.sp, A_csr.vx_desc, A_csr.vy_desc, dim_vel, dim_vel,
                  A_csr.spmv_buf, nullptr, nullptr, "cfd_A");
    printf("  A_csr uploaded (structure fixed, values updated each assembly).\n");

    // B, Bt
    {
        int B_n = B_sp.Height(), B_m = B_sp.Width(), B_nnz = B_sp.NumNonZeroElems();
        std::vector<int> B_rp(B_n+1), B_ci(B_nnz); std::vector<double> B_v(B_nnz);
        int *p1=B_sp.GetI(), *p2=B_sp.GetJ(); double *p3=B_sp.GetData();
        for (int i=0;i<=B_n;i++) B_rp[i]=p1[i];
        for (int k=0;k<B_nnz;k++){B_ci[k]=p2[k];B_v[k]=p3[k];}
        // B and Bt are stored in global CsrSpMat structs below
    }

    CsrSpMat B_csr, Bt_csr;
    {
        int n=B_sp.Height(), m=B_sp.Width(), nnz=B_sp.NumNonZeroElems();
        std::vector<int> rp(n+1), ci(nnz); std::vector<double> v(nnz);
        int *p1=B_sp.GetI(), *p2=B_sp.GetJ(); double *p3=B_sp.GetData();
        for (int i=0;i<=n;i++) rp[i]=p1[i];
        for (int k=0;k<nnz;k++){ci[k]=p2[k];v[k]=p3[k];}
        build_csr_spmv(sp_handle, B_csr, n, m, nnz, rp, ci, v);
    }
    {
        int n=Bt_sp->Height(), m=Bt_sp->Width(), nnz=Bt_sp->NumNonZeroElems();
        std::vector<int> rp(n+1), ci(nnz); std::vector<double> v(nnz);
        int *p1=Bt_sp->GetI(), *p2=Bt_sp->GetJ(); double *p3=Bt_sp->GetData();
        for (int i=0;i<=n;i++) rp[i]=p1[i];
        for (int k=0;k<nnz;k++){ci[k]=p2[k];v[k]=p3[k];}
        build_csr_spmv(sp_handle, Bt_csr, n, m, nnz, rp, ci, v);
    }
    printf("  B, Bt uploaded. dim_pres=%d\n", dim_pres);

    // Sparse Jacobi-PCG for pressure Schur complement (replaces dense Cholesky)
    printf("\n  S_p Jacobi-PCG setup...\n");
    SpCGSolver sp_cg;
    {
        Sp_sp->SortColumnIndices();
        sp_cg.init(sp_handle, dim_pres, Sp_sp->NumNonZeroElems(),
                   Sp_sp->GetI(), Sp_sp->GetJ(), Sp_sp->GetData());
    }
    printf("  SpCG ready (Sp: %d x %d, NNZ=%d, Jacobi precond, %.1f MB sparse).\n",
           dim_pres, dim_pres, Sp_sp->NumNonZeroElems(),
           (Sp_sp->NumNonZeroElems()*12.0 + (dim_pres+1)*4.0) / 1e6);

    // Kernel data
    double *elem_jac_d, *nu_eff_d, *h_e_d;
    int    *dof_map_d, *scat_csr_d, *vel_ess_d=nullptr, *pres_ess_d=nullptr;
    double *bc_vel_d=nullptr, *pres_bc_d=nullptr;
    int    *ess_diag_pos_d=nullptr, *csr_diag_pos_d, *M_diag_d_i=nullptr;
    double *M_diag_d;

    CHECK_CUDA(cudaMalloc(&elem_jac_d, ne*10*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&nu_eff_d,   ne*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&h_e_d,      ne*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dof_map_d,  (long long)ne*30*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&scat_csr_d, scat_csr.size()*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&csr_diag_pos_d, dim_vel*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&M_diag_d,   dim_vel*sizeof(double)));

    std::vector<double> nu_eff_init(ne, nu_lam);
    CHECK_CUDA(cudaMemcpy(elem_jac_d, elem_jac.data(), ne*10*sizeof(double),          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(nu_eff_d,   nu_eff_init.data(), ne*sizeof(double),          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dof_map_d,  dof_map.data(), (long long)ne*30*sizeof(int),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scat_csr_d, scat_csr.data(), scat_csr.size()*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(csr_diag_pos_d, csr_diag_pos.data(), dim_vel*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(M_diag_d, M_diag_h.data(), dim_vel*sizeof(double),        cudaMemcpyHostToDevice));
    { int blks=(ne+255)/256; compute_h_e_kernel<<<blks,256>>>(h_e_d, elem_jac_d, ne); }

    if (!vel_ess.empty()) {
        CHECK_CUDA(cudaMalloc(&vel_ess_d, vel_ess.size()*sizeof(int)));
        CHECK_CUDA(cudaMalloc(&bc_vel_d,  bc_vel.size()*sizeof(double)));
        CHECK_CUDA(cudaMemcpy(vel_ess_d, vel_ess.data(), vel_ess.size()*sizeof(int),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(bc_vel_d,  bc_vel.data(),  bc_vel.size()*sizeof(double),  cudaMemcpyHostToDevice));
    }
    if (!ess_diag_pos.empty()) {
        CHECK_CUDA(cudaMalloc(&ess_diag_pos_d, ess_diag_pos.size()*sizeof(int)));
        CHECK_CUDA(cudaMemcpy(ess_diag_pos_d, ess_diag_pos.data(), ess_diag_pos.size()*sizeof(int), cudaMemcpyHostToDevice));
    }
    if (!pres_ess.empty()) {
        std::vector<double> zeros_pres(pres_ess.size(), 0.0);
        CHECK_CUDA(cudaMalloc(&pres_ess_d, pres_ess.size()*sizeof(int)));
        CHECK_CUDA(cudaMalloc(&pres_bc_d,  pres_ess.size()*sizeof(double)));
        CHECK_CUDA(cudaMemcpy(pres_ess_d, pres_ess.data(),   pres_ess.size()*sizeof(int),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(pres_bc_d,  zeros_pres.data(), pres_ess.size()*sizeof(double), cudaMemcpyHostToDevice));
    }

    // Solver buffers
    double *u_n_d, *u_np1_d, *u_star_d, *rhs_H_d;
    double *C_val_d, *HS_val_d, *inv_diag_d;
    double *rhs_p_d, *phi_d, *Bt_phi_d;

    CHECK_CUDA(cudaMalloc(&u_n_d,     dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&u_np1_d,   dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&u_star_d,  dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rhs_H_d,   dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&C_val_d,   nnz_A*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&HS_val_d,  nnz_A*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&inv_diag_d,dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rhs_p_d,   dim_pres*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&phi_d,     dim_pres*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&Bt_phi_d,  dim_vel*sizeof(double)));

    CHECK_CUDA(cudaMemcpy(u_n_d, u_n_h.data(), dim_vel*sizeof(double), cudaMemcpyHostToDevice));

    // Initial inv_diag
    { int tpb=256, blks=(dim_vel+tpb-1)/tpb;
      extract_inv_diag_csr<<<blks,tpb>>>(inv_diag_d, A_val_d, csr_diag_pos_d, dim_vel); }

    BiCGSTABCSR bicg_ws; bicg_ws.init(dim_vel);
    printf("  All device buffers allocated. BiCGSTAB-CSR workspace initialized.\n\n");
#ifdef USE_GINKGO
    GkoCfd* gk = nullptr;
    int gko_not_converged = 0;
    if (gko_format[0] != '\0') {
        // Ginkgo works in place on A_rp_d / A_ci_d / A_val_d and inv_diag_d: the assembly below
        // updates them every kA steps exactly as for the cuSPARSE solve
        gk = gko_cfd_init(dim_vel, nnz_A, A_rp_d, A_ci_d, A_val_d, inv_diag_d, gko_format,
                          bicg_tol, bicg_max_iter, rhs_H_d, u_star_d);
    }
#endif

    // =================================================================
    // PARAVIEW OUTPUT SETUP (disabled when export_step == 0)
    // Use -es 0 for pure timing benchmarks; -es N -od <dir> to enable.
    // =================================================================
    GridFunction u_gf(&vfes), p_gf(&pfes);
    u_gf = 0.0; p_gf = 0.0;
    ParaViewDataCollection* pv_dc = nullptr;
    std::vector<double> u_export(dim_vel), p_export(dim_pres);
    if (export_step > 0) {
        pv_dc = new ParaViewDataCollection(output_dir, &mesh);
        pv_dc->SetPrefixPath(".");
        pv_dc->SetLevelsOfDetail(2);   // subdivide P2 elements for visualization
        pv_dc->SetDataFormat(binary_output ? VTKFormat::BINARY : VTKFormat::ASCII);
        pv_dc->RegisterField("velocity", &u_gf);
        pv_dc->RegisterField("pressure", &p_gf);
        printf("=== Output: ParaView every %d steps -> ./%s/ (%s) ===\n\n",
               export_step, output_dir, binary_output ? "binary" : "ASCII");
    }

    // =================================================================
    // TIME-STEPPING LOOP (identical to phase4_2 cuSPARSE variant)
    // =================================================================
    printf("=== Time Integration (%d steps, dt=%.2e) ===\n", n_steps, dt);
    printf("  Assembly every %d steps, tol=%.1e, max_iter=%d, cf=%d\n\n",
           k_assemble, bicg_tol, bicg_max_iter, conv_freq);

    double inv_dt = 1.0/dt;
    int tpb = 256;

    cudaEvent_t sim_start, sim_stop;
    cudaEvent_t ev_asm_s, ev_asm_e, ev_bicg_s, ev_bicg_e;
    cudaEvent_t ev_pres_s, ev_pres_e, ev_proj_s, ev_proj_e;
    cudaEventCreate(&sim_start); cudaEventCreate(&sim_stop);
    cudaEventCreate(&ev_asm_s);  cudaEventCreate(&ev_asm_e);
    cudaEventCreate(&ev_bicg_s); cudaEventCreate(&ev_bicg_e);
    cudaEventCreate(&ev_pres_s); cudaEventCreate(&ev_pres_e);
    cudaEventCreate(&ev_proj_s); cudaEventCreate(&ev_proj_e);

    float asm_total_ms=0, bicg_total_ms=0, pres_total_ms=0, proj_total_ms=0;
    int total_bicg_iters=0, n_assemblies=0;

    cudaDeviceSynchronize();
    cudaEventRecord(sim_start);

    for (int step=1; step<=n_steps; step++) {

        // ── ASSEMBLY ───────────────────────────────────────────────────
        if (step==1 || (step%k_assemble==0)) {
            cudaEventRecord(ev_asm_s);
            n_assemblies++;

            launch_smagorinsky(nu_eff_d, u_n_d, elem_jac_d, dof_map_d, h_e_d, Cs, nu_lam, ne);

            CHECK_CUDA(cudaMemsetAsync(C_val_d,  0, nnz_A*sizeof(double)));
            CHECK_CUDA(cudaMemsetAsync(HS_val_d, 0, nnz_A*sizeof(double)));

            { int blks=(ne+WARPS_PER_BLOCK-1)/WARPS_PER_BLOCK;
              assemble_C_kernel<<<blks,WARPS_PER_BLOCK*32>>>(C_val_d, u_n_d,
                  elem_jac_d, dof_map_d, scat_csr_d, ne); }

            launch_assemble_HS_csr(HS_val_d, nu_eff_d, elem_jac_d, dof_map_d,
                scat_csr_d, u_n_d, inv_dt, dt, cd_scale, ne);

            { int blks=(nnz_A+tpb-1)/tpb;
              add_csr_vals<<<blks,tpb>>>(A_val_d, HS_val_d, C_val_d, nnz_A); }

            if (ess_diag_pos_d) {
                int n_ess=(int)vel_ess.size(), blks=(n_ess+tpb-1)/tpb;
                set_ess_diag_csr<<<blks,tpb>>>(A_val_d, ess_diag_pos_d, n_ess);
            }

            { int blks=(dim_vel+tpb-1)/tpb;
              extract_inv_diag_csr<<<blks,tpb>>>(inv_diag_d, A_val_d, csr_diag_pos_d, dim_vel); }

            cudaEventRecord(ev_asm_e);
        }

        // ── RHS ─────────────────────────────────────────────────────────
        if (!vel_ess.empty()) {
            int blks=((int)vel_ess.size()+tpb-1)/tpb;
            zero_bc_csr<<<blks,tpb>>>(u_n_d, vel_ess_d, (int)vel_ess.size());
        }
        CHECK_CUDA(cudaMemsetAsync(rhs_H_d, 0, dim_vel*sizeof(double)));
        { int blks=(ne*ND+tpb-1)/tpb;
          build_rhs_consistent_csr<<<blks,tpb>>>(rhs_H_d, u_n_d, elem_jac_d, dof_map_d, inv_dt, ne); }
        if (!vel_ess.empty()) {
            int blks=((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_csr<<<blks,tpb>>>(u_n_d,   vel_ess_d, bc_vel_d, (int)vel_ess.size());
            apply_bc_csr<<<blks,tpb>>>(rhs_H_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }

        // ── MOMENTUM SOLVE ───────────────────────────────────────────────
        cudaEventRecord(ev_bicg_s);
#ifdef USE_GINKGO
        int iters;
        if (gk) {
            int conv = 0;
            iters = gko_cfd_solve(gk, &conv);
            if (!conv) gko_not_converged++;
        } else {
            iters = bicg_ws.solve(bl_handle, sp_handle, &A_csr, inv_diag_d,
                                  rhs_H_d, u_star_d, bicg_tol, bicg_max_iter, conv_freq);
        }
#else
        int iters = bicg_ws.solve(bl_handle, sp_handle, &A_csr, inv_diag_d,
                                   rhs_H_d, u_star_d, bicg_tol, bicg_max_iter, conv_freq);
#endif
        total_bicg_iters += iters;
        cudaEventRecord(ev_bicg_e);

        if (!vel_ess.empty()) {
            int blks=((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_csr<<<blks,tpb>>>(u_star_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }

        // ── PRESSURE SOLVE (Jacobi-PCG) ─────────────────────────────────
        cudaEventRecord(ev_pres_s);
        B_csr.spmv(sp_handle, inv_dt, u_star_d, 0.0, rhs_p_d);
        if (pres_ess_d) {
            int blks=((int)pres_ess.size()+tpb-1)/tpb;
            apply_bc_csr<<<blks,tpb>>>(rhs_p_d, pres_ess_d, pres_bc_d, (int)pres_ess.size());
        }
        int cg_iters = sp_cg.solve(sp_handle, bl_handle, rhs_p_d, phi_d, 1e-8, 500, 20);
        cudaEventRecord(ev_pres_e);

        // ── PROJECTION ───────────────────────────────────────────────────
        cudaEventRecord(ev_proj_s);
        Bt_csr.spmv(sp_handle, 1.0, phi_d, 0.0, Bt_phi_d);
        { int blks=(dim_vel+tpb-1)/tpb;
          project_csr<<<blks,tpb>>>(u_np1_d, u_star_d, Bt_phi_d, M_diag_d, dt, dim_vel); }
        if (!vel_ess.empty()) {
            int blks=((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_csr<<<blks,tpb>>>(u_np1_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }
        cudaEventRecord(ev_proj_e);

        { double* tmp=u_n_d; u_n_d=u_np1_d; u_np1_d=tmp; }

        float asm_ms=0, bicg_ms, pres_ms, proj_ms;
        cudaEventSynchronize(ev_proj_e);
        cudaEventElapsedTime(&bicg_ms,ev_bicg_s,ev_bicg_e);
        cudaEventElapsedTime(&pres_ms,ev_pres_s,ev_pres_e);
        cudaEventElapsedTime(&proj_ms,ev_proj_s,ev_proj_e);
        bicg_total_ms+=bicg_ms; pres_total_ms+=pres_ms; proj_total_ms+=proj_ms;
        if (step==1||(step%k_assemble==0)) {
            cudaEventElapsedTime(&asm_ms,ev_asm_s,ev_asm_e);
            asm_total_ms+=asm_ms;
        }

        if (step<=5 || step%print_freq==0 || step==n_steps) {
            double umax_h=0;
            { int idx=0; cublasIdamax(bl_handle, dim_vel, u_n_d, 1, &idx);
              if (idx>0) { cudaMemcpy(&umax_h, u_n_d+idx-1, sizeof(double), cudaMemcpyDeviceToHost);
                           umax_h = fabs(umax_h); } }
            printf("  step %5d/%d  t=%.4fs  BiCGSTAB: %2d iters  SpCG:%3d iters  "
                   "asm:%.2fms  bicg:%.2fms  pres:%.2fms  proj:%.2fms  |u|_max=%.4f\n",
                   step, n_steps, step*dt, iters, cg_iters,
                   asm_ms, bicg_ms, pres_ms, proj_ms, umax_h);
        }

        // ParaView export (outside hot-path timing; disable with -es 0 for benchmarks)
        if (pv_dc && step % export_step == 0) {
            cudaMemcpy(u_export.data(), u_n_d, dim_vel *sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(p_export.data(), phi_d,  dim_pres*sizeof(double), cudaMemcpyDeviceToHost);
            for (int i = 0; i < dim_vel;  i++) u_gf[i] = u_export[i];
            for (int i = 0; i < dim_pres; i++) p_gf[i] = p_export[i];
            pv_dc->SetCycle(step);
            pv_dc->SetTime(step * dt);
            pv_dc->Save();
            printf("  [Export] step=%d t=%.4fs -> ./%s/\n", step, step*dt, output_dir);
        }
    }

    cudaEventRecord(sim_stop); cudaEventSynchronize(sim_stop);
    float sim_ms; cudaEventElapsedTime(&sim_ms, sim_start, sim_stop);

    double final_umax=0;
    { int idx=0; cublasIdamax(bl_handle,dim_vel,u_n_d,1,&idx);
      if (idx>0) { cudaMemcpy(&final_umax,u_n_d+idx-1,sizeof(double),cudaMemcpyDeviceToHost);
                   final_umax=fabs(final_umax); } }

    printf("\n=================================================================\n");
    printf("SIMULATION COMPLETE (cuSPARSE CSR)\n");
    printf("  cuSPARSE config: %s, preprocess total %.3f ms\n",
           r3_alg().name, r3_preprocess_total_ms());
    printf("=================================================================\n");
    printf("  Steps: %d, dt=%.2e, t_end=%.3f s\n", n_steps, dt, n_steps*dt);
    printf("  Assembly calls: %d (every %d steps)\n", n_assemblies, k_assemble);
    printf("  Total BiCGSTAB iters: %d (avg %.1f/step)\n",
           total_bicg_iters, (double)total_bicg_iters/n_steps);
#ifdef USE_GINKGO
    if (gk) printf("  Ginkgo momentum solves not converged: %d\n", gko_not_converged);
    else    printf("  Momentum solve: the program's BiCGSTAB (no -g given)\n");
#endif
    printf("  GPU simulation time: %.2f ms = %.2f s\n", sim_ms, sim_ms/1000.0);
    printf("  Per-step: %.3f ms (%.1f steps/s)\n", sim_ms/n_steps, 1000.0*n_steps/sim_ms);
    printf("\n--- Time Breakdown ---\n");
    printf("  Assembly:   %6.1f ms total  (%d calls)\n", asm_total_ms, n_assemblies);
    printf("  BiCGSTAB:   %6.1f ms total\n", bicg_total_ms);
    printf("  Pressure:   %6.1f ms total\n", pres_total_ms);
    printf("  Projection: %6.1f ms total\n", proj_total_ms);
    printf("=================================================================\n");
    printf("  Final |u|_max = %.4f m/s\n\n", final_umax);

    // Cleanup
    delete pv_dc;
#ifdef USE_GINKGO
    if (gk) gko_cfd_free(gk);
#endif
    bicg_ws.free_all();
    cudaFree(elem_jac_d); cudaFree(nu_eff_d); cudaFree(h_e_d);
    cudaFree(dof_map_d); cudaFree(scat_csr_d); cudaFree(csr_diag_pos_d); cudaFree(M_diag_d);
    if (vel_ess_d)     { cudaFree(vel_ess_d); cudaFree(bc_vel_d); }
    if (ess_diag_pos_d) cudaFree(ess_diag_pos_d);
    if (pres_ess_d)    { cudaFree(pres_ess_d); cudaFree(pres_bc_d); }
    cudaFree(u_n_d); cudaFree(u_np1_d); cudaFree(u_star_d); cudaFree(rhs_H_d);
    cudaFree(C_val_d); cudaFree(HS_val_d); cudaFree(inv_diag_d);
    cudaFree(rhs_p_d); cudaFree(phi_d); cudaFree(Bt_phi_d);
    sp_cg.free_all();
    cudaFree(A_rp_d); cudaFree(A_ci_d); cudaFree(A_val_d);
    cudaFree(A_csr.spmv_buf);
    cusparseDestroySpMat(A_csr.sp);
    cusparseDestroyDnVec(A_csr.vx_desc); cusparseDestroyDnVec(A_csr.vy_desc);
    cudaFree(B_csr.rowPtr_d); cudaFree(B_csr.colIdx_d); cudaFree(B_csr.val_d);
    cudaFree(B_csr.spmv_buf);
    cusparseDestroySpMat(B_csr.sp);
    cusparseDestroyDnVec(B_csr.vx_desc); cusparseDestroyDnVec(B_csr.vy_desc);
    cudaFree(Bt_csr.rowPtr_d); cudaFree(Bt_csr.colIdx_d); cudaFree(Bt_csr.val_d);
    cudaFree(Bt_csr.spmv_buf);
    cusparseDestroySpMat(Bt_csr.sp);
    cusparseDestroyDnVec(Bt_csr.vx_desc); cusparseDestroyDnVec(Bt_csr.vy_desc);
    delete Bt_sp; delete Sp_sp;
    cublasDestroy(bl_handle); cusparseDestroy(sp_handle);

    cudaEventDestroy(sim_start); cudaEventDestroy(sim_stop);
    cudaEventDestroy(ev_asm_s); cudaEventDestroy(ev_asm_e);
    cudaEventDestroy(ev_bicg_s); cudaEventDestroy(ev_bicg_e);
    cudaEventDestroy(ev_pres_s); cudaEventDestroy(ev_pres_e);
    cudaEventDestroy(ev_proj_s); cudaEventDestroy(ev_proj_e);

    printf("=== Done ===\n");
    return 0;
}
