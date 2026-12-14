// navier_helmet_gpu.cu — Phase 4_3: MFEM setup + GPU Navier-Stokes (EHYB)
//
// Replaces phase4_2's .txt data file reads with MFEM in-memory computation.
// GPU hot loop (EHYB BiCGSTAB + GPU assembly) is identical to phase4_2.
//
// MFEM is used ONLY at initialization:
//   - Load mesh, build P2/P1 FE spaces
//   - Compute T1/T2 reference tensors from P2 basis
//   - Compute M_ref/K_ref/dNdxi reference tensors from P2 basis
//   - Compute elem_jacobians and elem_dof_map from mesh
//   - Assemble M, B, Bt, S_p (once)
//   - Build A_oseen sparsity (H at u=0), build scatter_map
//   - Project BCs via ProjectBdrCoefficient
//   - Optional: load initial condition from -ic file
//
// GPU hot loop: Smagorinsky -> C-assembly (EHYB) -> HS-assembly (EHYB)
//              -> A=H+C -> BiCGSTAB -> pressure (cublasDgemv) -> projection
//
// CLI:
//   ./navier_helmet_gpu -m ../../meshTool/output/helmet_coarse.mesh
//   ./navier_helmet_gpu -m ... -ic u_n.txt   (restart from file)
//   ./navier_helmet_gpu -m ... -n 4000 -dt 5e-4 -kA 5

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
// cusolverDn.h no longer needed (S_p uses iterative CG, not dense Cholesky)

#include "gpu_detect.h"
#include "kernel.h"
#include "reordering.h"
#include "spmv.h"
#include "convert.h"
#include "mmio.h"
#include "assemble_c_ehyb.cuh"
#include "assemble_hs_ehyb.cuh"
#include "add_hc.cuh"
#include "smagorinsky.cuh"

using namespace mfem;

// =====================================================================
// Error-checking macros
// =====================================================================
#define CHECK_CUDA(x)  { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} }
#define CHECK_CUSPARSE(x) { cusparseStatus_t e=(x); if(e!=CUSPARSE_STATUS_SUCCESS){ \
    fprintf(stderr,"cuSPARSE error %s:%d: %d\n",__FILE__,__LINE__,(int)e);exit(1);} }
#define CHECK_CUBLAS(x)   { cublasStatus_t e=(x); if(e!=CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr,"cuBLAS error %s:%d: %d\n",__FILE__,__LINE__,(int)e);exit(1);} }

// Forward declaration
__global__ void jacobi_apply_kernel(int n, const double* inv_diag,
                                     const double* x, double* z);

// =====================================================================
// Zero-malloc BiCGSTAB with pre-allocated workspace (identical to phase4_2)
// =====================================================================
__global__ void kBicgComputeBeta(double* beta,
    const double* rho_new, const double* rho_old,
    const double* alpha,   const double* omega)
{
    *beta = (*rho_new / (*rho_old + 1e-300)) * (*alpha / (*omega + 1e-300));
}
__global__ void kBicgComputeAlpha(double* alpha, double* neg_alpha,
    const double* rho, const double* rhat_v)
{
    double a = *rho / (*rhat_v + 1e-300);
    *alpha = a;  *neg_alpha = -a;
}
__global__ void kBicgComputeOmega(double* omega, double* neg_omega,
    const double* ts, const double* tt)
{
    double w = *ts / (*tt + 1e-300);
    *omega = w;  *neg_omega = -w;
}
__global__ void kBicgSetOne(double* x) { *x = 1.0; }
__global__ void kBicgCopyScalar(double* dst, const double* src) { *dst = *src; }

struct BiCGSTABWorkspace {
    double *r, *r_hat, *p, *p_hat, *v, *s, *s_hat, *t;
    double *rho, *rho_new, *rhat_v, *ts, *tt;
    double *alpha, *neg_alpha, *beta;
    double *omega, *neg_omega;
    double *rnorm, *bnorm, *one;
    int *d_conv, *h_conv;
    int dim;

    void init(int _dim) {
        dim = _dim;
        CHECK_CUDA(cudaMalloc(&r,         dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&r_hat,     dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&p,         dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&p_hat,     dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&v,         dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&s,         dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&s_hat,     dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&t,         dim*sizeof(double)));
        CHECK_CUDA(cudaMalloc(&rho,       sizeof(double)));
        CHECK_CUDA(cudaMalloc(&rho_new,   sizeof(double)));
        CHECK_CUDA(cudaMalloc(&rhat_v,    sizeof(double)));
        CHECK_CUDA(cudaMalloc(&ts,        sizeof(double)));
        CHECK_CUDA(cudaMalloc(&tt,        sizeof(double)));
        CHECK_CUDA(cudaMalloc(&alpha,     sizeof(double)));
        CHECK_CUDA(cudaMalloc(&neg_alpha, sizeof(double)));
        CHECK_CUDA(cudaMalloc(&beta,      sizeof(double)));
        CHECK_CUDA(cudaMalloc(&omega,     sizeof(double)));
        CHECK_CUDA(cudaMalloc(&neg_omega, sizeof(double)));
        CHECK_CUDA(cudaMalloc(&rnorm,     sizeof(double)));
        CHECK_CUDA(cudaMalloc(&bnorm,     sizeof(double)));
        CHECK_CUDA(cudaMalloc(&one,       sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_conv,    sizeof(int)));
        CHECK_CUDA(cudaMallocHost(&h_conv, sizeof(int)));
        kBicgSetOne<<<1,1>>>(one);
    }

    int solve(cublasHandle_t bl, matrixEHYB* ehyb_d_ptr,
              const double* inv_diag_d, const double* b_d, double* x_d,
              double tol, int max_iter, int conv_check_freq, int /*sizeER_val*/)
    {
        const double h1 = 1.0, h0 = 0.0;
        int tpb = 256, blks = (dim + tpb-1) / tpb;

        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
        CHECK_CUBLAS(cublasDcopy(bl, dim, b_d, 1, r, 1));
        CHECK_CUBLAS(cublasDcopy(bl, dim, b_d, 1, r_hat, 1));
        CHECK_CUDA(cudaMemset(x_d, 0, dim*sizeof(double)));
        CHECK_CUDA(cudaMemset(p,   0, dim*sizeof(double)));
        CHECK_CUDA(cudaMemset(v,   0, dim*sizeof(double)));
        kBicgSetOne<<<1,1>>>(rho);
        kBicgSetOne<<<1,1>>>(alpha);
        kBicgSetOne<<<1,1>>>(omega);
        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(cublasDnrm2(bl, dim, b_d, 1, bnorm));

        *h_conv = 0;

        for (int it = 0; it < max_iter; it++) {
            CHECK_CUBLAS(cublasDdot(bl, dim, r_hat, 1, r, 1, rho_new));
            kBicgComputeBeta<<<1,1>>>(beta, rho_new, rho, alpha, omega);
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_omega, v, 1, p, 1));
            CHECK_CUBLAS(cublasDscal(bl, dim, beta, p, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, one, r, 1, p, 1));
            jacobi_apply_kernel<<<blks,tpb>>>(dim, inv_diag_d, p, p_hat);
            ehybSpMV(ehyb_d_ptr, nullptr, p_hat, v);
            CHECK_CUBLAS(cublasDdot(bl, dim, r_hat, 1, v, 1, rhat_v));
            kBicgComputeAlpha<<<1,1>>>(alpha, neg_alpha, rho_new, rhat_v);
            CHECK_CUBLAS(cublasDcopy(bl, dim, r, 1, s, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_alpha, v, 1, s, 1));
            jacobi_apply_kernel<<<blks,tpb>>>(dim, inv_diag_d, s, s_hat);
            ehybSpMV(ehyb_d_ptr, nullptr, s_hat, t);
            CHECK_CUBLAS(cublasDdot(bl, dim, t, 1, s, 1, ts));
            CHECK_CUBLAS(cublasDdot(bl, dim, t, 1, t, 1, tt));
            kBicgComputeOmega<<<1,1>>>(omega, neg_omega, ts, tt);
            CHECK_CUBLAS(cublasDaxpy(bl, dim, alpha, p_hat, 1, x_d, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, omega, s_hat, 1, x_d, 1));
            CHECK_CUBLAS(cublasDcopy(bl, dim, s, 1, r, 1));
            CHECK_CUBLAS(cublasDaxpy(bl, dim, neg_omega, t, 1, r, 1));
            kBicgCopyScalar<<<1,1>>>(rho, rho_new);

            if ((it+1) % conv_check_freq == 0 || it == max_iter-1) {
                double rnorm_h, bnorm_h;
                CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
                CHECK_CUBLAS(cublasDnrm2(bl, dim, r, 1, &rnorm_h));
                CHECK_CUDA(cudaMemcpy(&bnorm_h, bnorm, sizeof(double), cudaMemcpyDeviceToHost));
                if (rnorm_h < tol * bnorm_h) return it+1;
                if (it == max_iter-1)
                    fprintf(stderr, "  [BiCGSTAB WARNING] max_iter=%d hit: rel=%.4e\n",
                            max_iter, rnorm_h/(bnorm_h+1e-300));
                CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_DEVICE));
            }
        }
        CHECK_CUBLAS(cublasSetPointerMode(bl, CUBLAS_POINTER_MODE_HOST));
        return max_iter;
    }

    void free_workspace() {
        cudaFree(r); cudaFree(r_hat); cudaFree(p); cudaFree(p_hat);
        cudaFree(v); cudaFree(s); cudaFree(s_hat); cudaFree(t);
        cudaFree(rho); cudaFree(rho_new); cudaFree(rhat_v); cudaFree(ts); cudaFree(tt);
        cudaFree(alpha); cudaFree(neg_alpha); cudaFree(beta);
        cudaFree(omega); cudaFree(neg_omega);
        cudaFree(rnorm); cudaFree(bnorm); cudaFree(one);
        cudaFree(d_conv); cudaFreeHost(h_conv);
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
        jacobi_apply_kernel<<<blks,tpb>>>(n, d_invdiag, d_r, d_z);      // z = M^{-1}r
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

            jacobi_apply_kernel<<<blks,tpb>>>(n, d_invdiag, d_r, d_z);  // z = M^{-1}r
            CHECK_CUBLAS(cublasDdot(bl_h, n, d_r, 1, d_z, 1, d_rz_new)); // rz_new = r·z
            sp_cg_beta<<<1,1>>>(d_beta, d_rz, d_rz_new);                 // β = rz_new/rz; rz=rz_new
            CHECK_CUBLAS(cublasDscal(bl_h, n, d_beta, d_p,   1));        // p = β*p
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
// GPU kernels (identical to phase4_2)
// =====================================================================
__global__ void jacobi_apply_kernel(int n, const double* inv_diag,
                                     const double* x, double* z)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) z[i] = inv_diag[i] * x[i];
}

__global__ void build_rhs_consistent_kernel(double* rhs,
                                             const double* u_n,
                                             const double* elem_jac,
                                             const int*    dof_map,
                                             double inv_dt, int ne)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ne * ND) return;
    int e = tid / ND;
    int i = tid % ND;
    double detJ = elem_jac[e * 10 + 9];
    for (int ci = 0; ci < NDIM; ci++) {
        int gi = dof_map[(long long)e*NDOF + ci*ND + i];
        double val = 0.0;
        for (int j = 0; j < ND; j++)
            val += d_M_ref[i*ND + j] * u_n[dof_map[(long long)e*NDOF + ci*ND + j]];
        atomicAdd(&rhs[gi], inv_dt * detJ * val);
    }
}

__global__ void apply_bc_kernel(double* u, const int* ess_dofs,
                                 const double* bc_vals, int n_ess)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n_ess) u[ess_dofs[i]] = bc_vals[i];
}

__global__ void zero_bc_kernel(double* v, const int* ess_dofs, int n) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n) v[ess_dofs[k]] = 0.0;
}

__global__ void compute_h_e_kernel(double* h_e, const double* elem_jac, int ne) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) h_e[e] = cbrt(elem_jac[e * 10 + 9]);
}

__global__ void vector_reorder_kernel(double* dst, const double* src,
                                       const int* reorderList, int n)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) dst[reorderList[i]] = src[i];
}

__global__ void vector_recover_kernel(double* dst, const double* src,
                                       const int* reorderList, int n)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) dst[i] = src[reorderList[i]];
}

__global__ void extract_inv_diag_ehyb_kernel(double* inv_diag,
    const double* ell, const double* er, const int* diag_map, int n)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    int m = diag_map[i];
    double d;
    if (m >= 0)       d = ell[m];
    else if (m <= -2) d = er[-(m+2)];
    else              d = 1.0;
    inv_diag[i] = (fabs(d) > 1e-300) ? 1.0/d : 1.0;
}

__global__ void set_ess_diag_kernel(double* ell, double* er,
    const int* ess_diag_pos, int n_ess)
{
    int k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k >= n_ess) return;
    int m = ess_diag_pos[k];
    if (m >= 0)       ell[m]      = 1.0;
    else if (m <= -2) er[-(m+2)]  = 1.0;
}

__global__ void project_kernel(double* u_np1, const double* u_star,
                                const double* Bt_phi, const double* M_diag,
                                double dt, int n)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) u_np1[i] = u_star[i] - dt * Bt_phi[i] / M_diag[i];
}

// =====================================================================
// cuSPARSE CSR SpMV helper (for B, Bt)
// =====================================================================
struct CsrMat {
    int n, m, nnz;
    int* d_rp; int* d_ci; double* d_v;
    cusparseSpMatDescr_t sp;
    cusparseDnVecDescr_t vx_desc=nullptr, vy_desc=nullptr;
    double *vx_buf=nullptr, *vy_buf=nullptr;
    void*  spmv_buf=nullptr;
};

static void upload_csr(CsrMat* M, int n, int m, int nnz,
                        const std::vector<int>& rp,
                        const std::vector<int>& ci,
                        const std::vector<double>& v)
{
    M->n = n; M->m = m; M->nnz = nnz;
    CHECK_CUDA(cudaMalloc(&M->d_rp, (n+1)*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&M->d_ci,  nnz *sizeof(int)));
    CHECK_CUDA(cudaMalloc(&M->d_v,   nnz *sizeof(double)));
    CHECK_CUDA(cudaMemcpy(M->d_rp, rp.data(), (n+1)*sizeof(int),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(M->d_ci, ci.data(),  nnz *sizeof(int),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(M->d_v,  v.data(),   nnz *sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUSPARSE(cusparseCreateCsr(&M->sp, n, m, nnz, M->d_rp, M->d_ci, M->d_v,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
}

static void prep_spmv(cusparseHandle_t sp, CsrMat* A) {
    double alpha=1.0, beta=0.0;
    CHECK_CUDA(cudaMalloc(&A->vx_buf, A->m * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&A->vy_buf, A->n * sizeof(double)));
    CHECK_CUSPARSE(cusparseCreateDnVec(&A->vx_desc, A->m, A->vx_buf, CUDA_R_64F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&A->vy_desc, A->n, A->vy_buf, CUDA_R_64F));
    size_t bs = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, A->sp, A->vx_desc, &beta, A->vy_desc,
        CUDA_R_64F, R3_SPMV_ALG, &bs));
    if (bs > 0) CHECK_CUDA(cudaMalloc(&A->spmv_buf, bs));
    r3_preprocess(sp, A->sp, A->vx_desc, A->vy_desc, A->n, A->m, A->spmv_buf,
                  nullptr, nullptr, "cfd_B/Bt");
}

static void spmv_csr(cusparseHandle_t sp, CsrMat* A, double alpha, double* x,
                     double beta, double* y) {
    CHECK_CUSPARSE(cusparseDnVecSetValues(A->vx_desc, x));
    CHECK_CUSPARSE(cusparseDnVecSetValues(A->vy_desc, y));
    CHECK_CUSPARSE(cusparseSpMV(sp, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, A->sp, A->vx_desc, &beta, A->vy_desc,
        CUDA_R_64F, R3_SPMV_ALG, A->spmv_buf));
}

// =====================================================================
// Build matrixCOO from CSR arrays (for EHYB construction)
// =====================================================================
static void build_matrix_coo(matrixCOO* mat, int dim, int nnz,
    const std::vector<int>& rows, const std::vector<int>& cols,
    const std::vector<double>& vals)
{
    mat->dimension    = dim;
    mat->totalNum     = nnz;
    mat->partBoundary = (int*)calloc(dim, sizeof(int));
    mat->reorderList  = (int*)calloc(dim, sizeof(int));
    mat->numInRow     = (int*)calloc(dim, sizeof(int));
    mat->numInRow2    = (int*)calloc(dim, sizeof(int));
    mat->diag         = (double*)malloc(dim * sizeof(double));
    mat->origFlatIdx  = NULL;
    mat->I            = (int*)malloc(nnz * sizeof(int));
    mat->J            = (int*)malloc(nnz * sizeof(int));
    mat->V            = (double*)malloc(nnz * sizeof(double));
    memset(mat->diag, 0, dim * sizeof(double));

    for (int k = 0; k < nnz; k++) mat->numInRow[rows[k]]++;
    mat->rowIdx = (int*)malloc((dim + 1) * sizeof(int));
    mat->rowIdx[0] = 0;
    int maxCol = 0;
    for (int i = 1; i <= dim; i++) {
        mat->rowIdx[i] = mat->rowIdx[i-1] + mat->numInRow[i-1];
        if (mat->numInRow[i-1] > maxCol) maxCol = mat->numInRow[i-1];
        mat->numInRow[i-1] = 0;
    }
    int* fill = (int*)calloc(dim, sizeof(int));
    for (int k = 0; k < nnz; k++) {
        int r = rows[k], c = cols[k]; double v2 = vals[k];
        int pos = mat->rowIdx[r] + fill[r]++;
        mat->I[pos] = r; mat->J[pos] = c; mat->V[pos] = v2;
        if (r == c) mat->diag[r] = v2;
    }
    free(fill);
    for (int i = 0; i < dim; i++)
        mat->numInRow[i] = mat->rowIdx[i+1] - mat->rowIdx[i];
    mat->maxCol = maxCol;
}

static void upload_ehyb_to_device(matrixEHYB* h, matrixEHYB* d,
                                   int sizeBlockELL, int sizeER)
{
    d->dimension       = h->dimension;
    d->kernelPerPart   = h->kernelPerPart;
    d->numOfRowER      = h->numOfRowER;
    d->nParts          = h->nParts;
    d->vectorCacheSize = h->vectorCacheSize;
    int blockNumER   = (int)ceil((double)h->numOfRowER / 32);
    int blockPerPart = h->vectorCacheSize / 32;
    int warpIdxER    = 0;
    CHECK_CUDA(cudaMalloc(&d->warpIdxER_d,     sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->outER,           h->numOfRowER * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d->biasVecBlockELL, h->nParts * blockPerPart * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->widthVecBlockELL,h->nParts * blockPerPart * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->partBoundary,    (h->nParts+1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->valBlockELL,     sizeBlockELL * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d->colBlockELL,     sizeBlockELL * sizeof(int16_t)));
    CHECK_CUDA(cudaMalloc(&d->rowVecER,        h->numOfRowER * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->biasVecER,       blockNumER * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->widthVecER,      blockNumER * sizeof(int16_t)));
    CHECK_CUDA(cudaMalloc(&d->colER,           sizeER * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d->valER,           sizeER * sizeof(double)));
    CHECK_CUDA(cudaMemcpy(d->warpIdxER_d,      &warpIdxER,              sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->biasVecBlockELL,  h->biasVecBlockELL,      h->nParts*blockPerPart*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->widthVecBlockELL, h->widthVecBlockELL,     h->nParts*blockPerPart*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->partBoundary,     h->partBoundary,         (h->nParts+1)*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->valBlockELL,      h->valBlockELL,          sizeBlockELL*sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->colBlockELL,      h->colBlockELL,          sizeBlockELL*sizeof(int16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->rowVecER,         h->rowVecER,             h->numOfRowER*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->biasVecER,        h->biasVecER,            blockNumER*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->widthVecER,       h->widthVecER,           blockNumER*sizeof(int16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->colER,            h->colER,                sizeER*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d->valER,            h->valER,                sizeER*sizeof(double), cudaMemcpyHostToDevice));
}

// =====================================================================
// Inlet velocity BC: U = (0, 0, -u_in)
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

// =====================================================================
// Print usage
// =====================================================================
static void usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("  -m  <mesh>  mesh file (required)\n");
    printf("  -ic <file>  initial condition file (optional restart; one value/line)\n");
    printf("  -n  <N>     number of time steps (default: 4000)\n");
    printf("  -dt <dt>    time step (default: 1e-3)\n");
    printf("  -kA <k>     assembly frequency: every k steps (default: 5)\n");
    printf("  -cf <f>     BiCGSTAB convergence check freq in iters (default: 8)\n");
    printf("  -tol <t>    BiCGSTAB tolerance (default: 1e-8)\n");
    printf("  -mi <m>     BiCGSTAB max iters (default: 100)\n");
    printf("  -pf <p>     print frequency in steps (default: 100)\n");
    printf("  -nu <nu>    kinematic viscosity [m^2/s] (default: 1.5e-5)\n");
    printf("  -Cs <Cs>    Smagorinsky constant (default: 0.1)\n");
    printf("  -u  <u>     inlet velocity [m/s] (default: 1.0)\n");
    printf("  -cd <cd>    crosswind diffusion scale (default: 0.1)\n");
    printf("  -es <N>     save ParaView output every N steps; 0=disabled (default: 0)\n");
    printf("  -od <dir>   output directory for ParaView files (default: output)\n");
    printf("  -bin        write binary .vtu files (default: ASCII)\n");
    printf("  Note: use -es 0 for pure timing benchmarks (no I/O overhead)\n");
}

// =====================================================================
// MAIN
// =====================================================================
int main(int argc, char* argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);

    // --- Parse CLI ---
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

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i],"-m")   && i+1<argc) { mesh_file      = argv[++i]; }
        else if (!strcmp(argv[i],"-ic")  && i+1<argc) { ic_file        = argv[++i]; }
        else if (!strcmp(argv[i],"-n")   && i+1<argc) { n_steps        = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-dt")  && i+1<argc) { dt             = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-kA")  && i+1<argc) { k_assemble     = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-cf")  && i+1<argc) { conv_freq      = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-tol") && i+1<argc) { bicg_tol       = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-mi")  && i+1<argc) { bicg_max_iter  = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-pf")  && i+1<argc) { print_freq     = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-nu")  && i+1<argc) { nu_lam         = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-Cs")  && i+1<argc) { Cs             = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-u")   && i+1<argc) { u_inlet        = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-cd")  && i+1<argc) { cd_scale       = atof(argv[++i]); }
        else if (!strcmp(argv[i],"-es")  && i+1<argc) { export_step    = atoi(argv[++i]); }
        else if (!strcmp(argv[i],"-od")  && i+1<argc) { output_dir     = argv[++i]; }
        else if (!strcmp(argv[i],"-bin"))              { binary_output  = true; }
        else if (!strcmp(argv[i],"-h"))  { usage(argv[0]); return 0; }
        else { printf("Unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!mesh_file) {
        fprintf(stderr, "ERROR: -m <mesh_file> is required\n");
        usage(argv[0]); return 1;
    }

    printf("=== navier_helmet_gpu: MFEM + GPU Navier-Stokes LES ===\n");
    printf("  Mesh: %s\n", mesh_file);
    if (ic_file) printf("  IC:   %s\n", ic_file);
    printf("  u_inlet=%.2f m/s, nu=%.2e, Cs=%.2f, supg=on, cd=%.2f\n",
           u_inlet, nu_lam, Cs, cd_scale);
    printf("  Steps: %d, dt=%.2e, t_end=%.3f s, k_assemble=%d\n\n",
           n_steps, dt, n_steps*dt, k_assemble);

    // --- GPU Setup ---
    r3_device_guard();
    cudaSetDevice(0);
    GPUConfig gpuCfg = detectGPU(0);
    printGPUInfo(&gpuCfg);
    printf("\n");

    cusparseHandle_t sp_handle;
    cublasHandle_t   bl_handle;
    CHECK_CUSPARSE(cusparseCreate(&sp_handle));
    CHECK_CUBLAS(cublasCreate(&bl_handle));

    // =================================================================
    // MFEM SETUP — runs once, no .txt files
    // =================================================================
    printf("=== MFEM Setup ===\n");

    // --- Load and scale mesh ---
    Mesh mesh(mesh_file, 1, 1);
    int dim = mesh.Dimension();  // 3
    mesh.Transform([&](const Vector &x_in, Vector &x_out) {
        x_out.SetSize(dim);
        for (int d2 = 0; d2 < dim; d2++) x_out(d2) = x_in(d2) * 1e-3;
    });
    int ne = mesh.GetNE();
    printf("  Elements: %d   Vertices: %d\n", ne, mesh.GetNV());

    // --- FE spaces: P2 velocity, P1 pressure (Taylor-Hood) ---
    H1_FECollection fec_vel(2, dim);   // P2
    H1_FECollection fec_pres(1, dim);  // P1
    FiniteElementSpace vfes(&mesh, &fec_vel, dim);
    FiniteElementSpace pfes(&mesh, &fec_pres);

    int dim_vel  = vfes.GetTrueVSize();
    int dim_pres = pfes.GetTrueVSize();
    printf("  DOFs: velocity=%d  pressure=%d\n", dim_vel, dim_pres);

    // --- Boundary attributes ---
    int max_bdr = mesh.bdr_attributes.Max();
    Array<int> inlet_attr(max_bdr), helmet_attr(max_bdr),
               outlet_attr(max_bdr), all_vel_attr(max_bdr);
    inlet_attr = 0; helmet_attr = 0; outlet_attr = 0; all_vel_attr = 0;
    if (mesh.bdr_attributes.Find(1) >= 0) { inlet_attr[0]  = 1; all_vel_attr[0] = 1; }
    if (mesh.bdr_attributes.Find(4) >= 0) { helmet_attr[3] = 1; all_vel_attr[3] = 1; }
    // outlet attr=2 for pressure BC
    if (mesh.bdr_attributes.Find(2) >= 0) outlet_attr[1] = 1;

    // --- Essential DOFs ---
    Array<int> vel_ess_arr, pres_ess_arr;
    vfes.GetEssentialTrueDofs(all_vel_attr,  vel_ess_arr);
    pfes.GetEssentialTrueDofs(outlet_attr,   pres_ess_arr);
    if (pres_ess_arr.Size() == 0) pres_ess_arr.Append(0);  // pin pressure DOF 0
    printf("  vel_ess: %d   pres_ess: %d\n", vel_ess_arr.Size(), pres_ess_arr.Size());

    std::vector<int> vel_ess(vel_ess_arr.GetData(), vel_ess_arr.GetData() + vel_ess_arr.Size());
    std::vector<int> pres_ess(pres_ess_arr.GetData(), pres_ess_arr.GetData() + pres_ess_arr.Size());

    // --- BC values: project inlet + helmet BCs ---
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

    // Override with IC file if provided (restart)
    if (ic_file) {
        FILE* fi = fopen(ic_file, "r");
        if (!fi) { fprintf(stderr, "ERROR: cannot open IC file %s\n", ic_file); return 1; }
        for (int i = 0; i < dim_vel; i++)
            if (fscanf(fi, "%lf", &u_n_h[i]) != 1) {
                fprintf(stderr, "ERROR: short read in IC file at index %d\n", i); return 1;
            }
        fclose(fi);
        printf("  Loaded IC from %s\n", ic_file);
    }

    // BC values: extract prescribed values from u_n_h
    std::vector<double> bc_vel(vel_ess.size());
    for (size_t i = 0; i < vel_ess.size(); i++) bc_vel[i] = u_n_h[vel_ess[i]];

    // =================================================================
    // COMPUTE REFERENCE TENSORS (from MFEM P2 reference element)
    // =================================================================
    printf("\n=== Reference Tensors ===\n");

    const FiniteElement* fe_ref = fec_vel.FiniteElementForGeometry(Geometry::TETRAHEDRON);
    int nd  = fe_ref->GetDof();   // 10
    // Quadrature order = 2*p + 1 = 5 (matches phase4_1 compute_T_ref.cpp)
    const IntegrationRule& ir = IntRules.Get(Geometry::TETRAHEDRON, 2*2 + 1);
    int nq = ir.GetNPoints();
    printf("  P2 tet: nd=%d, quadrature NQ=%d (order 5)\n", nd, nq);

    // T1[i,j,k,n] = Σ_q w_q * φ_i * φ_k * ∂φ_j/∂ξ_n
    // T2[i,j,k,n] = Σ_q w_q * φ_i * φ_j * ∂φ_k/∂ξ_n
    // Layout: ((i*ND+j)*ND+k)*DIM+n,  total = 10*10*10*3 = 3000
    const int t_ref_size = nd * nd * nd * dim;
    std::vector<double> T1(t_ref_size, 0.0), T2(t_ref_size, 0.0);

    // M_ref[i*nd+j] = Σ_q w_q * φ_i * φ_j
    // K_ref[(i*nd+j)*9 + m*3+n] = Σ_q w_q * dφ_i/dξ_m * dφ_j/dξ_n
    std::vector<double> M_ref_h(nd*nd, 0.0);
    std::vector<double> K_ref_h(nd*nd*9, 0.0);
    std::vector<double> N_quad_h(nq*nd, 0.0);
    std::vector<double> dNdxi_q_h(nq*nd*dim, 0.0);
    std::vector<double> wq_h(nq, 0.0);

    for (int q = 0; q < nq; q++) {
        const IntegrationPoint& ip = ir.IntPoint(q);
        double w = ip.weight;
        wq_h[q] = w;

        Vector shape(nd);
        DenseMatrix dshape(nd, dim);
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
                        // T1[i,j,k,n] = Σ w * φ_i * φ_k * ∂φ_j/∂ξ_n
                        T1[((i*nd+j)*nd+k2)*dim+n] += w * shape[i] * shape[k2] * dshape(j, n);
                        // T2[i,j,k,n] = Σ w * φ_i * φ_j * ∂φ_k/∂ξ_n
                        T2[((i*nd+j)*nd+k2)*dim+n] += w * shape[i] * shape[j] * dshape(k2, n);
                    }
            }
    }

    // dNdxi at centroid (for Smagorinsky)
    std::vector<double> dNdxi_c_h(nd*dim, 0.0);
    {
        IntegrationPoint ip_c; ip_c.Set3(0.25, 0.25, 0.25);
        DenseMatrix dshape_c(nd, dim);
        fe_ref->CalcDShape(ip_c, dshape_c);
        for (int k2 = 0; k2 < nd; k2++)
            for (int p = 0; p < dim; p++)
                dNdxi_c_h[k2*dim + p] = dshape_c(k2, p);
    }

    // Upload T1/T2 to GPU constant memory
    upload_T_ref(T1.data(), T2.data());
    printf("  T1/T2 uploaded to constant memory.\n");

    // Upload HS ref tensors
    upload_HS_ref(M_ref_h.data(), K_ref_h.data(), N_quad_h.data(),
                  dNdxi_q_h.data(), wq_h.data(), nq);
    printf("  HS reference tensors uploaded (NQ=%d).\n", nq);

    // Upload dNdxi centroid (Smagorinsky)
    upload_dNdxi_ref(dNdxi_c_h.data());
    printf("  dNdxi centroid uploaded (Smagorinsky).\n");

    // =================================================================
    // COMPUTE ELEM_JACOBIANS and ELEM_DOF_MAP from MFEM
    // =================================================================
    printf("\n=== Mesh Data ===\n");

    // elem_jacobians: [ne x 10] — J[9] row-major + |detJ|
    // Evaluated at centroid (0.25,0.25,0.25) — consistent with GPU kernels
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
            elem_jac[e*10 + 9] = T->Weight();  // |det J|
        }
    }
    printf("  elem_jacobians: %d elements\n", ne);

    // elem_dof_map: [ne x NDOF] — NDOF=30 (10 nodes x 3 components)
    // Layout: dof_map[e*NDOF + ci*ND + k] = global DOF for (element e, component ci, node k)
    // MFEM GetElementVDofs returns: [x-DOFs, y-DOFs, z-DOFs] each of length nd=10
    std::vector<int> dof_map(ne * 30);
    {
        Array<int> vdofs;
        for (int e = 0; e < ne; e++) {
            vfes.GetElementVDofs(e, vdofs);
            for (int i2 = 0; i2 < vdofs.Size(); i2++) {
                int dof = vdofs[i2];
                if (dof < 0) dof = -1 - dof;  // decode signed DOF (orientation)
                dof_map[e*30 + i2] = dof;
            }
        }
    }
    printf("  elem_dof_map: %d x 30\n", ne);

    // =================================================================
    // ASSEMBLE FIXED MATRICES via MFEM (M, B, Bt, S_p)
    // =================================================================
    printf("\n=== Matrix Assembly ===\n");

    // Mass matrix M (for M_diag)
    BilinearForm M_form(&vfes);
    M_form.AddDomainIntegrator(new VectorMassIntegrator());
    M_form.Assemble(); M_form.Finalize();
    SparseMatrix& M_sp = M_form.SpMat();

    std::vector<double> M_diag_h(dim_vel);
    for (int i = 0; i < dim_vel; i++) M_diag_h[i] = M_sp(i, i);
    printf("  M assembled, diagonal extracted (%d DOFs).\n", dim_vel);

    // B = div operator (pressure_DOFs x velocity_DOFs)
    MixedBilinearForm B_form(&vfes, &pfes);
    B_form.AddDomainIntegrator(new VectorDivergenceIntegrator());
    B_form.Assemble(); B_form.Finalize();
    SparseMatrix& B_sp = B_form.SpMat();

    // Bt = B^T
    SparseMatrix* Bt_sp = Transpose(B_sp);
    printf("  B assembled: %d x %d, nnz=%d\n", B_sp.Height(), B_sp.Width(), B_sp.NumNonZeroElems());

    // S_p = B * diag(1/M_diag) * B^T
    SparseMatrix* W = new SparseMatrix(*Bt_sp);
    for (int i = 0; i < dim_vel; i++) {
        double* vals = W->GetRowEntries(i);
        for (int j = 0; j < W->RowSize(i); j++)
            vals[j] /= M_diag_h[i];
    }
    SparseMatrix* Sp_sp = mfem::Mult(B_sp, *W);
    delete W;

    // Apply pressure BC (eliminate one DOF to fix pressure gauge)
    for (int i = 0; i < pres_ess_arr.Size(); i++)
        Sp_sp->EliminateRowCol(pres_ess_arr[i]);
    printf("  S_p assembled: %d x %d, nnz=%d\n",
           Sp_sp->Height(), Sp_sp->Width(), Sp_sp->NumNonZeroElems());

    // =================================================================
    // BUILD INITIAL A_oseen SPARSITY (H assembled at u=0, nu=nu_lam)
    // Used only to determine sparsity pattern for EHYB construction.
    // Values are overwritten every k_assemble steps by GPU kernels.
    // =================================================================
    printf("\n=== EHYB Setup ===\n");

    ConstantCoefficient inv_dt_coeff(1.0 / dt);
    Vector nu_eff_mfem(ne); nu_eff_mfem = nu_lam;
    // Piecewise-element coefficient for nu_eff
    class PWElemCoeff2 : public Coefficient {
        const Vector& v;
    public:
        PWElemCoeff2(const Vector& v_) : v(v_) {}
        double Eval(ElementTransformation& T, const IntegrationPoint&) override
        { return v[T.ElementNo]; }
    } nu_eff_coeff(nu_eff_mfem);

    // H at u=0 (no SUPG/convection at startup): sparsity matches full A_oseen
    BilinearForm H_form(&vfes);
    H_form.AddDomainIntegrator(new VectorMassIntegrator(inv_dt_coeff));
    H_form.AddDomainIntegrator(new VectorDiffusionIntegrator(nu_eff_coeff));
    H_form.Assemble(); H_form.Finalize();
    SparseMatrix& H_sp = H_form.SpMat();

    // A_oseen = H (at u=0) — sparsity used for EHYB, values from GPU assembly
    // Note: convection C has the same or subset sparsity as H for this mesh,
    // so H sparsity is a superset that covers A = H + C.
    // Build COO from CSR for EHYB
    H_sp.SortColumnIndices();   // binary search in scatter map requires sorted columns
    int nnz_A = H_sp.NumNonZeroElems();
    printf("  A_oseen (H at u=0): %d x %d, NNZ=%d\n", dim_vel, dim_vel, nnz_A);

    std::vector<int>    A_rp(dim_vel + 1), A_ci(nnz_A);
    std::vector<double> A_v(nnz_A, 0.0);
    // Extract CSR from MFEM SparseMatrix
    {
        int* rp_ptr = H_sp.GetI();
        int* ci_ptr = H_sp.GetJ();
        double* v_ptr = H_sp.GetData();
        for (int i = 0; i <= dim_vel; i++) A_rp[i] = rp_ptr[i];
        for (int k = 0; k < nnz_A; k++) { A_ci[k] = ci_ptr[k]; A_v[k] = v_ptr[k]; }
    }

    std::vector<int>    A_rows(nnz_A), A_cols(nnz_A);
    for (int i = 0; i < dim_vel; i++)
        for (int k = A_rp[i]; k < A_rp[i+1]; k++) {
            A_rows[k] = i; A_cols[k] = A_ci[k];
        }

    matrixCOO coo;
    memset(&coo, 0, sizeof(matrixCOO));
    build_matrix_coo(&coo, dim_vel, nnz_A, A_rows, A_cols, A_v);

    EHYBParams params = calculateEHYBParams(&gpuCfg, dim_vel);
    coo.nParts          = params.nParts;
    coo.vectorCacheSize = params.vectorCacheSize;
    coo.kernelPerPart   = params.kernelPerPart;

    printf("  Running matrixReorder (mt-metis)...\n");
    matrixReorder(&coo);
    if (!coo.origFlatIdx) { fprintf(stderr, "ERROR: origFlatIdx not set!\n"); return 1; }

    int* csr_to_ehyb_map = (int*)malloc(nnz_A * sizeof(int));
    for (int i = 0; i < nnz_A; i++) csr_to_ehyb_map[i] = -1;

    matrixEHYB ehyb_h;
    memset(&ehyb_h, 0, sizeof(matrixEHYB));
    int sizeBlockELL, sizeER;
    COO2EHYBWithMap(&coo, &ehyb_h, csr_to_ehyb_map, &sizeBlockELL, &sizeER);
    printf("  EHYB: sizeBlockELL=%d, sizeER=%d\n", sizeBlockELL, sizeER);

    // =================================================================
    // BUILD SCATTER_MAP_EHYB (from elem_dof_map + A sparsity + EHYB map)
    // =================================================================
    printf("  Building scatter_map_ehyb...\n");

    // is_ess flag for each velocity DOF
    std::vector<char> is_ess(dim_vel, 0);
    for (int d2 : vel_ess) if (d2 >= 0 && d2 < dim_vel) is_ess[d2] = 1;

    // flat_to_row: which row owns each CSR flat index
    std::vector<int> flat_to_row(nnz_A);
    for (int i = 0; i < dim_vel; i++)
        for (int k = A_rp[i]; k < A_rp[i+1]; k++) flat_to_row[k] = i;

    // Build CSR lookup: (row,col) -> flat CSR index
    // Use sorted column search within each row
    // For each element, for each (ci,i,cj,j), find CSR flat index of (gi, gj)
    // NENTRY = 900 = 30*30 (all (ci,i) x (cj,j) pairs per element)
    // Layout: scat[e*NENTRY + (ci*ND+i)*NDOF + (cj*ND+j)]
    // where NDOF=30, ND=10
    const int ND_loc = 10, NDIM_loc = 3, NDOF_loc = 30;
    const int NENTRY_loc = NDOF_loc * NDOF_loc;  // 900
    long long total_smap = (long long)ne * NENTRY_loc;
    std::vector<int> scat_ehyb(total_smap, -1);

    // Build (row -> sorted col list) for binary search in CSR
    // For efficiency, use a hash of A_rp/A_ci for O(log nnz_per_row) lookup
    for (int e = 0; e < ne; e++) {
        for (int ci = 0; ci < NDIM_loc; ci++) {
            for (int i2 = 0; i2 < ND_loc; i2++) {
                int gi = dof_map[e*NDOF_loc + ci*ND_loc + i2];
                for (int cj = 0; cj < NDIM_loc; cj++) {
                    for (int j = 0; j < ND_loc; j++) {
                        int gj = dof_map[e*NDOF_loc + cj*ND_loc + j];
                        long long smap_idx = (long long)e*NENTRY_loc
                                           + (ci*ND_loc+i2)*NDOF_loc
                                           + (cj*ND_loc+j);

                        // Skip if either DOF is essential
                        if (is_ess[gi] || is_ess[gj]) {
                            scat_ehyb[smap_idx] = -1;
                            continue;
                        }

                        // Binary search in row gi for column gj
                        int lo = A_rp[gi], hi = A_rp[gi+1];
                        int csr_flat = -1;
                        while (lo < hi) {
                            int mid = (lo + hi) / 2;
                            if (A_ci[mid] == gj)      { csr_flat = mid; break; }
                            else if (A_ci[mid] < gj)   lo = mid + 1;
                            else                        hi = mid;
                        }

                        if (csr_flat < 0) {
                            scat_ehyb[smap_idx] = -1;
                        } else {
                            scat_ehyb[smap_idx] = csr_to_ehyb_map[csr_flat];
                        }
                    }
                }
            }
        }
    }
    printf("  scatter_map_ehyb: %d x %d = %lld entries.\n", ne, NENTRY_loc, total_smap);

    // =================================================================
    // BUILD DIAG_EHYB_MAP and ESS_DIAG_POSITIONS
    // =================================================================
    std::vector<int> csr_diag_idx(dim_vel, -1);
    for (int i = 0; i < dim_vel; i++)
        for (int k = A_rp[i]; k < A_rp[i+1]; k++)
            if (A_ci[k] == i) { csr_diag_idx[i] = k; break; }

    std::vector<int> diag_ehyb_map(dim_vel, -1);
    for (int i = 0; i < dim_vel; i++) {
        int j = coo.reorderList[i];
        int csr_k = csr_diag_idx[i];
        if (csr_k >= 0) diag_ehyb_map[j] = csr_to_ehyb_map[csr_k];
    }

    std::vector<int> ess_diag_positions(vel_ess.size(), -1);
    for (size_t k = 0; k < vel_ess.size(); k++) {
        int orig_i = vel_ess[k];
        if (orig_i >= 0 && orig_i < dim_vel) {
            int j = coo.reorderList[orig_i];
            ess_diag_positions[k] = diag_ehyb_map[j];
        }
    }

    // =================================================================
    // BUILD BC COLUMN ZERO-LISTS
    // =================================================================
    std::vector<int> bc_col_ell_pos, bc_col_er_pos;
    for (int i = 0; i < dim_vel; i++) {
        if (is_ess[i]) continue;
        for (int k = A_rp[i]; k < A_rp[i+1]; k++) {
            if (is_ess[A_ci[k]]) {
                int m = csr_to_ehyb_map[k];
                if (m >= 0)       bc_col_ell_pos.push_back(m);
                else if (m <= -2) bc_col_er_pos.push_back(-(m+2));
            }
        }
    }

    // EHYB-reordered BC vectors
    std::vector<double> u_bc_full(dim_vel, 0.0);
    for (size_t i = 0; i < vel_ess.size(); i++)
        u_bc_full[vel_ess[i]] = bc_vel[i];
    std::vector<double> u_bc_reord(dim_vel, 0.0);
    for (int i = 0; i < dim_vel; i++)
        u_bc_reord[coo.reorderList[i]] = u_bc_full[i];

    std::vector<int> vel_ess_reord(vel_ess.size());
    for (size_t i = 0; i < vel_ess.size(); i++)
        vel_ess_reord[i] = coo.reorderList[vel_ess[i]];

    // Scatter initial A values into EHYB
    std::vector<double> A_ell_h(sizeBlockELL, 0.0), A_er_h(sizeER, 0.0);
    for (int k = 0; k < nnz_A; k++) {
        int m = csr_to_ehyb_map[k];
        if (m >= 0)       A_ell_h[m] = A_v[k];
        else if (m <= -2) A_er_h[-(m+2)] = A_v[k];
    }
    memcpy(ehyb_h.valBlockELL, A_ell_h.data(), sizeBlockELL * sizeof(double));
    memcpy(ehyb_h.valER,       A_er_h.data(),  sizeER * sizeof(double));

    // Upload EHYB to GPU
    matrixEHYB ehyb_d;
    memset(&ehyb_d, 0, sizeof(matrixEHYB));
    upload_ehyb_to_device(&ehyb_h, &ehyb_d, sizeBlockELL, sizeER);
    printf("  EHYB uploaded to GPU.\n");

    // =================================================================
    // UPLOAD CSR MATRICES (B, Bt) and COMPUTE S_p^{-1}
    // =================================================================
    printf("\n=== GPU Setup ===\n");

    // Upload B and Bt
    CsrMat B_mat, Bt_mat;
    {
        // Extract B from MFEM
        int B_n = B_sp.Height(), B_m = B_sp.Width(), B_nnz = B_sp.NumNonZeroElems();
        std::vector<int> B_rp(B_n+1), B_ci(B_nnz);
        std::vector<double> B_v(B_nnz);
        int* rp_ptr = B_sp.GetI(); int* ci_ptr = B_sp.GetJ(); double* v_ptr = B_sp.GetData();
        for (int i = 0; i <= B_n; i++) B_rp[i] = rp_ptr[i];
        for (int k = 0; k < B_nnz; k++) { B_ci[k] = ci_ptr[k]; B_v[k] = v_ptr[k]; }
        upload_csr(&B_mat, B_n, B_m, B_nnz, B_rp, B_ci, B_v);
        prep_spmv(sp_handle, &B_mat);

        // Extract Bt from MFEM
        int Bt_n = Bt_sp->Height(), Bt_m = Bt_sp->Width(), Bt_nnz = Bt_sp->NumNonZeroElems();
        std::vector<int> Bt_rp(Bt_n+1), Bt_ci(Bt_nnz);
        std::vector<double> Bt_v(Bt_nnz);
        rp_ptr = Bt_sp->GetI(); ci_ptr = Bt_sp->GetJ(); v_ptr = Bt_sp->GetData();
        for (int i = 0; i <= Bt_n; i++) Bt_rp[i] = rp_ptr[i];
        for (int k = 0; k < Bt_nnz; k++) { Bt_ci[k] = ci_ptr[k]; Bt_v[k] = v_ptr[k]; }
        upload_csr(&Bt_mat, Bt_n, Bt_m, Bt_nnz, Bt_rp, Bt_ci, Bt_v);
        prep_spmv(sp_handle, &Bt_mat);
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

    // =================================================================
    // UPLOAD KERNEL DATA AND ALLOCATE ALL DEVICE BUFFERS
    // =================================================================
    double *elem_jac_d, *nu_eff_d, *M_diag_d, *h_e_d;
    int    *dof_map_d, *scat_ehyb_d, *diag_map_d, *reorderList_d;
    int    *vel_ess_d; double* bc_vel_d;
    int    *ess_diag_pos_d;
    int    *bc_col_ell_d = nullptr, *bc_col_er_d = nullptr;
    double *u_bc_reord_d, *bc_corr_reord_d;
    int    *vel_ess_reord_d;

    CHECK_CUDA(cudaMalloc(&elem_jac_d,    ne*10*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&nu_eff_d,      ne*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&h_e_d,         ne*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&M_diag_d,      dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dof_map_d,     (long long)ne*30*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&scat_ehyb_d,   scat_ehyb.size()*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&diag_map_d,    dim_vel*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&reorderList_d, dim_vel*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&vel_ess_d,     vel_ess.size()*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&bc_vel_d,      bc_vel.size()*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&ess_diag_pos_d,ess_diag_positions.size()*sizeof(int)));

    // Initialize nu_eff = nu_lam
    std::vector<double> nu_eff_init(ne, nu_lam);
    CHECK_CUDA(cudaMemcpy(elem_jac_d,    elem_jac.data(),          ne*10*sizeof(double),          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(nu_eff_d,      nu_eff_init.data(),        ne*sizeof(double),             cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(M_diag_d,      M_diag_h.data(),          dim_vel*sizeof(double),        cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dof_map_d,     dof_map.data(),            (long long)ne*30*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scat_ehyb_d,   scat_ehyb.data(),         scat_ehyb.size()*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(diag_map_d,    diag_ehyb_map.data(),     dim_vel*sizeof(int),           cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(reorderList_d, coo.reorderList,          dim_vel*sizeof(int),           cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(vel_ess_d,     vel_ess.data(),           vel_ess.size()*sizeof(int),    cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(bc_vel_d,      bc_vel.data(),            bc_vel.size()*sizeof(double),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ess_diag_pos_d,ess_diag_positions.data(),ess_diag_positions.size()*sizeof(int), cudaMemcpyHostToDevice));

    int n_bc_col_ell = (int)bc_col_ell_pos.size(), n_bc_col_er = (int)bc_col_er_pos.size();
    if (n_bc_col_ell > 0) {
        CHECK_CUDA(cudaMalloc(&bc_col_ell_d, n_bc_col_ell*sizeof(int)));
        CHECK_CUDA(cudaMemcpy(bc_col_ell_d, bc_col_ell_pos.data(), n_bc_col_ell*sizeof(int), cudaMemcpyHostToDevice));
    }
    if (n_bc_col_er > 0) {
        CHECK_CUDA(cudaMalloc(&bc_col_er_d, n_bc_col_er*sizeof(int)));
        CHECK_CUDA(cudaMemcpy(bc_col_er_d, bc_col_er_pos.data(), n_bc_col_er*sizeof(int), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&u_bc_reord_d,    dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&bc_corr_reord_d, dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&vel_ess_reord_d, vel_ess.size()*sizeof(int)));
    CHECK_CUDA(cudaMemcpy(u_bc_reord_d,    u_bc_reord.data(),    dim_vel*sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(vel_ess_reord_d, vel_ess_reord.data(), vel_ess.size()*sizeof(int), cudaMemcpyHostToDevice));

    { int blks=(ne+255)/256;
      compute_h_e_kernel<<<blks,256>>>(h_e_d, elem_jac_d, ne); }
    printf("  Kernel data uploaded, h_e computed.\n");

    // Allocate per-step solver buffers
    double *u_n_d, *u_np1_d, *u_star_d;
    double *rhs_H_d, *rhs_H_reord_d, *x_vel_d;
    double *C_ell_d, *C_er_d, *HS_ell_d, *HS_er_d;
    double *inv_diag_d;
    double *rhs_p_d, *phi_d, *Bt_phi_d;

    CHECK_CUDA(cudaMalloc(&u_n_d,        dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&u_np1_d,      dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&u_star_d,     dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rhs_H_d,      dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rhs_H_reord_d,dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&x_vel_d,      dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&C_ell_d,      sizeBlockELL*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&C_er_d,       sizeER*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&HS_ell_d,     sizeBlockELL*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&HS_er_d,      sizeER*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&inv_diag_d,   dim_vel*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rhs_p_d,      dim_pres*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&phi_d,        dim_pres*sizeof(double)));
    CHECK_CUDA(cudaMalloc(&Bt_phi_d,     dim_vel*sizeof(double)));

    // Initialize u_n: zero interior, BCs applied
    CHECK_CUDA(cudaMemcpy(u_n_d, u_n_h.data(), dim_vel*sizeof(double), cudaMemcpyHostToDevice));
    printf("  All device buffers allocated.\n");

    // Pre-compute initial inv_diag
    { int tpb=256, blks=(dim_vel+tpb-1)/tpb;
      extract_inv_diag_ehyb_kernel<<<blks,tpb>>>(inv_diag_d,
          ehyb_d.valBlockELL, ehyb_d.valER, diag_map_d, dim_vel); }

    // Pressure BC (zero)
    int* pres_ess_d = nullptr; double* pres_bc_d = nullptr;
    if (!pres_ess.empty()) {
        std::vector<double> zeros_pres(pres_ess.size(), 0.0);
        CHECK_CUDA(cudaMalloc(&pres_ess_d, pres_ess.size()*sizeof(int)));
        CHECK_CUDA(cudaMalloc(&pres_bc_d,  pres_ess.size()*sizeof(double)));
        CHECK_CUDA(cudaMemcpy(pres_ess_d, pres_ess.data(),    pres_ess.size()*sizeof(int),    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(pres_bc_d,  zeros_pres.data(),  pres_ess.size()*sizeof(double), cudaMemcpyHostToDevice));
    }

    // BiCGSTAB workspace
    BiCGSTABWorkspace bicg_ws;
    bicg_ws.init(dim_vel);
    printf("  BiCGSTAB workspace initialized (%d x 8 vectors).\n\n", dim_vel);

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
    // TIME-STEPPING LOOP — IDENTICAL TO PHASE4_2
    // =================================================================
    printf("=== Time Integration (%d steps, dt=%.2e) ===\n", n_steps, dt);
    printf("  Assembly every %d steps, BiCGSTAB: tol=%.1e, max_iter=%d, cf=%d\n\n",
           k_assemble, bicg_tol, bicg_max_iter, conv_freq);

    double inv_dt = 1.0 / dt;
    int tpb = 256;

    cudaEvent_t sim_start, sim_stop;
    cudaEvent_t ev_asm_s, ev_asm_e, ev_bicg_s, ev_bicg_e;
    cudaEvent_t ev_pres_s, ev_pres_e, ev_proj_s, ev_proj_e;
    cudaEventCreate(&sim_start); cudaEventCreate(&sim_stop);
    cudaEventCreate(&ev_asm_s);  cudaEventCreate(&ev_asm_e);
    cudaEventCreate(&ev_bicg_s); cudaEventCreate(&ev_bicg_e);
    cudaEventCreate(&ev_pres_s); cudaEventCreate(&ev_pres_e);
    cudaEventCreate(&ev_proj_s); cudaEventCreate(&ev_proj_e);

    float asm_total_ms = 0, bicg_total_ms = 0;
    float pres_total_ms = 0, proj_total_ms = 0;
    int   total_bicg_iters = 0;
    int   n_assemblies = 0;

    cudaDeviceSynchronize();
    cudaEventRecord(sim_start);

    for (int step = 1; step <= n_steps; step++) {

        // ── ASSEMBLY (every k_assemble steps) ──────────────────────────
        if (step == 1 || (step % k_assemble == 0)) {
            cudaEventRecord(ev_asm_s);
            n_assemblies++;

            launch_smagorinsky(nu_eff_d, u_n_d, elem_jac_d, dof_map_d, h_e_d, Cs, nu_lam, ne);

            CHECK_CUDA(cudaMemsetAsync(C_ell_d,  0, sizeBlockELL*sizeof(double)));
            CHECK_CUDA(cudaMemsetAsync(C_er_d,   0, sizeER*sizeof(double)));
            CHECK_CUDA(cudaMemsetAsync(HS_ell_d, 0, sizeBlockELL*sizeof(double)));
            CHECK_CUDA(cudaMemsetAsync(HS_er_d,  0, sizeER*sizeof(double)));

            launch_assemble_C_ehyb(C_ell_d, C_er_d,
                u_n_d, elem_jac_d, dof_map_d, scat_ehyb_d, ne);

            launch_assemble_HS_ehyb(HS_ell_d, HS_er_d, nu_eff_d, elem_jac_d,
                dof_map_d, scat_ehyb_d, u_n_d, inv_dt, dt, cd_scale, ne);

            launch_add_hc(ehyb_d.valBlockELL, HS_ell_d, C_ell_d, sizeBlockELL);
            launch_add_hc(ehyb_d.valER,       HS_er_d,  C_er_d,  sizeER);

            if (!vel_ess.empty()) {
                int n_ess = (int)vel_ess.size();
                int blks  = (n_ess + tpb-1) / tpb;
                set_ess_diag_kernel<<<blks,tpb>>>(ehyb_d.valBlockELL, ehyb_d.valER,
                    ess_diag_pos_d, n_ess);
            }

            { int blks = (dim_vel+tpb-1)/tpb;
              extract_inv_diag_ehyb_kernel<<<blks,tpb>>>(inv_diag_d,
                  ehyb_d.valBlockELL, ehyb_d.valER, diag_map_d, dim_vel); }

            cudaEventRecord(ev_asm_e);
        }

        // ── RHS CONSTRUCTION ───────────────────────────────────────────
        if (!vel_ess.empty()) {
            int blks = ((int)vel_ess.size()+tpb-1)/tpb;
            zero_bc_kernel<<<blks,tpb>>>(u_n_d, vel_ess_d, (int)vel_ess.size());
        }
        CHECK_CUDA(cudaMemsetAsync(rhs_H_d, 0, dim_vel*sizeof(double)));
        { int blks = (ne*ND + tpb-1)/tpb;
          build_rhs_consistent_kernel<<<blks,tpb>>>(rhs_H_d, u_n_d, elem_jac_d, dof_map_d, inv_dt, ne); }
        if (!vel_ess.empty()) {
            int blks = ((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_kernel<<<blks,tpb>>>(u_n_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
            apply_bc_kernel<<<blks,tpb>>>(rhs_H_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }
        { int blks = (dim_vel+tpb-1)/tpb;
          vector_reorder_kernel<<<blks,tpb>>>(rhs_H_reord_d, rhs_H_d, reorderList_d, dim_vel); }

        // ── MOMENTUM SOLVE (BiCGSTAB) ───────────────────────────────────
        cudaEventRecord(ev_bicg_s);
        int iters = bicg_ws.solve(bl_handle, &ehyb_d, inv_diag_d,
                                   rhs_H_reord_d, x_vel_d,
                                   bicg_tol, bicg_max_iter, conv_freq, sizeER);
        total_bicg_iters += iters;
        cudaEventRecord(ev_bicg_e);

        { int blks = (dim_vel+tpb-1)/tpb;
          vector_recover_kernel<<<blks,tpb>>>(u_star_d, x_vel_d, reorderList_d, dim_vel); }
        if (!vel_ess.empty()) {
            int blks = ((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_kernel<<<blks,tpb>>>(u_star_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }

        // ── PRESSURE SOLVE (Jacobi-PCG) ─────────────────────────────────
        cudaEventRecord(ev_pres_s);
        { double inv_dt_ = inv_dt, zero = 0.0;
          spmv_csr(sp_handle, &B_mat, inv_dt_, u_star_d, zero, rhs_p_d); }
        if (pres_ess_d) {
            int blks = ((int)pres_ess.size()+tpb-1)/tpb;
            apply_bc_kernel<<<blks,tpb>>>(rhs_p_d, pres_ess_d, pres_bc_d, (int)pres_ess.size());
        }
        int cg_iters = sp_cg.solve(sp_handle, bl_handle, rhs_p_d, phi_d, 1e-8, 500, 20);
        cudaEventRecord(ev_pres_e);

        // ── PROJECTION ──────────────────────────────────────────────────
        cudaEventRecord(ev_proj_s);
        spmv_csr(sp_handle, &Bt_mat, 1.0, phi_d, 0.0, Bt_phi_d);
        { int blks = (dim_vel+tpb-1)/tpb;
          project_kernel<<<blks,tpb>>>(u_np1_d, u_star_d, Bt_phi_d, M_diag_d, dt, dim_vel); }
        if (!vel_ess.empty()) {
            int blks = ((int)vel_ess.size()+tpb-1)/tpb;
            apply_bc_kernel<<<blks,tpb>>>(u_np1_d, vel_ess_d, bc_vel_d, (int)vel_ess.size());
        }
        cudaEventRecord(ev_proj_e);

        // Swap u_n <- u_np1
        { double* tmp = u_n_d; u_n_d = u_np1_d; u_np1_d = tmp; }

        // Timing
        float asm_ms = 0.0f, bicg_ms, pres_ms, proj_ms;
        cudaEventSynchronize(ev_proj_e);
        cudaEventElapsedTime(&bicg_ms, ev_bicg_s, ev_bicg_e);
        cudaEventElapsedTime(&pres_ms, ev_pres_s, ev_pres_e);
        cudaEventElapsedTime(&proj_ms, ev_proj_s, ev_proj_e);
        bicg_total_ms += bicg_ms; pres_total_ms += pres_ms; proj_total_ms += proj_ms;
        if (step == 1 || (step % k_assemble == 0)) {
            cudaEventElapsedTime(&asm_ms, ev_asm_s, ev_asm_e);
            asm_total_ms += asm_ms;
        }

        // Progress print
        if (step <= 5 || step % print_freq == 0 || step == n_steps) {
            std::vector<double> u_tmp(dim_vel);
            cudaMemcpy(u_tmp.data(), u_n_d, dim_vel*sizeof(double), cudaMemcpyDeviceToHost);
            double u_max = 0.0;
            for (double vv : u_tmp) if (fabs(vv) > u_max) u_max = fabs(vv);
            printf("  step %4d/%d  t=%.4fs  BiCGSTAB:%3d iters  SpCG:%3d iters"
                   "  asm:%.2fms  bicg:%.2fms  pres:%.2fms  proj:%.2fms  |u|_max=%.4f\n",
                   step, n_steps, step*dt, iters, cg_iters, asm_ms, bicg_ms, pres_ms, proj_ms, u_max);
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

    cudaEventRecord(sim_stop);
    cudaEventSynchronize(sim_stop);

    float sim_total_ms;
    cudaEventElapsedTime(&sim_total_ms, sim_start, sim_stop);

    // =================================================================
    // SUMMARY
    // =================================================================
    printf("\n=================================================================\n");
    printf("SIMULATION COMPLETE\n");
    printf("  cuSPARSE config: %s, preprocess total %.3f ms\n",
           r3_alg().name, r3_preprocess_total_ms());
    printf("=================================================================\n");
    printf("  Steps: %d, dt=%.2e, t_end=%.3f s\n", n_steps, dt, n_steps*dt);
    printf("  Assembly calls: %d (every %d steps)\n", n_assemblies, k_assemble);
    printf("  Total BiCGSTAB iters: %d (avg %.1f/step)\n",
           total_bicg_iters, (double)total_bicg_iters/n_steps);
    printf("  GPU simulation time: %.2f ms = %.2f s\n", sim_total_ms, sim_total_ms/1000.0);
    printf("  Per-step: %.3f ms (%.1f steps/s)\n",
           sim_total_ms/n_steps, 1000.0*n_steps/sim_total_ms);
    printf("\n--- Time Breakdown ---\n");
    printf("  Assembly:   %8.1f ms total  (%d calls)\n", asm_total_ms, n_assemblies);
    printf("  BiCGSTAB:   %8.1f ms total\n", bicg_total_ms);
    printf("  Pressure:   %8.1f ms total\n", pres_total_ms);
    printf("  Projection: %8.1f ms total\n", proj_total_ms);
    printf("=================================================================\n");

    {
        std::vector<double> u_final(dim_vel);
        cudaMemcpy(u_final.data(), u_n_d, dim_vel*sizeof(double), cudaMemcpyDeviceToHost);
        double u_max = 0.0;
        for (double vv : u_final) if (fabs(vv) > u_max) u_max = fabs(vv);
        printf("  Final |u|_max = %.4f m/s\n", u_max);
    }

    // =================================================================
    // Cleanup
    // =================================================================
    delete pv_dc;
    bicg_ws.free_workspace();
    cudaFree(elem_jac_d); cudaFree(nu_eff_d); cudaFree(M_diag_d); cudaFree(h_e_d);
    cudaFree(dof_map_d); cudaFree(scat_ehyb_d); cudaFree(diag_map_d); cudaFree(reorderList_d);
    cudaFree(vel_ess_d); cudaFree(bc_vel_d); cudaFree(ess_diag_pos_d);
    if (bc_col_ell_d) cudaFree(bc_col_ell_d);
    if (bc_col_er_d)  cudaFree(bc_col_er_d);
    cudaFree(u_bc_reord_d); cudaFree(bc_corr_reord_d); cudaFree(vel_ess_reord_d);
    cudaFree(u_n_d); cudaFree(u_np1_d); cudaFree(u_star_d);
    cudaFree(rhs_H_d); cudaFree(rhs_H_reord_d); cudaFree(x_vel_d);
    cudaFree(C_ell_d); cudaFree(C_er_d); cudaFree(HS_ell_d); cudaFree(HS_er_d);
    cudaFree(inv_diag_d);
    cudaFree(rhs_p_d); cudaFree(phi_d); cudaFree(Bt_phi_d);
    sp_cg.free_all();
    if (pres_ess_d) { cudaFree(pres_ess_d); cudaFree(pres_bc_d); }
    cudaFree(ehyb_d.warpIdxER_d); cudaFree(ehyb_d.outER);
    cudaFree(ehyb_d.biasVecBlockELL); cudaFree(ehyb_d.widthVecBlockELL);
    cudaFree(ehyb_d.partBoundary); cudaFree(ehyb_d.valBlockELL); cudaFree(ehyb_d.colBlockELL);
    cudaFree(ehyb_d.rowVecER); cudaFree(ehyb_d.biasVecER); cudaFree(ehyb_d.widthVecER);
    cudaFree(ehyb_d.colER); cudaFree(ehyb_d.valER);
    cusparseDestroyDnVec(B_mat.vx_desc);  cusparseDestroyDnVec(B_mat.vy_desc);
    cudaFree(B_mat.vx_buf); cudaFree(B_mat.vy_buf); if(B_mat.spmv_buf) cudaFree(B_mat.spmv_buf);
    cusparseDestroySpMat(B_mat.sp); cudaFree(B_mat.d_rp); cudaFree(B_mat.d_ci); cudaFree(B_mat.d_v);
    cusparseDestroyDnVec(Bt_mat.vx_desc); cusparseDestroyDnVec(Bt_mat.vy_desc);
    cudaFree(Bt_mat.vx_buf); cudaFree(Bt_mat.vy_buf); if(Bt_mat.spmv_buf) cudaFree(Bt_mat.spmv_buf);
    cusparseDestroySpMat(Bt_mat.sp); cudaFree(Bt_mat.d_rp); cudaFree(Bt_mat.d_ci); cudaFree(Bt_mat.d_v);
    free(ehyb_h.widthVecBlockELL); free(ehyb_h.biasVecBlockELL);
    free(ehyb_h.colBlockELL); free(ehyb_h.valBlockELL);
    free(ehyb_h.rowVecER); free(ehyb_h.biasVecER); free(ehyb_h.widthVecER);
    free(ehyb_h.colER); free(ehyb_h.valER);
    free(csr_to_ehyb_map); free(coo.origFlatIdx);
    free(coo.I); free(coo.J); free(coo.V); free(coo.diag);
    free(coo.numInRow); free(coo.numInRow2); free(coo.rowIdx);
    free(coo.partBoundary); free(coo.reorderList);
    cusparseDestroy(sp_handle); cublasDestroy(bl_handle);
    delete Bt_sp; delete Sp_sp;

    cudaEventDestroy(sim_start); cudaEventDestroy(sim_stop);
    cudaEventDestroy(ev_asm_s); cudaEventDestroy(ev_asm_e);
    cudaEventDestroy(ev_bicg_s); cudaEventDestroy(ev_bicg_e);
    cudaEventDestroy(ev_pres_s); cudaEventDestroy(ev_pres_e);
    cudaEventDestroy(ev_proj_s); cudaEventDestroy(ev_proj_e);

    printf("\n=== Done ===\n");
    return 0;
}
