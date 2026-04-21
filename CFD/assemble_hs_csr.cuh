// assemble_hs_csr.cuh — GPU H+SUPG+crosswind assembly directly into CSR format.
//
// Identical physics to assemble_hs_ehyb.cuh but scatters into a single CSR
// values array (no EHYB reordering). Uses the same constant memory (d_M_ref,
// d_K_ref, d_N_quad, d_dNdxi_quad, d_wq, d_NQ) as assemble_hs_ehyb.cuh.
//
// scat_map_csr[e*NENTRY + flat]: CSR flat index for element e's (i,j) entry.
//   >= 0: valid entry; atomicAdd to A_csr_val[scat_map_csr[...]]
//   == -1: skip (BC-masked or not in sparsity)
//
// Prerequisites: upload_HS_ref() must have been called.

#pragma once
#include <cuda_runtime.h>

#ifndef ASSEMBLE_C_DEFS
#define ASSEMBLE_C_DEFS
#define ND    10
#define NDIM  3
#define NDOF  30
#define NENTRY 900
#define WARPS_PER_BLOCK 4
#endif

#define NQ_MAX_CSR 16

// Reuse constant memory from assemble_hs_ehyb.cuh if included first;
// otherwise declare here. Guard with a flag.
#ifndef ASSEMBLE_HS_EHYB_CONSTS
#define ASSEMBLE_HS_EHYB_CONSTS
__constant__ double d_M_ref_csr[ND*ND];
__constant__ double d_K_ref_csr[ND*ND*9];
__constant__ double d_N_quad_csr[NQ_MAX_CSR*ND];
__constant__ double d_dNdxi_quad_csr[NQ_MAX_CSR*ND*NDIM];
__constant__ double d_wq_csr[NQ_MAX_CSR];
__constant__ int    d_NQ_csr;

static void upload_HS_ref_csr(
    const double* M_ref, const double* K_ref,
    const double* N_q, const double* dNdxi_q, const double* wq, int nq)
{
    if (nq > NQ_MAX_CSR) {
        fprintf(stderr, "ERROR: NQ=%d > NQ_MAX_CSR=%d\n", nq, NQ_MAX_CSR); exit(1);
    }
    cudaMemcpyToSymbol(d_M_ref_csr,      M_ref,   ND*ND*sizeof(double));
    cudaMemcpyToSymbol(d_K_ref_csr,      K_ref,   ND*ND*9*sizeof(double));
    cudaMemcpyToSymbol(d_N_quad_csr,     N_q,     nq*ND*sizeof(double));
    cudaMemcpyToSymbol(d_dNdxi_quad_csr, dNdxi_q, nq*ND*NDIM*sizeof(double));
    cudaMemcpyToSymbol(d_wq_csr,         wq,      nq*sizeof(double));
    cudaMemcpyToSymbol(d_NQ_csr,         &nq,     sizeof(int));
}
#endif

__global__ void assemble_HS_csr_kernel(
    double*       A_csr_val,
    const double* nu_eff,
    const double* elem_jac,
    const int*    dof_map,
    const int*    scat_map_csr,
    const double* u_n,
    double        inv_dt,
    double        dt,
    double        cd_scale,
    int           ne)
{
    __shared__ double sh_u    [WARPS_PER_BLOCK][NDOF];
    __shared__ double sh_dNp  [WARPS_PER_BLOCK][NQ_MAX_CSR * ND * NDIM];
    __shared__ double sh_uc   [WARPS_PER_BLOCK][NQ_MAX_CSR * NDIM];
    __shared__ double sh_wqtau[WARPS_PER_BLOCK][NQ_MAX_CSR];
    __shared__ double sh_wnc  [WARPS_PER_BLOCK][NQ_MAX_CSR];
    __shared__ double sh_Kp   [WARPS_PER_BLOCK][ND * ND];

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x % 32;
    int wib     = threadIdx.x / 32;
    if (warp_id >= ne) return;
    int e = warp_id;

    const double* jac = elem_jac + e * 10;
    double a00=jac[0],a01=jac[1],a02=jac[2];
    double a10=jac[3],a11=jac[4],a12=jac[5];
    double a20=jac[6],a21=jac[7],a22=jac[8];
    double det = a00*(a11*a22-a12*a21) - a01*(a10*a22-a12*a20) + a02*(a10*a21-a11*a20);
    double d = 1.0 / det;
    double Ji[9];
    Ji[0]= (a11*a22-a12*a21)*d; Ji[1]=-(a01*a22-a02*a21)*d; Ji[2]= (a01*a12-a02*a11)*d;
    Ji[3]=-(a10*a22-a12*a20)*d; Ji[4]= (a00*a22-a02*a20)*d; Ji[5]=-(a00*a12-a02*a10)*d;
    Ji[6]= (a10*a21-a11*a20)*d; Ji[7]=-(a00*a21-a01*a20)*d; Ji[8]= (a00*a11-a01*a10)*d;
    double detJ = jac[9];
    double nu_e = nu_eff[e];
    double h_e  = cbrt(detJ);  // match CPU: h = pow(T.Weight(), 1/3), T.Weight() = |detJ|

    double G[NDIM][NDIM];
    for (int m = 0; m < NDIM; m++)
        for (int n = 0; n < NDIM; n++) {
            double s = 0.0;
            for (int p = 0; p < NDIM; p++) s += Ji[p*NDIM+m] * Ji[p*NDIM+n];
            G[m][n] = s;
        }

    const int* dofs = dof_map + (long long)e * NDOF;
    if (lane < NDOF) sh_u[wib][lane] = u_n[dofs[lane]];
    __syncwarp(0xFFFFFFFF);

    int nq = d_NQ_csr;
    for (int idx = lane; idx < nq * ND * NDIM; idx += 32) {
        int q = idx / (ND * NDIM);
        int k = (idx / NDIM) % ND;
        int n = idx % NDIM;
        double v = 0.0;
        for (int p = 0; p < NDIM; p++)
            v += d_dNdxi_quad_csr[q*ND*NDIM + k*NDIM + p] * Ji[p*NDIM + n];
        sh_dNp[wib][idx] = v;
    }

    if (lane < nq) {
        int q = lane;
        double uc[NDIM] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ND; k++) {
            double Nqk = d_N_quad_csr[q*ND + k];
            for (int n = 0; n < NDIM; n++)
                uc[n] += Nqk * sh_u[wib][n*ND + k];
        }
        double umag2 = uc[0]*uc[0] + uc[1]*uc[1] + uc[2]*uc[2];
        double inv_tau2 = 4.0/(dt*dt) + 4.0*umag2/(h_e*h_e);
        double tau = rsqrt(inv_tau2 + 1e-30);
        double wq_val = d_wq_csr[q];
        sh_wqtau[wib][q] = wq_val * tau;
        sh_wnc  [wib][q] = wq_val * cd_scale * h_e * sqrt(umag2);
        sh_uc   [wib][q*NDIM+0] = uc[0];
        sh_uc   [wib][q*NDIM+1] = uc[1];
        sh_uc   [wib][q*NDIM+2] = uc[2];
    }

    // K_phys[s] = sum_{m,n} G[m,n]*K_ref[(i*ND+j)*9+m*3+n]
    for (int s = lane; s < ND*ND; s += 32) {
        double kp = 0.0;
        const double* kr = d_K_ref_csr + s * 9;
        for (int m = 0; m < NDIM; m++)
            for (int n = 0; n < NDIM; n++)
                kp += G[m][n] * kr[m*NDIM + n];
        sh_Kp[wib][s] = kp;
    }
    __syncwarp(0xFFFFFFFF);

    const int* smap = scat_map_csr + (long long)e * NENTRY;

    for (int ci = 0; ci < NDIM; ci++) {
        for (int s = lane; s < ND*ND; s += 32) {
            int i = s / ND, j = s % ND;
            int flat_smap = (ci*ND + i)*NDOF + (ci*ND + j);

            double val = inv_dt * detJ * d_M_ref_csr[i * ND + j];
            val += nu_e * detJ * sh_Kp[wib][s];

            double supg = 0.0;
            for (int q = 0; q < nq; q++) {
                int biq = q*ND*NDIM + i*NDIM;
                int bjq = q*ND*NDIM + j*NDIM;
                int buq = q*NDIM;
                double udgi = 0.0, udgj = 0.0, KK = 0.0;
                for (int n = 0; n < NDIM; n++) {
                    double dNi = sh_dNp[wib][biq + n];
                    double dNj = sh_dNp[wib][bjq + n];
                    udgi += sh_uc[wib][buq + n] * dNi;
                    udgj += sh_uc[wib][buq + n] * dNj;
                    KK   += dNi * dNj;
                }
                supg += sh_wqtau[wib][q] * udgi * udgj + sh_wnc[wib][q] * KK;
            }
            val += supg * detJ;

            int csr_idx = smap[flat_smap];
            if (csr_idx >= 0)
                atomicAdd(&A_csr_val[csr_idx], val);
        }
    }
}

static void launch_assemble_HS_csr(
    double* A_csr_val,
    const double* nu_eff_d, const double* elem_jac_d, const int* dof_map_d,
    const int* smap_csr_d, const double* u_n_d,
    double inv_dt, double dt, double cd_scale, int ne)
{
    int threads = WARPS_PER_BLOCK * 32;
    int blocks  = (ne + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    assemble_HS_csr_kernel<<<blocks, threads>>>(
        A_csr_val, nu_eff_d, elem_jac_d, dof_map_d,
        smap_csr_d, u_n_d, inv_dt, dt, cd_scale, ne);
}
