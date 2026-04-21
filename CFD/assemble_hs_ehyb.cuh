// assemble_hs_ehyb.cuh — GPU H+SUPG+crosswind assembly directly into EHYB format.
//
// H_e[ci,i;ci,j] = (1/dt)*|detJ|*M_ref[i,j] + nu_eff[e]*|detJ|*K_phys[i,j]
//                + sum_q d_wq[q]*tau_q*|detJ|*(u·∇N_i)_q*(u·∇N_j)_q          [SUPG]
//                + sum_q d_wq[q]*nu_cw_q*|detJ|*sum_n(dNi/dxn*dNj/dxn)_q     [crosswind]
// where tau_q = 1/sqrt(4/dt² + 4|u_q|²/h_e²),  nu_cw_q = cd_scale*h_e*|u_q|
//
// H and SUPG are block-diagonal (ci==cj only).
// scatter_map_ehyb built from A_oseen (full 900 entries); ci!=cj entries are skipped.
//
// Optimisation: two precomputation phases per element using shared memory:
//   Phase 1  – load u_elem[30] into sh_u                   (1 iter, 30 lanes active)
//   Phase 2a – compute sh_dNp[q,k,n]=dN_k/dx_n at q        (14 iters across 32 lanes)
//   Phase 2b – compute sh_uc, sh_wqtau, sh_wnc per quad pt (1 iter, NQ lanes active)
//   Phase 3  – main 900-entry loop using shared data         (28 iters, cheap inner q-loop)
//
// Shared memory per block: 4 warps × 590 doubles = 2360 doubles ≈ 19 KB
//
// Constant memory:
//   d_M_ref[ND*ND], d_K_ref[ND*ND*9]
//   d_N_quad[NQ_MAX*ND], d_dNdxi_quad[NQ_MAX*ND*NDIM], d_wq[NQ_MAX], d_NQ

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

#define NQ_MAX  16   // >= NQ from compute_H_ref (MFEM tet order-5 = 14 pts)

__constant__ double d_M_ref[ND*ND];
__constant__ double d_K_ref[ND*ND*9];
__constant__ double d_N_quad[NQ_MAX*ND];
__constant__ double d_dNdxi_quad[NQ_MAX*ND*NDIM];
__constant__ double d_wq[NQ_MAX];
__constant__ int    d_NQ;

static void upload_HS_ref(
    const double* M_ref, const double* K_ref,
    const double* N_q, const double* dNdxi_q, const double* wq, int nq)
{
    if (nq > NQ_MAX) {
        fprintf(stderr, "ERROR: NQ=%d > NQ_MAX=%d; increase NQ_MAX in assemble_hs_ehyb.cuh\n",
                nq, NQ_MAX);
        exit(1);
    }
    cudaMemcpyToSymbol(d_M_ref,      M_ref,   ND*ND*sizeof(double));
    cudaMemcpyToSymbol(d_K_ref,      K_ref,   ND*ND*9*sizeof(double));
    cudaMemcpyToSymbol(d_N_quad,     N_q,     nq*ND*sizeof(double));
    cudaMemcpyToSymbol(d_dNdxi_quad, dNdxi_q, nq*ND*NDIM*sizeof(double));
    cudaMemcpyToSymbol(d_wq,         wq,      nq*sizeof(double));
    cudaMemcpyToSymbol(d_NQ,         &nq,     sizeof(int));
}

// -----------------------------------------------------------------------
// Shared memory layout (one warp = one element)
//   sh_u    [WARPS_PER_BLOCK][NDOF]             – velocity DOFs
//   sh_dNp  [WARPS_PER_BLOCK][NQ_MAX*ND*NDIM]   – physical gradients dN_k/dx_n at q
//   sh_uc   [WARPS_PER_BLOCK][NQ_MAX*NDIM]       – u at quad points
//   sh_wqtau[WARPS_PER_BLOCK][NQ_MAX]            – wq * tau
//   sh_wnc  [WARPS_PER_BLOCK][NQ_MAX]            – wq * nu_cw
// -----------------------------------------------------------------------
__global__ void assemble_HS_ehyb_kernel(
    double*       HS_ell,
    double*       HS_er,
    const double* nu_eff,
    const double* elem_jac,
    const int*    dof_map,
    const int*    scat_map_ehyb,
    const double* u_n,
    double        inv_dt,
    double        dt,
    double        cd_scale,
    int           ne)
{
    // Shared memory
    __shared__ double sh_u    [WARPS_PER_BLOCK][NDOF];
    __shared__ double sh_dNp  [WARPS_PER_BLOCK][NQ_MAX * ND * NDIM];  // [q*ND*NDIM + k*NDIM + n]
    __shared__ double sh_uc   [WARPS_PER_BLOCK][NQ_MAX * NDIM];       // [q*NDIM + n]
    __shared__ double sh_wqtau[WARPS_PER_BLOCK][NQ_MAX];
    __shared__ double sh_wnc  [WARPS_PER_BLOCK][NQ_MAX];
    __shared__ double sh_Kp   [WARPS_PER_BLOCK][ND * ND];             // K_phys[i*ND+j] precomputed

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x % 32;
    int wib     = threadIdx.x / 32;   // warp index within block
    if (warp_id >= ne) return;
    int e = warp_id;

    // ---- Load Jacobian, compute Ji, detJ ----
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

    // ---- Gram matrix G[m][n] = sum_p Ji[p,m]*Ji[p,n] ----
    double G[NDIM][NDIM];
    for (int m = 0; m < NDIM; m++)
        for (int n = 0; n < NDIM; n++) {
            double s = 0.0;
            for (int p = 0; p < NDIM; p++) s += Ji[p*NDIM+m] * Ji[p*NDIM+n];
            G[m][n] = s;
        }

    // ====== Phase 1: load u_elem into shared memory ======
    const int* dofs = dof_map + (long long)e * NDOF;
    if (lane < NDOF)
        sh_u[wib][lane] = u_n[dofs[lane]];
    __syncwarp(0xFFFFFFFF);

    // ====== Phase 2a: precompute physical gradients sh_dNp ======
    // sh_dNp[wib][q*ND*NDIM + k*NDIM + n] = dN_k/dx_n at quad point q
    int nq = d_NQ;
    for (int idx = lane; idx < nq * ND * NDIM; idx += 32) {
        int q = idx / (ND * NDIM);
        int k = (idx / NDIM) % ND;
        int n = idx % NDIM;
        double v = 0.0;
        for (int p = 0; p < NDIM; p++)
            v += d_dNdxi_quad[q*ND*NDIM + k*NDIM + p] * Ji[p*NDIM + n];
        sh_dNp[wib][idx] = v;
    }

    // ====== Phase 2b: compute u_c, tau, nu_cw per quad point ======
    // lanes 0..nq-1 each handle one quad point
    if (lane < nq) {
        int q = lane;
        double uc[NDIM] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ND; k++) {
            double Nqk = d_N_quad[q*ND + k];
            for (int n = 0; n < NDIM; n++)
                uc[n] += Nqk * sh_u[wib][n*ND + k];
        }
        double umag2 = uc[0]*uc[0] + uc[1]*uc[1] + uc[2]*uc[2];
        double inv_tau2 = 4.0/(dt*dt) + 4.0*umag2/(h_e*h_e);
        double tau = rsqrt(inv_tau2 + 1e-30);
        double wq  = d_wq[q];
        sh_wqtau[wib][q] = wq * tau;
        sh_wnc  [wib][q] = wq * cd_scale * h_e * sqrt(umag2);
        sh_uc   [wib][q*NDIM+0] = uc[0];
        sh_uc   [wib][q*NDIM+1] = uc[1];
        sh_uc   [wib][q*NDIM+2] = uc[2];
    }
    // ====== Phase 2c: precompute K_phys[s] = sum_{m,n} G[m,n]*K_ref[(i*ND+j)*9+m*3+n] ======
    // Distributes ND*ND=100 entries across 32 lanes (4 iters). Avoids scattered
    // d_K_ref (constant memory) accesses in the hot Phase 3 loop.
    for (int s = lane; s < ND*ND; s += 32) {
        int i = s / ND, j = s % ND;
        double Kp = 0.0;
        for (int m = 0; m < NDIM; m++)
            for (int n = 0; n < NDIM; n++)
                Kp += G[m][n] * d_K_ref[(i*ND+j)*9 + m*NDIM+n];
        sh_Kp[wib][s] = Kp;
    }
    __syncwarp(0xFFFFFFFF);

    // ====== Phase 3: assemble H + SUPG + crosswind ======
    // Iterate only over the 300 ci==cj block-diagonal entries (no warp divergence).
    // For each component ci=0..NDIM-1, distribute ND*ND=100 scalar (i,j) pairs
    // across 32 lanes: all lanes stay active, utilization ~78% per component pass.
    const int* smap = scat_map_ehyb + (long long)e * NENTRY;

    for (int ci = 0; ci < NDIM; ci++) {
        for (int s = lane; s < ND*ND; s += 32) {
            int i = s / ND, j = s % ND;
            // flat index into the 900-entry scatter map for entry (ci*ND+i, ci*ND+j)
            int flat_smap = (ci*ND + i)*NDOF + (ci*ND + j);

            // H: mass term
            double val = inv_dt * detJ * d_M_ref[i * ND + j];

            // H: stiffness term (K_phys precomputed in sh_Kp to avoid const-mem scattering)
            val += nu_e * detJ * sh_Kp[wib][s];

            // SUPG + crosswind using precomputed shared data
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

            int ehyb_idx = smap[flat_smap];
            if (ehyb_idx >= 0)
                atomicAdd(&HS_ell[ehyb_idx], val);
            else if (ehyb_idx <= -2)
                atomicAdd(&HS_er[-(ehyb_idx+2)], val);
        }
    }
}

static void launch_assemble_HS_ehyb(
    double* HS_ell_d, double* HS_er_d,
    const double* nu_eff_d, const double* elem_jac_d, const int* dof_map_d,
    const int* smap_ehyb_d, const double* u_n_d,
    double inv_dt, double dt, double cd_scale, int ne)
{
    int threads = WARPS_PER_BLOCK * 32;
    int blocks  = (ne + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    assemble_HS_ehyb_kernel<<<blocks, threads>>>(
        HS_ell_d, HS_er_d, nu_eff_d, elem_jac_d, dof_map_d,
        smap_ehyb_d, u_n_d, inv_dt, dt, cd_scale, ne);
}
