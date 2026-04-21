// assemble_c_ehyb.cuh — GPU C-assembly kernel writing directly into EHYB value arrays.
//
// C[ci,i; cj,j] = detJ * sum_{k,n} T2[i,j,k,n] * Jinv[n,cj] * u[k,ci]     (all ci,cj)
//               + detJ * sum_{k,n} T1[i,j,k,n] * V[k,n]                   (ci==cj only)
// where V[k,n] = sum_m Jinv[n,m] * u[k,m]
//
// T1, T2 are passed as global-memory pointers (not constant memory).
// Constant memory is only fast when all 32 lanes access the SAME address (broadcast).
// Here each lane has a different (i,j) → non-broadcast → 32 serialised constant-mem
// reads per cycle.  L2 cache handles divergent reads far better.
//
// Optimisations vs naive version:
//   1. U[10][3] and V[10][3] in shared memory  →  frees ~60 registers/thread (96→~36),
//      eliminates register-spill MIO stalls (94% of all stalls in naive kernel),
//      occupancy improves from ~41% to ~100%.
//   2. Outer loop over (ci,cj) pairs, inner over ND×ND=100 scalar (i,j)  →  no T1
//      branch divergence: T1 is computed by ALL 32 lanes when ci==cj, NONE otherwise.
//   3. sh_U/sh_V accesses are broadcasts (all lanes share the same ci within a (ci,cj)
//      iteration and the same k/n within the inner-loop body) → minimal bank conflicts.
//   4. T1/T2 in global memory with __ldg (read-only cache) → L2-cached divergent reads.
//
// Shared memory per block: 2 × WARPS_PER_BLOCK × NDOF doubles ≈ 3.8 KB

#pragma once
#include <cuda_runtime.h>

#ifndef ASSEMBLE_C_DEFS
#define ASSEMBLE_C_DEFS
#define ND    10
#define NDIM  3
#define NDOF  30
#define NENTRY 900
#define T_SIZE 3000
#define WARPS_PER_BLOCK 4
// T1/T2 in global memory (not constant) — L2 caches divergent per-lane reads.
// Declared here so upload_T_ref and the kernel both see them.
double* d_T1 = nullptr;
double* d_T2 = nullptr;
static void upload_T_ref(const double* T1_host, const double* T2_host)
{
    if (d_T1 == nullptr) cudaMalloc(&d_T1, T_SIZE * sizeof(double));
    if (d_T2 == nullptr) cudaMalloc(&d_T2, T_SIZE * sizeof(double));
    cudaMemcpy(d_T1, T1_host, T_SIZE * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_T2, T2_host, T_SIZE * sizeof(double), cudaMemcpyHostToDevice);
}
__device__ static void invert3x3(const double J[9], double Ji[9])
{
    double a00=J[0],a01=J[1],a02=J[2],a10=J[3],a11=J[4],a12=J[5],a20=J[6],a21=J[7],a22=J[8];
    double det = a00*(a11*a22-a12*a21)-a01*(a10*a22-a12*a20)+a02*(a10*a21-a11*a20);
    double d = 1.0/det;
    Ji[0]= (a11*a22-a12*a21)*d; Ji[1]=-(a01*a22-a02*a21)*d; Ji[2]= (a01*a12-a02*a11)*d;
    Ji[3]=-(a10*a22-a12*a20)*d; Ji[4]= (a00*a22-a02*a20)*d; Ji[5]=-(a00*a12-a02*a10)*d;
    Ji[6]= (a10*a21-a11*a20)*d; Ji[7]=-(a00*a21-a01*a20)*d; Ji[8]= (a00*a11-a01*a10)*d;
}
__device__ __forceinline__ static int tidx(int i,int j,int k,int n){
    return ((i*ND+j)*ND+k)*NDIM+n;
}
#endif // ASSEMBLE_C_DEFS

// Assemble C directly into EHYB value arrays.
// C_ell and C_er must be zero-initialised before call.
__global__ void assemble_C_ehyb_kernel(
    double* __restrict__ C_ell,
    double* __restrict__ C_er,
    const double* __restrict__ u_n,
    const double* __restrict__ elem_jac,  // [ne*10]
    const int*    __restrict__ dof_map,   // [ne*NDOF]
    const int*    __restrict__ smap_ehyb, // [ne*NENTRY]
    const double* __restrict__ T1,        // [T_SIZE] — global mem, L2-cached
    const double* __restrict__ T2,        // [T_SIZE] — global mem, L2-cached
    int ne)
{
    // Shared memory: U[10][3] and V[10][3] per warp (layout: [component*ND + node])
    // Frees ~60 registers per thread vs local array storage.
    __shared__ double sh_U[WARPS_PER_BLOCK][NDOF];   // sh_U[wib][m*ND+k] = U[k][m]
    __shared__ double sh_V[WARPS_PER_BLOCK][NDOF];   // sh_V[wib][n*ND+k] = V[k][n]

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x % 32;
    int wib     = threadIdx.x / 32;
    if (warp_id >= ne) return;
    int e = warp_id;

    // Load Jacobian, compute Ji, detJ
    const double* jac = elem_jac + e * 10;
    double J[9], Ji[9];
    for (int i = 0; i < 9; i++) J[i] = jac[i];
    invert3x3(J, Ji);
    double detJ = jac[9];

    // Phase 1: cooperatively load U into shared memory (lanes 0..NDOF-1)
    // sh_U[wib][m*ND + k] = u_n[ dof_map[e*NDOF + m*ND + k] ]
    const int* dofs = dof_map + (long long)e * NDOF;
    if (lane < NDOF)
        sh_U[wib][lane] = u_n[dofs[lane]];
    __syncwarp(0xFFFFFFFF);

    // Phase 2: cooperatively compute V = Ji * U (lanes 0..NDOF-1)
    // V[k][n] = sum_m Ji[n][m] * U[k][m]  ↔  sh_V[wib][n*ND+k]
    if (lane < NDOF) {
        int n = lane / ND, k = lane % ND;
        sh_V[wib][lane] = Ji[n*NDIM+0] * sh_U[wib][0*ND+k]
                        + Ji[n*NDIM+1] * sh_U[wib][1*ND+k]
                        + Ji[n*NDIM+2] * sh_U[wib][2*ND+k];
    }
    __syncwarp(0xFFFFFFFF);

    // Phase 3: assemble over (ci,cj) component pairs, then ND×ND scalar (i,j) pairs.
    // Outer (ci,cj) loop eliminates intra-warp divergence on T1:
    //   ci==cj iters: ALL 32 lanes compute T1 + T2  (no branch divergence)
    //   ci!=cj iters: ALL 32 lanes compute T2 only  (no branch divergence)
    const int* smap = smap_ehyb + (long long)e * NENTRY;

    for (int ci = 0; ci < NDIM; ci++) {
        for (int cj = 0; cj < NDIM; cj++) {
            bool diag = (ci == cj);

            for (int s = lane; s < ND*ND; s += 32) {
                int i = s / ND, j = s % ND;
                int flat_smap = (ci*ND + i)*NDOF + (cj*ND + j);

                // T2 term: detJ * sum_{k,n} T2[i,j,k,n] * Ji[n,cj] * U[k,ci]
                // sh_U[wib][ci*ND+k] broadcast (same ci for all lanes, same k in inner loop)
                double t2 = 0.0;
                for (int k = 0; k < ND; k++) {
                    double Ukci = sh_U[wib][ci*ND + k];  // broadcast: ci fixed, k in loop
                    for (int n = 0; n < NDIM; n++)
                        t2 += __ldg(&T2[tidx(i,j,k,n)]) * Ji[n*NDIM+cj] * Ukci;
                }
                double val = detJ * t2;

                // T1 term: detJ * sum_{k,n} T1[i,j,k,n] * V[k,n]  (ci==cj only)
                // All lanes take this branch uniformly — no warp divergence.
                if (diag) {
                    double t1 = 0.0;
                    for (int k = 0; k < ND; k++)
                        for (int n = 0; n < NDIM; n++)
                            t1 += __ldg(&T1[tidx(i,j,k,n)]) * sh_V[wib][n*ND+k];
                    val += detJ * t1;
                }

                int ehyb_idx = smap[flat_smap];
                if (ehyb_idx >= 0)
                    atomicAdd(&C_ell[ehyb_idx], val);
                else if (ehyb_idx <= -2)
                    atomicAdd(&C_er[-(ehyb_idx+2)], val);
            }
        }
    }
}

static void launch_assemble_C_ehyb(
    double* C_ell_d, double* C_er_d,
    const double* u_n_d, const double* elem_jac_d,
    const int* dof_map_d, const int* smap_ehyb_d,
    int ne)
{
    int threads = WARPS_PER_BLOCK * 32;
    int blocks  = (ne + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    assemble_C_ehyb_kernel<<<blocks, threads>>>(
        C_ell_d, C_er_d, u_n_d, elem_jac_d, dof_map_d, smap_ehyb_d, d_T1, d_T2, ne);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "assemble_C_ehyb_kernel launch error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}
