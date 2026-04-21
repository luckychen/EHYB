// assemble_c.cuh — GPU C-assembly kernel using T1_ref / T2_ref
//
// Computes C(u^n) element-by-element and scatter-adds into CSR flat array.
//
// Mathematical formulas (from MFEM VectorConvectionNLFIntegrator::AssembleElementGrad):
//
//   C_e[ci*ND+i, cj*ND+j] = |detJ| * (Term1 * δ(ci,cj) + Term2)
//
//   Term1 = sum_{k,n} T1[i,j,k,n] * V[k,n]
//   Term2 = sum_{k,n} T2[i,j,k,n] * Jinv[n,cj] * U[k,ci]
//   V[k,n] = sum_m Jinv[n,m] * U[k,m]
//
//   T1[i,j,k,n] = sum_q w_q * phi_i * phi_k * dphi_j/dxi_n
//   T2[i,j,k,n] = sum_q w_q * phi_i * phi_j * dphi_k/dxi_n  (= T1[i,k,j,n])
//
// Kernel design:
//   Grid: ceil(ne / WARPS_PER_BLOCK) blocks, WARPS_PER_BLOCK * 32 threads/block
//   Each warp (32 threads) handles one element, distributing 900 entries across lanes.
//
// Data layout:
//   elem_dof_map:  [e * 30 + m*ND + k]  (m=component 0..2, k=local DOF 0..9)
//   elem_jac:      [e * 10 + i*3 + j]   (J physical Jacobian, idx 9 = |detJ|)
//   scatter_map:   [e * 900 + i_loc*30 + j_loc]  (i_loc = ci*ND+i, j_loc = cj*ND+j)

#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define ND    10     // P2 tet scalar DOFs per component
#define NDIM  3      // spatial dimensions
#define NDOF  30     // DOFs per element (ND * NDIM)
#define NENTRY 900   // entries per element (NDOF * NDOF)
#define T_SIZE 3000  // T1 / T2 tensor size (ND*ND*ND*NDIM)

#define WARPS_PER_BLOCK 4   // elements per block
#define ASSEMBLE_C_DEFS

// T1 and T2 in constant memory (3000 * 8 bytes = 23.4 KB each, total 46.8 KB)
__constant__ double d_T1[T_SIZE];
__constant__ double d_T2[T_SIZE];

// Upload T1, T2 to constant memory
static void upload_T_ref(const double* T1_host, const double* T2_host)
{
    cudaError_t e1 = cudaMemcpyToSymbol(d_T1, T1_host, T_SIZE * sizeof(double));
    cudaError_t e2 = cudaMemcpyToSymbol(d_T2, T2_host, T_SIZE * sizeof(double));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        fprintf(stderr, "ERROR uploading T_ref to constant memory: %s / %s\n",
                cudaGetErrorString(e1), cudaGetErrorString(e2));
        exit(1);
    }
}

// Inline 3x3 matrix inversion (Cramer's rule)
__device__ static void invert3x3(const double J[9], double Ji[9])
{
    // J stored row-major: J[i*3+j] = J_ij
    double a00 = J[0], a01 = J[1], a02 = J[2];
    double a10 = J[3], a11 = J[4], a12 = J[5];
    double a20 = J[6], a21 = J[7], a22 = J[8];

    double det = a00*(a11*a22 - a12*a21)
               - a01*(a10*a22 - a12*a20)
               + a02*(a10*a21 - a11*a20);

    double inv_det = 1.0 / det;

    // Adjugate / det (transposed cofactor matrix)
    Ji[0] =  (a11*a22 - a12*a21) * inv_det;
    Ji[1] = -(a01*a22 - a02*a21) * inv_det;
    Ji[2] =  (a01*a12 - a02*a11) * inv_det;
    Ji[3] = -(a10*a22 - a12*a20) * inv_det;
    Ji[4] =  (a00*a22 - a02*a20) * inv_det;
    Ji[5] = -(a00*a12 - a02*a10) * inv_det;
    Ji[6] =  (a10*a21 - a11*a20) * inv_det;
    Ji[7] = -(a00*a21 - a01*a20) * inv_det;
    Ji[8] =  (a00*a11 - a01*a10) * inv_det;
    // Ji[n*3+m] = Jinv[n][m]
}

// T1/T2 flat index: ((i*ND + j)*ND + k)*NDIM + n
__device__ __forceinline__ static int tidx(int i, int j, int k, int n)
{
    return ((i * ND + j) * ND + k) * NDIM + n;
}

// Assemble C kernel
// One warp per element, stride-32 loop over 900 entries.
// Uses shared memory for U/V (same as EHYB kernel) to reduce register pressure.
// Flat loop over all 900 entries (more efficient than outer (ci,cj) for CSR scatter
// because it keeps all 32 lanes busy with 28 iterations per warp).
__global__ void assemble_C_kernel(
    double* __restrict__ C_vals,         // output: CSR flat array (zero-initialised)
    const double* __restrict__ u_n,      // velocity (n_vel values)
    const double* __restrict__ elem_jac, // [ne * 10]: J[9] + |detJ|
    const int*    __restrict__ dof_map,  // [ne * 30]: element -> global DOF
    const int*    __restrict__ scat_map, // [ne * 900]: element local -> CSR flat idx
    int ne)
{
    __shared__ double sh_U[WARPS_PER_BLOCK][NDOF];
    __shared__ double sh_V[WARPS_PER_BLOCK][NDOF];

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane    = threadIdx.x % 32;
    int wib     = threadIdx.x / 32;
    if (warp_id >= ne) return;

    int e = warp_id;

    // ---- Load Jacobian and compute Jinv ----
    const double* jac = elem_jac + e * 10;
    double J[9], Ji[9];
    for (int i = 0; i < 9; i++) J[i] = jac[i];
    invert3x3(J, Ji);
    double detJ = jac[9];

    // ---- Cooperatively load U into shared memory ----
    const int* dofs = dof_map + e * NDOF;
    if (lane < NDOF)
        sh_U[wib][lane] = u_n[dofs[lane]];
    __syncwarp(0xFFFFFFFF);

    // ---- Cooperatively compute V = Ji * U in shared memory ----
    if (lane < NDOF) {
        int n = lane / ND, k = lane % ND;
        sh_V[wib][lane] = Ji[n*NDIM+0] * sh_U[wib][0*ND+k]
                        + Ji[n*NDIM+1] * sh_U[wib][1*ND+k]
                        + Ji[n*NDIM+2] * sh_U[wib][2*ND+k];
    }
    __syncwarp(0xFFFFFFFF);

    // ---- Flat loop over 900 entries, stride 32 ----
    const int* smap = scat_map + (long long)e * NENTRY;

    for (int idx = lane; idx < NENTRY; idx += 32) {
        int i_loc = idx / NDOF;
        int j_loc = idx % NDOF;
        int ci = i_loc / ND;
        int i  = i_loc % ND;
        int cj = j_loc / ND;
        int j  = j_loc % ND;

        // Term1 (only for diagonal component blocks ci == cj)
        double val = 0.0;
        if (ci == cj) {
            double t1 = 0.0;
            for (int k = 0; k < ND; k++)
                for (int n = 0; n < NDIM; n++)
                    t1 += d_T1[tidx(i, j, k, n)] * sh_V[wib][n*ND+k];
            val += detJ * t1;
        }

        // Term2: detJ * sum_{k,n} T2[i,j,k,n] * Jinv[n,cj] * U[k,ci]
        double t2 = 0.0;
        for (int k = 0; k < ND; k++) {
            double Ukci = sh_U[wib][ci*ND + k];
            for (int n = 0; n < NDIM; n++)
                t2 += d_T2[tidx(i, j, k, n)] * Ji[n * NDIM + cj] * Ukci;
        }
        val += detJ * t2;

        // Scatter-add to global CSR
        int gidx = smap[idx];
        if (gidx >= 0)
            atomicAdd(&C_vals[gidx], val);
    }
}

// Host launcher
// C_vals_d must be zero-initialised before call
static void launch_assemble_C(
    double* C_vals_d,
    const double* u_n_d,
    const double* elem_jac_d,
    const int*    dof_map_d,
    const int*    scat_map_d,
    int ne)
{
    int threads = WARPS_PER_BLOCK * 32;
    int blocks  = (ne + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    assemble_C_kernel<<<blocks, threads>>>(
        C_vals_d, u_n_d, elem_jac_d, dof_map_d, scat_map_d, ne);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "assemble_C_kernel launch error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}
