// smagorinsky.cuh — GPU Smagorinsky LES kernel
//
// Computes element-wise effective viscosity:
//   nu_eff[e] = nu + Cs^2 * h_e[e]^2 * |S(u^n)|_e
//
// |S| = sqrt(2 * sum_{m,n} S_mn^2),  S = 0.5*(grad_u + grad_u^T)
//
// grad_u[m][n] = sum_k U[k][m] * (dN_k/dx_n)
//             = sum_k U[k][m] * sum_p dNdxi_ref[k][p] * Jinv[p][n]
//
// dNdxi_ref[k][p] = dN_k/dxi_p at centroid (ref coords [1/4,1/4,1/4])
//   Stored in constant memory d_dNdxi[k*NDIM + p], size ND*NDIM = 30.
//
// One thread per element.

#pragma once
#include <cuda_runtime.h>

#ifndef ASSEMBLE_C_DEFS
#define ND    10
#define NDIM  3
#define NDOF  30
#endif

#define DNDXI_SIZE 30  // ND * NDIM

__constant__ double d_dNdxi[DNDXI_SIZE];  // dNdxi_ref[k*NDIM + p]

static void upload_dNdxi_ref(const double* dNdxi_host)
{
    cudaMemcpyToSymbol(d_dNdxi, dNdxi_host, DNDXI_SIZE * sizeof(double));
}

__global__ void smagorinsky_kernel(
    double*       nu_eff,         // output: [ne] effective viscosity per element
    const double* u_n,            // velocity DOFs
    const double* elem_jac,       // [ne*10]: J[9] + |detJ|
    const int*    dof_map,        // [ne*NDOF]
    const double* h_e,            // [ne] element diameters
    double Cs, double nu, int ne)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;

    // Load J and compute Jinv (Cramer's rule)
    const double* jac = elem_jac + e * 10;
    double J[9];
    for (int i = 0; i < 9; i++) J[i] = jac[i];
    double a00=J[0],a01=J[1],a02=J[2],a10=J[3],a11=J[4],a12=J[5],a20=J[6],a21=J[7],a22=J[8];
    double det = a00*(a11*a22-a12*a21)-a01*(a10*a22-a12*a20)+a02*(a10*a21-a11*a20);
    double d = 1.0/det;
    double Ji[9];
    Ji[0]= (a11*a22-a12*a21)*d; Ji[1]=-(a01*a22-a02*a21)*d; Ji[2]= (a01*a12-a02*a11)*d;
    Ji[3]=-(a10*a22-a12*a20)*d; Ji[4]= (a00*a22-a02*a20)*d; Ji[5]=-(a00*a12-a02*a10)*d;
    Ji[6]= (a10*a21-a11*a20)*d; Ji[7]=-(a00*a21-a01*a20)*d; Ji[8]= (a00*a11-a01*a10)*d;

    // Load U[k][m] via dof_map (m=component, k=local scalar DOF)
    const int* dofs = dof_map + e * NDOF;
    double U[ND][NDIM];
    for (int m = 0; m < NDIM; m++)
        for (int k = 0; k < ND; k++)
            U[k][m] = u_n[dofs[m * ND + k]];

    // Compute grad_u[m][n] = sum_k U[k][m] * sum_p dNdxi_ref[k][p] * Jinv[p][n]
    // = sum_k U[k][m] * (d_dNdxi[k*NDIM+0]*Ji[0*NDIM+n] + ... )
    double grad_u[NDIM][NDIM];
    for (int m = 0; m < NDIM; m++)
        for (int n = 0; n < NDIM; n++) {
            double s = 0.0;
            for (int k = 0; k < ND; k++) {
                double dNdxn = 0.0;
                for (int p = 0; p < NDIM; p++)
                    dNdxn += d_dNdxi[k*NDIM+p] * Ji[p*NDIM+n];
                s += U[k][m] * dNdxn;
            }
            grad_u[m][n] = s;
        }

    // S[m][n] = 0.5*(grad_u[m][n] + grad_u[n][m])
    // |S|^2 = 2 * sum_{m,n} S[m][n]^2
    double S2 = 0.0;
    for (int m = 0; m < NDIM; m++)
        for (int n = 0; n < NDIM; n++) {
            double Smn = 0.5 * (grad_u[m][n] + grad_u[n][m]);
            S2 += Smn * Smn;
        }
    double S_norm = sqrt(2.0 * S2);

    double he = h_e[e];
    double nu_t = Cs * Cs * he * he * S_norm;
    nu_eff[e] = nu + nu_t;
}

static void launch_smagorinsky(
    double* nu_eff_d,
    const double* u_n_d,
    const double* elem_jac_d,
    const int* dof_map_d,
    const double* h_e_d,
    double Cs, double nu, int ne)
{
    int threads = 256, blocks = (ne + threads - 1) / threads;
    smagorinsky_kernel<<<blocks, threads>>>(nu_eff_d, u_n_d, elem_jac_d, dof_map_d, h_e_d, Cs, nu, ne);
}
