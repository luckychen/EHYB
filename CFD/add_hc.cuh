// add_hc.cuh — Element-wise A = H + C on EHYB value arrays.
// Called after H and C are both assembled into EHYB to produce the Oseen matrix A.

#pragma once
#include <cuda_runtime.h>

__global__ void add_hc_kernel(double* A, const double* H, const double* C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[i] = H[i] + C[i];
}

static void launch_add_hc(double* A_d, const double* H_d, const double* C_d, int n)
{
    int threads = 256, blocks = (n + threads - 1) / threads;
    add_hc_kernel<<<blocks, threads>>>(A_d, H_d, C_d, n);
}
