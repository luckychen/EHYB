// r2_gx.cu — global-x EHYB variants (GX) and the EHYB_v2 call path.
//
// GX kernels: exact copies of kernelCachedBlockedELL (kernel.cu, large path)
// with only these changes: the shared-memory vector fill is removed, the ELL
// loop loads x[vecStart + col] from global memory with the per-variant load
// operation, and the kernel is launched with ZERO dynamic shared memory so
// the L1 cache keeps its full size. The y zero-fill side effect, the ELL
// work-stealing, the ER phase and vecReorderER scatter are identical.
//
// EHYB_v2: same kernels and arithmetic as the submitted path; the difference
// is host-side only — cudaFuncSetAttribute is applied once at setup and the
// ER warp counter is reset on the device at the end of vecReorderER (which
// runs after the main kernel on the same stream) instead of a per-call
// cudaMemsetAsync launch.

#include <cstdio>
#include <cstdlib>
#include "r2_gx.h"

#define FULL_MASK 0xffffffff
#define GX_THREAD_ELL 1024
#define GX_WARP 32
#define GX_WARPS_PER_BLOCK (GX_THREAD_ELL / GX_WARP)

__device__ __forceinline__ double gx_load_plain(const double* p) { return *p; }
__device__ __forceinline__ double gx_load_ldg(const double* p) { return __ldg(p); }
__device__ __forceinline__ double gx_load_ca(const double* p)
{
    double v;
    asm("ld.global.ca.f64 %0, [%1];" : "=d"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ double gx_load_cg(const double* p)
{
    double v;
    asm("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ double gx_load_cs(const double* p)
{
    double v;
    asm("ld.global.cs.f64 %0, [%1];" : "=d"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void gx_prefetch_l1(const double* p)
{
    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
}

#define GX_KERNEL_BODY(LOAD_OP, PREFETCH)                                    \
    int partIdx = blockIdx.x;                                                \
    int xIdx = threadIdx.x;                                                  \
    __shared__ int biasIdxBlock;                                             \
    int vecStart = partBoundary[partIdx];                                    \
    int vecEnd = partBoundary[partIdx + 1];                                  \
    int warpLane = xIdx - ((xIdx >> 5) << 5);                                \
    int row = 0;                                                             \
    int biasIdxWarp;                                                         \
    int blockStartIdx = (vectorCacheSize / 32) * partIdx;                    \
    int cacheSpan = vectorCacheSize;                                         \
    if (vecEnd - vecStart < cacheSpan) cacheSpan = vecEnd - vecStart;        \
    PREFETCH                                                                 \
    for (int i = xIdx; i < vectorCacheSize; i += GX_THREAD_ELL) {            \
        if (i + vecStart + vectorCacheSize < vecEnd)                         \
            y[i + vecStart + vectorCacheSize] = 0;                           \
    }                                                                        \
    if (xIdx == 0) biasIdxBlock = GX_WARPS_PER_BLOCK;                        \
    biasIdxWarp = xIdx / GX_WARP;                                            \
    __syncthreads();                                                         \
    double val, dot;                                                         \
    int dataIdx, col, bias, width;                                           \
    while (biasIdxWarp < vectorCacheSize / 32) {                             \
        dot = 0;                                                             \
        row = warpLane + biasIdxWarp * GX_WARP + vecStart;                   \
        if (row < vecEnd) {                                                  \
            bias = biasVecBlockELL[biasIdxWarp + blockStartIdx];             \
            width = widthVecBlockELL[biasIdxWarp + blockStartIdx];           \
            for (int n = 0; n < width; ++n) {                                \
                dataIdx = bias + GX_WARP * n + warpLane;                     \
                val = valBlockELL[dataIdx];                                  \
                col = colBlockELL[dataIdx];                                  \
                dot += val * LOAD_OP(x + vecStart + col);                    \
            }                                                                \
            y[row] = dot;                                                    \
        }                                                                    \
        if (warpLane == 0) biasIdxWarp = atomicAdd(&biasIdxBlock, 1);        \
        biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);                \
        __syncwarp();                                                        \
    }                                                                        \
    biasIdxWarp = 0;                                                         \
    __syncwarp();                                                            \
    if (warpLane == 0) biasIdxWarp = atomicAdd(warpIdxER, 1);                \
    __syncwarp();                                                            \
    biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);                    \
    while (biasIdxWarp < (numOfRowER / 32 + 1)) {                            \
        row = biasIdxWarp * 32 + warpLane;                                   \
        if (row < numOfRowER) {                                              \
            width = widthVecER[biasIdxWarp];                                 \
            bias = biasVecER[biasIdxWarp];                                   \
            double dot2 = 0;                                                 \
            for (int n = 0; n < width; ++n) {                                \
                dataIdx = bias + warpLane + GX_WARP * n;                     \
                col = colER[dataIdx];                                        \
                val = valER[dataIdx];                                        \
                dot2 += val * x[col];                                        \
            }                                                                \
            yER[row] = dot2;                                                 \
        }                                                                    \
        if (warpLane == 0) biasIdxWarp = atomicAdd(warpIdxER, 1);            \
        __syncwarp();                                                        \
        biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);                \
    }

#define GX_PREFETCH_LOOP                                                     \
    for (int i = xIdx; i < cacheSpan; i += GX_THREAD_ELL)                    \
        gx_prefetch_l1(x + vecStart + i);
#define GX_NO_PREFETCH /* nothing */

#define GX_DEFINE_KERNEL(NAME, LOAD_OP, PREFETCH)                            \
__global__ void NAME(                                                        \
        const int16_t vectorCacheSize,                                       \
        const int16_t* widthVecBlockELL,                                     \
        const int* biasVecBlockELL,                                          \
        const int16_t* colBlockELL, const double* valBlockELL,               \
        const int numOfRowER,                                                \
        const int* biasVecER, const int16_t* widthVecER,                     \
        const int* colER, const double* valER,                               \
        int* warpIdxER, const double* x, double* y, double* yER,             \
        const int* partBoundary)                                             \
{                                                                            \
    GX_KERNEL_BODY(LOAD_OP, PREFETCH)                                        \
}

GX_DEFINE_KERNEL(gx_kernel_plain, gx_load_plain, GX_NO_PREFETCH)
GX_DEFINE_KERNEL(gx_kernel_ldg, gx_load_ldg, GX_NO_PREFETCH)
GX_DEFINE_KERNEL(gx_kernel_ca, gx_load_ca, GX_NO_PREFETCH)
GX_DEFINE_KERNEL(gx_kernel_cg, gx_load_cg, GX_NO_PREFETCH)
GX_DEFINE_KERNEL(gx_kernel_cs, gx_load_cs, GX_NO_PREFETCH)
GX_DEFINE_KERNEL(gx_kernel_prefetch, gx_load_plain, GX_PREFETCH_LOOP)

__global__ void gx_vecReorderER(const int numOfRowER, const int* rowVecER,
                                const double* yER, double* y)
{
    uint32_t idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < numOfRowER) y[rowVecER[idx]] += yER[idx];
}

extern "C" void gx_matrixVector(matrixEHYB* m, double* x_d, double* y_d, int mode)
{
    switch (mode) {
        case GX_PLAIN:
            gx_kernel_plain<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        case GX_LDG:
            gx_kernel_ldg<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        case GX_CA:
            gx_kernel_ca<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        case GX_CG:
            gx_kernel_cg<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        case GX_CS:
            gx_kernel_cs<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        case GX_PREFETCH:
            gx_kernel_prefetch<<<m->nParts, GX_THREAD_ELL>>>(
                m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
                m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
                m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
                x_d, y_d, m->outER, m->partBoundary);
            break;
        default: return;
    }
    int threadSizeER, blockSizeER;
    if (m->numOfRowER / PRESET_SM_COUNT > 1023) {
        threadSizeER = 1024;
        blockSizeER = (int)ceil((double)m->numOfRowER / 1024);
    } else {
        blockSizeER = PRESET_SM_COUNT;
        threadSizeER = (int)ceil((double)m->numOfRowER / PRESET_SM_COUNT);
    }
    gx_vecReorderER<<<blockSizeER, threadSizeER>>>(m->numOfRowER, m->rowVecER,
                                                   m->outER, y_d);
}

// ---------------------------------------------------------------------
// EHYB_v2 — host-overhead cleanup
// ---------------------------------------------------------------------

// Identical body to kernelCachedBlockedELL (submitted large path).
__global__ void r2_ehyb_v2_ell(
        const int16_t vectorCacheSize,
        const int16_t* widthVecBlockELL,
        const int* biasVecBlockELL,
        const int16_t* colBlockELL, const double* valBlockELL,
        const int numOfRowER,
        const int* biasVecER, const int16_t* widthVecER,
        const int* colER, const double* valER,
        int* warpIdxER, const double* x, double* y, double* yER,
        const int* partBoundary)
{
    int partIdx = blockIdx.x;
    int xIdx = threadIdx.x;
    __shared__ int biasIdxBlock;
    extern __shared__ double cachedVec[];
    int vecStart = partBoundary[partIdx];
    int vecEnd = partBoundary[partIdx + 1];
    int warpLane = xIdx - ((xIdx >> 5) << 5);
    int warpIdx = (xIdx / 32);
    int row = 0;
    int biasIdxWarp;
    int blockStartIdx = (vectorCacheSize / 32) * partIdx;
    for (int i = xIdx; i < vectorCacheSize; i += GX_THREAD_ELL) {
        cachedVec[i] = x[i + vecStart];
        if (i + vecStart + vectorCacheSize < vecEnd)
            y[i + vecStart + vectorCacheSize] = 0;
    }
    if (xIdx == 0) biasIdxBlock = GX_WARPS_PER_BLOCK;
    biasIdxWarp = warpIdx;
    __syncthreads();
    double val, dot;
    int dataIdx, col, bias, width;
    while (biasIdxWarp < vectorCacheSize / 32) {
        dot = 0;
        row = warpLane + biasIdxWarp * GX_WARP + vecStart;
        if (row < vecEnd) {
            bias = biasVecBlockELL[biasIdxWarp + blockStartIdx];
            width = widthVecBlockELL[biasIdxWarp + blockStartIdx];
            for (int n = 0; n < width; ++n) {
                dataIdx = bias + GX_WARP * n + warpLane;
                val = valBlockELL[dataIdx];
                col = colBlockELL[dataIdx];
                dot += val * cachedVec[col];
            }
            y[row] = dot;
        }
        if (warpLane == 0) biasIdxWarp = atomicAdd(&biasIdxBlock, 1);
        biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);
        __syncwarp();
    }
    biasIdxWarp = 0;
    __syncwarp();
    if (warpLane == 0) biasIdxWarp = atomicAdd(warpIdxER, 1);
    __syncwarp();
    biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);
    while (biasIdxWarp < (numOfRowER / 32 + 1)) {
        row = biasIdxWarp * 32 + warpLane;
        if (row < numOfRowER) {
            width = widthVecER[biasIdxWarp];
            bias = biasVecER[biasIdxWarp];
            double dot2 = 0;
            for (int n = 0; n < width; ++n) {
                dataIdx = bias + warpLane + GX_WARP * n;
                col = colER[dataIdx];
                val = valER[dataIdx];
                dot2 += val * x[col];
            }
            yER[row] = dot2;
        }
        if (warpLane == 0) biasIdxWarp = atomicAdd(warpIdxER, 1);
        __syncwarp();
        biasIdxWarp = __shfl_sync(FULL_MASK, biasIdxWarp, 0);
    }
}

// Scatter, plus the device-side ER counter reset for the NEXT call. Runs
// strictly after r2_ehyb_v2_ell on the same stream.
__global__ void r2_vecReorderER_v2(const int numOfRowER, const int* rowVecER,
                                   const double* yER, double* y, int* warpIdxER)
{
    uint32_t idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < numOfRowER) y[rowVecER[idx]] += yER[idx];
    if (blockIdx.x == 0 && threadIdx.x == 0) *warpIdxER = 0;
}

static int g_v2_maxbytes = -1;

extern "C" int ehyb_v2_setup(matrixEHYB* m)
{
    int maxbytes = m->vectorCacheSize * sizeof(double);
    maxbytes = ((maxbytes + 255) / 256) * 256;
    cudaError_t e = cudaFuncSetAttribute(r2_ehyb_v2_ell,
        cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);
    if (e != cudaSuccess) return (int)e;
    g_v2_maxbytes = maxbytes;
    return 0;
}

extern "C" void ehyb_v2_call(matrixEHYB* m, double* x_d, double* y_d)
{
    r2_ehyb_v2_ell<<<m->nParts, GX_THREAD_ELL, g_v2_maxbytes>>>(
        m->vectorCacheSize, m->widthVecBlockELL, m->biasVecBlockELL,
        m->colBlockELL, m->valBlockELL, m->numOfRowER, m->biasVecER,
        m->widthVecER, m->colER, m->valER, m->warpIdxER_d,
        x_d, y_d, m->outER, m->partBoundary);
    int threadSizeER, blockSizeER;
    if (m->numOfRowER / PRESET_SM_COUNT > 1023) {
        threadSizeER = 1024;
        blockSizeER = (int)ceil((double)m->numOfRowER / 1024);
    } else {
        blockSizeER = PRESET_SM_COUNT;
        threadSizeER = (int)ceil((double)m->numOfRowER / PRESET_SM_COUNT);
    }
    r2_vecReorderER_v2<<<blockSizeER, threadSizeER>>>(m->numOfRowER,
        m->rowVecER, m->outER, y_d, m->warpIdxER_d);
}
