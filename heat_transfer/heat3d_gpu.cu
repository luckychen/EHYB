// Phase 6.3: End-to-End MFEM + GPU Heat Transfer Simulation
//
// Complete simulation pipeline: mesh -> FE assembly -> GPU PCG solver.
// MFEM is used ONLY at initialization (mesh, FE spaces, matrix assembly).
// GPU hot loop uses EHYB SpMV for system matrix A, cuSPARSE CSR for B.
//
// No intermediate file I/O — matrices go directly from MFEM to GPU.
//
// Build: make
// Run:   ./heat3d_gpu [-d 1] [-s 20] [-p1] [-c]

#include "mfem.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <sys/time.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include "r3_cusparse.h"
#ifdef USE_GINKGO
#include "heat_ginkgo.h"
#endif

#include "gpu_detect.h"
#include "kernel.h"
#include "reordering.h"
#include "spmv.h"

using namespace mfem;

// =====================================================================
// Utility
// =====================================================================
static double get_time_ms()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

// =====================================================================
// Physics parameters (parsed from YAML)
// =====================================================================
struct PhysicsParams {
    double rho = 7850.0, k = 50.0, cp = 500.0;
    double h = 20.0, T_init = 20.0, T_amb = 5.0;
    double theta = 0.57, dt = 5.0;
    int n_steps = 20;
    double q1 = 8000.0, q2 = 9000.0;
    double alpha, beta, rho_cp, q1_diff, q2_diff;

    void computeDerived() {
        rho_cp = rho * cp;
        alpha = k / rho_cp;
        beta = h / rho_cp;
        q1_diff = q1 / rho_cp;
        q2_diff = q2 / rho_cp;
    }
};

static void parsePhysicsYAML(const char* filename, PhysicsParams& p)
{
    std::ifstream file(filename);
    if (!file.is_open()) { fprintf(stderr, "Error: cannot open %s\n", filename); return; }
    std::string line, section;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t s = line.find_first_not_of(" \t");
        if (s == std::string::npos) continue;
        line = line.substr(s);
        if (line.back() == ':') { section = line.substr(0, line.size()-1); continue; }
        size_t pos = line.find(':');
        if (pos == std::string::npos) continue;
        std::string key = line.substr(0, pos), val = line.substr(pos+1);
        key.erase(key.find_last_not_of(" \t")+1);
        val.erase(0, val.find_first_not_of(" \t"));
        val.erase(val.find_last_not_of(" \t")+1);
        if (key == "density") p.rho = std::stod(val);
        else if (key == "conductivity") p.k = std::stod(val);
        else if (key == "specific_heat") p.cp = std::stod(val);
        else if (key == "global_temperature") p.T_init = std::stod(val);
        else if (key == "h_coefficient") p.h = std::stod(val);
        else if (key == "T_ambient") p.T_amb = std::stod(val);
        else if (key == "total_time_seconds") p.n_steps = (int)(std::stod(val)/p.dt);
        else if (key == "time_step_seconds") p.dt = std::stod(val);
        else if (key == "theta") p.theta = std::stod(val);
        else if (key == "value" && section.find("surface_heat_flux_1") != std::string::npos) p.q1 = std::stod(val);
        else if (key == "value" && section.find("surface_heat_flux_2") != std::string::npos) p.q2 = std::stod(val);
    }
    p.computeDerived();
}

// =====================================================================
// Convert MFEM SparseMatrix to matrixCOO (for EHYB pipeline)
// =====================================================================
static void mfemToCOO(const SparseMatrix& mat, matrixCOO* coo)
{
    int dim = mat.Height();
    const int* I = mat.GetI();
    const int* J = mat.GetJ();
    const double* V = mat.GetData();
    int nnz = I[dim];

    coo->dimension = dim;
    coo->totalNum = nnz;
    coo->maxCol = 0;

    coo->I = (int*)malloc(nnz * sizeof(int));
    coo->J = (int*)malloc(nnz * sizeof(int));
    coo->V = (double*)malloc(nnz * sizeof(double));
    coo->diag = (double*)malloc(dim * sizeof(double));
    coo->numInRow = (int*)calloc(dim, sizeof(int));
    coo->numInRow2 = (int*)calloc(dim, sizeof(int));
    coo->rowIdx = (int*)malloc((dim+1) * sizeof(int));
    coo->partBoundary = (int*)calloc(dim, sizeof(int));
    coo->reorderList = (int*)calloc(dim, sizeof(int));

    memset(coo->diag, 0, dim * sizeof(double));

    for (int i = 0; i < dim; i++) {
        int row_nnz = I[i+1] - I[i];
        coo->numInRow[i] = row_nnz;
        if (row_nnz > coo->maxCol) coo->maxCol = row_nnz;
        coo->rowIdx[i] = I[i];
        for (int jj = I[i]; jj < I[i+1]; jj++) {
            coo->I[jj] = i;
            coo->J[jj] = J[jj];
            coo->V[jj] = V[jj];
            if (J[jj] == i) coo->diag[i] = V[jj];
        }
    }
    coo->rowIdx[dim] = nnz;
}

// Apply reorderList to COO in-place and rebuild rowIdx
static void applyReorderToCOO(matrixCOO* mat, const int* reorderList)
{
    int dim = mat->dimension;
    int nnz = mat->totalNum;
    for (int i = 0; i < nnz; i++) {
        mat->I[i] = reorderList[mat->I[i]];
        mat->J[i] = reorderList[mat->J[i]];
    }
    memset(mat->numInRow, 0, dim * sizeof(int));
    for (int i = 0; i < nnz; i++) mat->numInRow[mat->I[i]]++;
    mat->rowIdx[0] = 0;
    for (int i = 1; i <= dim; i++)
        mat->rowIdx[i] = mat->rowIdx[i-1] + mat->numInRow[i-1];
    double* newDiag = (double*)malloc(dim * sizeof(double));
    for (int i = 0; i < dim; i++) newDiag[reorderList[i]] = mat->diag[i];
    memcpy(mat->diag, newDiag, dim * sizeof(double));
    free(newDiag);
}

// Convert COO to CSR (host arrays)
static void coo_to_csr(const matrixCOO* mat,
                        int** rowPtr_out, int** colIdx_out, double** values_out)
{
    int dim = mat->dimension, nnz = mat->totalNum;
    int* rowPtr  = (int*)calloc(dim + 1, sizeof(int));
    int* colIdx  = (int*)malloc(nnz * sizeof(int));
    double* vals = (double*)malloc(nnz * sizeof(double));
    for (int i = 0; i < nnz; i++) rowPtr[mat->I[i] + 1]++;
    for (int i = 1; i <= dim; i++) rowPtr[i] += rowPtr[i-1];
    int* cnt = (int*)calloc(dim, sizeof(int));
    for (int i = 0; i < nnz; i++) {
        int row = mat->I[i];
        int pos = rowPtr[row] + cnt[row]++;
        colIdx[pos] = mat->J[i];
        vals[pos]   = mat->V[i];
    }
    free(cnt);
    *rowPtr_out = rowPtr; *colIdx_out = colIdx; *values_out = vals;
}

static void freeCOO(matrixCOO* coo)
{
    free(coo->I); free(coo->J); free(coo->V); free(coo->diag);
    free(coo->numInRow); free(coo->numInRow2);
    free(coo->rowIdx); free(coo->partBoundary); free(coo->reorderList);
}

// =====================================================================
// cuSPARSE B wrapper (RHS: rhs = B * T)
// =====================================================================
typedef struct {
    cusparseHandle_t handle;
    cusparseSpMatDescr_t matDescr;
    cusparseDnVecDescr_t vecX, vecY;
    void* buffer;
    int* rowPtr_d; int* colIdx_d; double* values_d;
    int dim, nnz;
} CuSparseB;

static void cusparse_B_init(CuSparseB* B, const int* rowPtr, const int* colIdx,
                             const double* values, int dim, int nnz)
{
    B->dim = dim; B->nnz = nnz;
    cudaMalloc(&B->rowPtr_d, (dim+1)*sizeof(int));
    cudaMalloc(&B->colIdx_d, nnz*sizeof(int));
    cudaMalloc(&B->values_d, nnz*sizeof(double));
    cudaMemcpy(B->rowPtr_d, rowPtr, (dim+1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(B->colIdx_d, colIdx, nnz*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(B->values_d, values, nnz*sizeof(double), cudaMemcpyHostToDevice);
    cusparseCreate(&B->handle);
    cusparseCreateCsr(&B->matDescr, dim, dim, nnz,
                      B->rowPtr_d, B->colIdx_d, B->values_d,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    double *tmpX, *tmpY;
    cudaMalloc(&tmpX, dim*sizeof(double)); cudaMalloc(&tmpY, dim*sizeof(double));
    cusparseCreateDnVec(&B->vecX, dim, tmpX, CUDA_R_64F);
    cusparseCreateDnVec(&B->vecY, dim, tmpY, CUDA_R_64F);
    double a=1.0, b=0.0; size_t bufSize=0;
    cusparseSpMV_bufferSize(B->handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &a, B->matDescr, B->vecX, &b, B->vecY,
                            CUDA_R_64F, R3_SPMV_ALG, &bufSize);
    B->buffer = NULL; if (bufSize > 0) cudaMalloc(&B->buffer, bufSize);
    r3_preprocess(B->handle, B->matDescr, B->vecX, B->vecY, dim, dim, B->buffer,
                  NULL, NULL, "heat_B");
    cudaFree(tmpX); cudaFree(tmpY);
}

static void cusparse_B_spmv(CuSparseB* B, double* x_d, double* y_d)
{
    cusparseDnVecSetValues(B->vecX, x_d);
    cusparseDnVecSetValues(B->vecY, y_d);
    double a=1.0, b=0.0;
    cusparseSpMV(B->handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                 &a, B->matDescr, B->vecX, &b, B->vecY,
                 CUDA_R_64F, R3_SPMV_ALG, B->buffer);
}

static void cusparse_B_free(CuSparseB* B)
{
    cusparseDestroyDnVec(B->vecX); cusparseDestroyDnVec(B->vecY);
    cusparseDestroySpMat(B->matDescr); cusparseDestroy(B->handle);
    cudaFree(B->rowPtr_d); cudaFree(B->colIdx_d); cudaFree(B->values_d);
    if (B->buffer) cudaFree(B->buffer);
}

// =====================================================================
// cuSPARSE A wrapper (comparison mode)
// =====================================================================
typedef struct {
    cusparseHandle_t sp_handle;
    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecP, vecAp;
    void* spBuf;
    int* rowPtr_d; int* colIdx_d; double* values_d;
} CuSparseA;

static void cusparse_A_init(CuSparseA* csA, const int* rowPtr, const int* colIdx,
                             const double* values, int dim, int nnz)
{
    cudaMalloc(&csA->rowPtr_d, (dim+1)*sizeof(int));
    cudaMalloc(&csA->colIdx_d, nnz*sizeof(int));
    cudaMalloc(&csA->values_d, nnz*sizeof(double));
    cudaMemcpy(csA->rowPtr_d, rowPtr, (dim+1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(csA->colIdx_d, colIdx, nnz*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(csA->values_d, values, nnz*sizeof(double), cudaMemcpyHostToDevice);
    cusparseCreate(&csA->sp_handle);
    cusparseCreateCsr(&csA->matA, dim, dim, nnz,
                      csA->rowPtr_d, csA->colIdx_d, csA->values_d,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    double *tmpP, *tmpAp;
    cudaMalloc(&tmpP, dim*sizeof(double)); cudaMalloc(&tmpAp, dim*sizeof(double));
    cusparseCreateDnVec(&csA->vecP, dim, tmpP, CUDA_R_64F);
    cusparseCreateDnVec(&csA->vecAp, dim, tmpAp, CUDA_R_64F);
    double a=1.0, b=0.0; size_t bufSize=0;
    cusparseSpMV_bufferSize(csA->sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &a, csA->matA, csA->vecP, &b, csA->vecAp,
                            CUDA_R_64F, R3_SPMV_ALG, &bufSize);
    csA->spBuf = NULL; if (bufSize > 0) cudaMalloc(&csA->spBuf, bufSize);
    r3_preprocess(csA->sp_handle, csA->matA, csA->vecP, csA->vecAp, dim, dim, csA->spBuf,
                  NULL, NULL, "heat_A");
    cudaFree(tmpP); cudaFree(tmpAp);
}

static void cusparse_A_spmv(CuSparseA* csA, double* p_d, double* Ap_d)
{
    cusparseDnVecSetValues(csA->vecP, p_d);
    cusparseDnVecSetValues(csA->vecAp, Ap_d);
    double a=1.0, b=0.0;
    cusparseSpMV(csA->sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                 &a, csA->matA, csA->vecP, &b, csA->vecAp,
                 CUDA_R_64F, R3_SPMV_ALG, csA->spBuf);
}

static void cusparse_A_free(CuSparseA* csA)
{
    cusparseDestroyDnVec(csA->vecP); cusparseDestroyDnVec(csA->vecAp);
    cusparseDestroySpMat(csA->matA); cusparseDestroy(csA->sp_handle);
    cudaFree(csA->rowPtr_d); cudaFree(csA->colIdx_d); cudaFree(csA->values_d);
    if (csA->spBuf) cudaFree(csA->spBuf);
}

// =====================================================================
// Fused GPU PCG kernels — minimize kernel launch overhead
// =====================================================================

// Block-reduction dot product: result = sum(a[i]*b[i])
// Uses two-pass: first pass produces partial sums, second pass reduces them.
#define DOT_TPB 256

__global__ void k_dot_partial(int n, const double* a, const double* b, double* partials)
{
    __shared__ double sdata[DOT_TPB];
    int tid = threadIdx.x;
    int i = blockIdx.x * DOT_TPB + tid;
    double sum = 0.0;
    // Grid-stride loop
    for (int idx = i; idx < n; idx += gridDim.x * DOT_TPB)
        sum += a[idx] * b[idx];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = DOT_TPB/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0];
}

__global__ void k_dot_final(int nblocks, const double* partials, double* result)
{
    double sum = 0.0;
    for (int i = threadIdx.x; i < nblocks; i += blockDim.x)
        sum += partials[i];
    __shared__ double sdata[DOT_TPB];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int s = DOT_TPB/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = sdata[0];
}

// Fused: alpha = rz/pAp, x += alpha*p, r -= alpha*Ap
__global__ void k_fused_alpha_xr(int n, const double* rz, const double* pAp,
                                  const double* p, const double* Ap,
                                  double* x, double* r)
{
    double alpha = *rz / *pAp;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = i; idx < n; idx += gridDim.x * blockDim.x) {
        x[idx] += alpha * p[idx];
        r[idx] -= alpha * Ap[idx];
    }
}

// Fused: z = inv_diag*r, partial dot(r,z), partial norm2(r)
__global__ void k_fused_precond_dot_norm(int n, const double* inv_diag,
                                          const double* r, double* z,
                                          double* dot_partials, double* norm_partials)
{
    __shared__ double sdot[DOT_TPB];
    __shared__ double snorm[DOT_TPB];
    int tid = threadIdx.x;
    int i = blockIdx.x * DOT_TPB + tid;
    double dsum = 0.0, nsum = 0.0;
    for (int idx = i; idx < n; idx += gridDim.x * DOT_TPB) {
        double ri = r[idx];
        double zi = inv_diag[idx] * ri;
        z[idx] = zi;
        dsum += ri * zi;
        nsum += ri * ri;
    }
    sdot[tid] = dsum;
    snorm[tid] = nsum;
    __syncthreads();
    for (int s = DOT_TPB/2; s > 0; s >>= 1) {
        if (tid < s) { sdot[tid] += sdot[tid+s]; snorm[tid] += snorm[tid+s]; }
        __syncthreads();
    }
    if (tid == 0) { dot_partials[blockIdx.x] = sdot[0]; norm_partials[blockIdx.x] = snorm[0]; }
}

__global__ void k_reduce_dot_norm(int nblocks, const double* dot_partials,
                                   const double* norm_partials,
                                   double* rz_new, double* rnorm_sq)
{
    double dsum = 0.0, nsum = 0.0;
    for (int i = threadIdx.x; i < nblocks; i += blockDim.x) {
        dsum += dot_partials[i]; nsum += norm_partials[i];
    }
    __shared__ double sd[DOT_TPB], sn[DOT_TPB];
    sd[threadIdx.x] = dsum; sn[threadIdx.x] = nsum;
    __syncthreads();
    for (int s = DOT_TPB/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { sd[threadIdx.x] += sd[threadIdx.x+s]; sn[threadIdx.x] += sn[threadIdx.x+s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *rz_new = sd[0]; *rnorm_sq = sn[0]; }
}

// Fused: beta = rz_new/rz, p = z + beta*p, rz = rz_new
__global__ void k_fused_beta_p(int n, double* rz, const double* rz_new,
                                const double* z, double* p)
{
    double beta = *rz_new / *rz;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = i; idx < n; idx += gridDim.x * blockDim.x)
        p[idx] = z[idx] + beta * p[idx];
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *rz = *rz_new;
}

__global__ void k_setOne(double* p) { *p = 1.0; }

// r = b - Ap (for warm start)
__global__ void k_r_eq_b_minus_Ap(int n, const double* b, const double* Ap, double* r)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = i; idx < n; idx += gridDim.x * blockDim.x)
        r[idx] = b[idx] - Ap[idx];
}

// y += x (in-place vector add)
__global__ void k_axpy_one(int n, const double* x, double* y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = i; idx < n; idx += gridDim.x * blockDim.x)
        y[idx] += x[idx];
}

// p = z (copy)
__global__ void k_copy(int n, const double* src, double* dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = i; idx < n; idx += gridDim.x * blockDim.x)
        dst[idx] = src[idx];
}

// =====================================================================
// PCG Workspace
// =====================================================================
typedef struct {
    double *r_d, *z_d, *p_d, *Ap_d;
    double *rz_d, *rz_new_d, *pAp_d;
    double *rnorm_sq_d;
    double *dot_partials_d, *norm_partials_d;
    double *bnorm_sq_h;
    int nblocks;
    int dim;
} PCGWorkspace;

static void pcg_workspace_init(PCGWorkspace* ws, int dim)
{
    ws->dim = dim;
    ws->nblocks = (dim + DOT_TPB - 1) / DOT_TPB;
    if (ws->nblocks > 1024) ws->nblocks = 1024;
    cudaMalloc(&ws->r_d,  dim*sizeof(double));
    cudaMalloc(&ws->z_d,  dim*sizeof(double));
    cudaMalloc(&ws->p_d,  dim*sizeof(double));
    cudaMalloc(&ws->Ap_d, dim*sizeof(double));
    cudaMalloc(&ws->rz_d,       sizeof(double));
    cudaMalloc(&ws->rz_new_d,   sizeof(double));
    cudaMalloc(&ws->pAp_d,      sizeof(double));
    cudaMalloc(&ws->rnorm_sq_d, sizeof(double));
    cudaMalloc(&ws->dot_partials_d,  ws->nblocks * sizeof(double));
    cudaMalloc(&ws->norm_partials_d, ws->nblocks * sizeof(double));
    cudaMallocHost(&ws->bnorm_sq_h, sizeof(double));
}

static void pcg_workspace_free(PCGWorkspace* ws)
{
    cudaFree(ws->r_d); cudaFree(ws->z_d);
    cudaFree(ws->p_d); cudaFree(ws->Ap_d);
    cudaFree(ws->rz_d); cudaFree(ws->rz_new_d); cudaFree(ws->pAp_d);
    cudaFree(ws->rnorm_sq_d);
    cudaFree(ws->dot_partials_d); cudaFree(ws->norm_partials_d);
    cudaFreeHost(ws->bnorm_sq_h);
}

// Helper: compute dot(a,b) into *result using fused partial+final
static inline void fused_dot(int n, int nblocks, const double* a, const double* b,
                              double* partials, double* result)
{
    k_dot_partial<<<nblocks, DOT_TPB>>>(n, a, b, partials);
    k_dot_final<<<1, DOT_TPB>>>(nblocks, partials, result);
}

// EHYB PCG solve — fused kernels, async pipeline, minimal CPU-GPU sync
static int pcg_solve(
    PCGWorkspace* ws,
    matrixEHYB* ehyb_d, int* biasIdxBlock_d,
    const double* inv_diag_d,
    const double* b_d, double* x_d,
    int max_iter, double tol, int warm_start, int conv_check_freq)
{
    int dim = ws->dim;
    int nb = ws->nblocks;
    int tpb = DOT_TPB;

    if (warm_start) {
        ehybSpMV(ehyb_d, biasIdxBlock_d, x_d, ws->Ap_d);
        k_r_eq_b_minus_Ap<<<nb, tpb>>>(dim, b_d, ws->Ap_d, ws->r_d);
    } else {
        k_copy<<<nb, tpb>>>(dim, b_d, ws->r_d);
        cudaMemset(x_d, 0, dim*sizeof(double));
    }

    k_fused_precond_dot_norm<<<nb, tpb>>>(dim, inv_diag_d, ws->r_d, ws->z_d,
                                           ws->dot_partials_d, ws->norm_partials_d);
    k_reduce_dot_norm<<<1, tpb>>>(nb, ws->dot_partials_d, ws->norm_partials_d,
                                   ws->rz_d, ws->rnorm_sq_d);
    k_copy<<<nb, tpb>>>(dim, ws->z_d, ws->p_d);

    fused_dot(dim, nb, b_d, b_d, ws->dot_partials_d, ws->rnorm_sq_d);
    cudaMemcpy(ws->bnorm_sq_h, ws->rnorm_sq_d, sizeof(double), cudaMemcpyDeviceToHost);
    double bnorm_sq = *ws->bnorm_sq_h;
    double tol_sq = tol * tol * bnorm_sq;

    // All iterations launched without CPU-GPU sync; only check convergence
    // every conv_check_freq iterations (single cudaMemcpy per batch).
    int iter = 0;
    while (iter < max_iter) {
        int batch = (conv_check_freq > 0) ? conv_check_freq : max_iter;
        if (iter + batch > max_iter) batch = max_iter - iter;

        // Fire batch iterations — all kernels queued to GPU, no sync
        for (int k = 0; k < batch; k++) {
            ehybSpMV(ehyb_d, biasIdxBlock_d, ws->p_d, ws->Ap_d);
            k_dot_partial<<<nb, tpb>>>(dim, ws->p_d, ws->Ap_d, ws->dot_partials_d);
            k_dot_final<<<1, tpb>>>(nb, ws->dot_partials_d, ws->pAp_d);
            k_fused_alpha_xr<<<nb, tpb>>>(dim, ws->rz_d, ws->pAp_d,
                                           ws->p_d, ws->Ap_d, x_d, ws->r_d);
            k_fused_precond_dot_norm<<<nb, tpb>>>(dim, inv_diag_d, ws->r_d, ws->z_d,
                                                   ws->dot_partials_d, ws->norm_partials_d);
            k_reduce_dot_norm<<<1, tpb>>>(nb, ws->dot_partials_d, ws->norm_partials_d,
                                           ws->rz_new_d, ws->rnorm_sq_d);
            k_fused_beta_p<<<nb, tpb>>>(dim, ws->rz_d, ws->rz_new_d, ws->z_d, ws->p_d);
        }
        iter += batch;

        // Single sync + convergence check per batch
        double rnorm_sq;
        cudaMemcpy(&rnorm_sq, ws->rnorm_sq_d, sizeof(double), cudaMemcpyDeviceToHost);
        if (rnorm_sq < tol_sq) break;
    }
    return iter;
}

// cuSPARSE PCG solve (comparison mode) — no CUDA graph (cuSPARSE has internal state)
static int pcg_solve_cusparse(
    PCGWorkspace* ws, CuSparseA* csA,
    const double* inv_diag_d,
    const double* b_d, double* x_d,
    int max_iter, double tol, int warm_start, int conv_check_freq)
{
    int dim = ws->dim;
    int nb = ws->nblocks;
    int tpb = DOT_TPB;

    if (warm_start) {
        cusparse_A_spmv(csA, x_d, ws->Ap_d);
        k_r_eq_b_minus_Ap<<<nb, tpb>>>(dim, b_d, ws->Ap_d, ws->r_d);
    } else {
        k_copy<<<nb, tpb>>>(dim, b_d, ws->r_d);
        cudaMemset(x_d, 0, dim*sizeof(double));
    }

    k_fused_precond_dot_norm<<<nb, tpb>>>(dim, inv_diag_d, ws->r_d, ws->z_d,
                                           ws->dot_partials_d, ws->norm_partials_d);
    k_reduce_dot_norm<<<1, tpb>>>(nb, ws->dot_partials_d, ws->norm_partials_d,
                                   ws->rz_d, ws->rnorm_sq_d);
    k_copy<<<nb, tpb>>>(dim, ws->z_d, ws->p_d);

    fused_dot(dim, nb, b_d, b_d, ws->dot_partials_d, ws->rnorm_sq_d);
    cudaMemcpy(ws->bnorm_sq_h, ws->rnorm_sq_d, sizeof(double), cudaMemcpyDeviceToHost);
    double bnorm_sq = *ws->bnorm_sq_h;
    double tol_sq = tol * tol * bnorm_sq;

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        cusparse_A_spmv(csA, ws->p_d, ws->Ap_d);
        fused_dot(dim, nb, ws->p_d, ws->Ap_d, ws->dot_partials_d, ws->pAp_d);
        k_fused_alpha_xr<<<nb, tpb>>>(dim, ws->rz_d, ws->pAp_d,
                                       ws->p_d, ws->Ap_d, x_d, ws->r_d);
        k_fused_precond_dot_norm<<<nb, tpb>>>(dim, inv_diag_d, ws->r_d, ws->z_d,
                                               ws->dot_partials_d, ws->norm_partials_d);
        k_reduce_dot_norm<<<1, tpb>>>(nb, ws->dot_partials_d, ws->norm_partials_d,
                                       ws->rz_new_d, ws->rnorm_sq_d);

        int do_check = (conv_check_freq <= 0) ||
                       ((iter+1) % conv_check_freq == 0) ||
                       (iter+1 >= max_iter);
        if (do_check) {
            double rnorm_sq;
            cudaMemcpy(&rnorm_sq, ws->rnorm_sq_d, sizeof(double), cudaMemcpyDeviceToHost);
            if (rnorm_sq < tol_sq) { ++iter; break; }
        }

        k_fused_beta_p<<<nb, tpb>>>(dim, ws->rz_d, ws->rz_new_d, ws->z_d, ws->p_d);
    }
    return iter;
}

// =====================================================================
// MAIN
// =====================================================================
int main(int argc, char* argv[])
{
    // --- CLI options ---
    const char* mesh_file = "../simScaleData/complicate/dataset/mesh/region1.mesh";
    const char* physics_file = "../simScaleData/complicate/dataset/physics/physics.yaml";
    bool use_p1 = true;  // default P1 like phase6_1/6_2
    int n_steps_override = -1;
    int deviceId = 0;
    bool use_cusparse = false;
    int conv_check_freq = 10;
    double tol = 1e-12;
    int max_cg_iter = 2000;
    const char* dump_file = "";
    const char* gko_format = "";

    OptionsParser args(argc, argv);
    args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
    args.AddOption(&physics_file, "-p", "--physics", "Physics YAML file.");
    args.AddOption(&use_p1, "-p1", "--p1", "-p2", "--p2", "Use P1 elements.");
    args.AddOption(&n_steps_override, "-s", "--steps", "Override number of steps.");
    args.AddOption(&deviceId, "-d", "--device", "GPU device ID.");
    args.AddOption(&use_cusparse, "-c", "--cusparse", "-ehyb", "--ehyb", "Use cuSPARSE instead of EHYB.");
    args.AddOption(&conv_check_freq, "-f", "--conv-freq", "CG convergence check frequency.");
    args.AddOption(&tol, "-t", "--tol", "CG tolerance.");
    args.AddOption(&max_cg_iter, "-i", "--max-iter", "Max CG iterations.");
    args.AddOption(&dump_file, "-o", "--dump",
                   "Write the final temperature (original ordering, raw doubles) to this file.");
#ifdef USE_GINKGO
    args.AddOption(&gko_format, "-g", "--ginkgo",
                   "Solve with Ginkgo CG + scalar Jacobi; the value is the operator format.");
#endif
    args.Parse();
    if (!args.Good()) { args.PrintUsage(std::cout); return 1; }
    const bool use_ginkgo = (gko_format[0] != '\0');

    r3_device_guard();
    cudaSetDevice(deviceId);

    printf("=================================================================\n");
    printf("Phase 6.3: End-to-End MFEM + GPU Heat Transfer\n");
    printf("=================================================================\n");
    printf("SpMV backend: %s\n", use_ginkgo ? "Ginkgo" : (use_cusparse ? "cuSPARSE CSR" : "EHYB"));
    printf("GPU device: %d\n\n", deviceId);

    GPUConfig gpuConfig = detectGPU(deviceId);
    printGPUInfo(&gpuConfig);

    // =====================================================================
    // PHASE 1: MFEM — Mesh loading + FE assembly (CPU)
    // =====================================================================
    printf("\n=== [CPU] MFEM Initialization ===\n");
    double t_mfem_start = get_time_ms();

    PhysicsParams phys;
    parsePhysicsYAML(physics_file, phys);

    int order = use_p1 ? 1 : 2;
    int n_steps = (n_steps_override > 0) ? n_steps_override : phys.n_steps;
    double dt = phys.dt;
    double theta = phys.theta;

    printf("  Material: rho=%.0f, k=%.1f, cp=%.0f\n", phys.rho, phys.k, phys.cp);
    printf("  BCs: Neumann q1=%.0f q2=%.0f, Robin h=%.0f T_amb=%.1f\n",
           phys.q1, phys.q2, phys.h, phys.T_amb);
    printf("  Time: %d steps, dt=%.1f s, total=%.1f s\n", n_steps, dt, n_steps*dt);
    printf("  Elements: P%d, theta=%.2f\n", order, theta);

    // Load mesh
    printf("\n  Loading mesh...\n");
    Mesh mesh(mesh_file, 1, 1);
    int dim = mesh.Dimension();
    printf("    %d vertices, %d elements, %d boundary elements\n",
           mesh.GetNV(), mesh.GetNE(), mesh.GetNBE());

    // FE space
    H1_FECollection fec(order, dim);
    FiniteElementSpace fespace(&mesh, &fec);
    int n_dofs = fespace.GetTrueVSize();
    printf("    DOFs: %d (%.3fM)\n", n_dofs, n_dofs/1e6);

    // Initial condition
    GridFunction u_gf(&fespace);
    ConstantCoefficient T_init_coeff(phys.T_init);
    u_gf.ProjectCoefficient(T_init_coeff);
    Vector u_init;
    u_gf.GetTrueDofs(u_init);

    // --- Matrix Assembly ---
    printf("\n  Assembling matrices...\n");
    Array<int> empty_ess;

    ConstantCoefficient one_c(1.0);
    BilinearForm M_form(&fespace);
    M_form.AddDomainIntegrator(new MassIntegrator(one_c));
    M_form.Assemble();
    SparseMatrix M_mat;
    M_form.FormSystemMatrix(empty_ess, M_mat);

    ConstantCoefficient alpha_c(phys.alpha);
    BilinearForm K_form(&fespace);
    K_form.AddDomainIntegrator(new DiffusionIntegrator(alpha_c));
    K_form.Assemble();
    SparseMatrix K_mat;
    K_form.FormSystemMatrix(empty_ess, K_mat);

    int max_bdr = mesh.bdr_attributes.Max();
    Array<int> robin_bdr(max_bdr); robin_bdr = 0; robin_bdr[2] = 1;

    ConstantCoefficient beta_c(phys.beta);
    BilinearForm Mb_form(&fespace);
    Mb_form.AddBoundaryIntegrator(new MassIntegrator(beta_c), robin_bdr);
    Mb_form.Assemble();
    Mb_form.Finalize();
    SparseMatrix& Mb = Mb_form.SpMat();

    // A = M + theta*dt*K + theta*dt*Mb
    SparseMatrix* A_ptr = Add(1.0, M_mat, theta*dt, K_mat);
    SparseMatrix* A_tmp = Add(1.0, *A_ptr, theta*dt, Mb);
    delete A_ptr; A_ptr = A_tmp;

    // B = M - (1-theta)*dt*K - (1-theta)*dt*Mb
    SparseMatrix* B_ptr = Add(1.0, M_mat, -(1.0-theta)*dt, K_mat);
    SparseMatrix* B_tmp = Add(1.0, *B_ptr, -(1.0-theta)*dt, Mb);
    delete B_ptr; B_ptr = B_tmp;

    printf("    A: %d x %d, nnz=%d\n", A_ptr->Height(), A_ptr->Width(), A_ptr->NumNonZeroElems());
    printf("    B: %d x %d, nnz=%d\n", B_ptr->Height(), B_ptr->Width(), B_ptr->NumNonZeroElems());

    // Neumann RHS (constant)
    Array<int> n1_bdr(max_bdr); n1_bdr = 0; n1_bdr[0] = 1;
    Array<int> n2_bdr(max_bdr); n2_bdr = 0; n2_bdr[1] = 1;
    LinearForm neumann_rhs(&fespace);
    ConstantCoefficient q1_c(phys.q1_diff), q2_c(phys.q2_diff);
    neumann_rhs.AddBoundaryIntegrator(new BoundaryLFIntegrator(q1_c), n1_bdr);
    neumann_rhs.AddBoundaryIntegrator(new BoundaryLFIntegrator(q2_c), n2_bdr);
    neumann_rhs.Assemble();

    // Compute Mb row sums for ambient temperature contribution
    Vector Mb_sum(n_dofs);
    Mb_sum = 0.0;
    for (int i = 0; i < Mb.Height(); i++) {
        const double* val = Mb.GetRowEntries(i);
        int nnz = Mb.RowSize(i);
        for (int j = 0; j < nnz; j++) Mb_sum[i] += val[j];
    }

    // Build rhs_const = dt * neumann + dt * T_amb * Mb_sum
    Vector rhs_const(n_dofs);
    for (int i = 0; i < n_dofs; i++)
        rhs_const[i] = dt * neumann_rhs[i] + dt * phys.T_amb * Mb_sum[i];

    double t_mfem_end = get_time_ms();
    printf("\n  MFEM setup time: %.1f ms\n", t_mfem_end - t_mfem_start);

    // =====================================================================
    // PHASE 2: Convert MFEM matrices to COO -> reorder -> EHYB (GPU)
    // =====================================================================
    printf("\n=== [CPU->GPU] Matrix Conversion & Preprocessing ===\n");
    double t_pre_start = get_time_ms();

    // Convert to COO
    matrixCOO cooA, cooB;
    mfemToCOO(*A_ptr, &cooA);
    mfemToCOO(*B_ptr, &cooB);
    printf("  Converted A,B to COO format\n");

    // EHYB params
    EHYBParams ehybParams = calculateEHYBParams(&gpuConfig, n_dofs);
    cooA.nParts = ehybParams.nParts;
    cooA.vectorCacheSize = ehybParams.vectorCacheSize;
    cooA.kernelPerPart = ehybParams.kernelPerPart;
    printf("  EHYB: nParts=%d, vectorCacheSize=%d\n", ehybParams.nParts, ehybParams.vectorCacheSize);

    // Reorder A (mt-metis)
    matrixReorder(&cooA);
    printf("  Matrix A reordered (mt-metis)\n");

    // Apply same reorder to B
    applyReorderToCOO(&cooB, cooA.reorderList);
    printf("  Applied reorderList to B\n");

    // Reorder vectors
    double* rhs_const_reorder = (double*)malloc(n_dofs * sizeof(double));
    double* T_reorder = (double*)malloc(n_dofs * sizeof(double));
    vectorReorder(n_dofs, rhs_const.GetData(), rhs_const_reorder, cooA.reorderList);
    vectorReorder(n_dofs, u_init.GetData(), T_reorder, cooA.reorderList);

    // Inverse diagonal of A (reordered)
    double* diagA_reorder = (double*)malloc(n_dofs * sizeof(double));
    vectorReorder(n_dofs, cooA.diag, diagA_reorder, cooA.reorderList);
    double* inv_diag_h = (double*)malloc(n_dofs * sizeof(double));
    for (int i = 0; i < n_dofs; i++)
        inv_diag_h[i] = (diagA_reorder[i] != 0.0) ? 1.0/diagA_reorder[i] : 1.0;
    free(diagA_reorder);

    // Setup EHYB for A
    matrixEHYB ehyb_d;
    int* biasIdxBlock_d = NULL;
    int sizeER = 0;
    ehybSetupDevice(&cooA, &ehyb_d, &biasIdxBlock_d, NULL, &sizeER);
    printf("  EHYB setup (A): done\n");

    // Setup cuSPARSE for B
    int *B_rowPtr, *B_colIdx; double* B_vals;
    coo_to_csr(&cooB, &B_rowPtr, &B_colIdx, &B_vals);
    CuSparseB csB;
    cusparse_B_init(&csB, B_rowPtr, B_colIdx, B_vals, n_dofs, cooB.totalNum);
    printf("  cuSPARSE setup (B): done\n");

    // cuSPARSE for A (comparison mode)
    CuSparseA csA;
    int *A_rowPtr = NULL, *A_colIdx = NULL; double* A_vals = NULL;
    if (use_cusparse || use_ginkgo) {
        coo_to_csr(&cooA, &A_rowPtr, &A_colIdx, &A_vals);
    }
    if (use_cusparse) {
        cusparse_A_init(&csA, A_rowPtr, A_colIdx, A_vals, n_dofs, cooA.totalNum);
        printf("  cuSPARSE setup (A): done\n");
    }

    double t_pre_end = get_time_ms();
    printf("  Preprocessing time: %.1f ms\n", t_pre_end - t_pre_start);

    // =====================================================================
    // PHASE 3: Upload vectors to GPU
    // =====================================================================
    printf("\n=== Uploading Vectors to GPU ===\n");
    double *T_d, *rhs_d, *rhs_const_d, *inv_diag_d;
    cudaMalloc(&T_d,         n_dofs*sizeof(double));
    cudaMalloc(&rhs_d,       n_dofs*sizeof(double));
    cudaMalloc(&rhs_const_d, n_dofs*sizeof(double));
    cudaMalloc(&inv_diag_d,  n_dofs*sizeof(double));

    cudaMemcpy(T_d,         T_reorder,         n_dofs*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(rhs_const_d, rhs_const_reorder, n_dofs*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(inv_diag_d,  inv_diag_h,        n_dofs*sizeof(double), cudaMemcpyHostToDevice);
    printf("  Uploaded T_init, rhs_const, inv_diag\n");

    // PCG workspace
    PCGWorkspace ws;
    pcg_workspace_init(&ws, n_dofs);

#ifdef USE_GINKGO
    GkoHeat* gk = NULL;
    int gko_not_converged = 0;
    if (use_ginkgo) {
        double t_g0 = get_time_ms();
        gk = gko_heat_init(n_dofs, cooA.totalNum, A_rowPtr, A_colIdx, A_vals,
                           gko_format, tol, max_cg_iter, rhs_d, T_d);
        printf("  Ginkgo setup: %.1f ms\n", get_time_ms() - t_g0);
    }
#endif

    // Record initial T range
    double T_min_init = u_init.Min(), T_max_init = u_init.Max();

    // Free host intermediates
    free(rhs_const_reorder); free(T_reorder); free(inv_diag_h);
    free(B_rowPtr); free(B_colIdx); free(B_vals);

    // =====================================================================
    // TIME-STEPPING LOOP — ALL ON GPU
    // =====================================================================
    printf("\n=== Time Integration (ALL ON GPU) ===\n");
    printf("  Steps: %d, dt=%.1f s, total=%.1f s\n", n_steps, dt, n_steps*dt);
    printf("  Initial T: [%.2f, %.2f] C\n\n", T_min_init, T_max_init);

    cudaDeviceSynchronize();

    cudaEvent_t sim_start, sim_stop;
    cudaEventCreate(&sim_start); cudaEventCreate(&sim_stop);
    cudaEvent_t ev_rhs_s, ev_rhs_e, ev_pcg_s, ev_pcg_e;
    cudaEventCreate(&ev_rhs_s); cudaEventCreate(&ev_rhs_e);
    cudaEventCreate(&ev_pcg_s); cudaEventCreate(&ev_pcg_e);
    float rhs_accum_ms = 0, pcg_accum_ms = 0;

    cudaEventRecord(sim_start);

    int total_cg_iters = 0;
    int rhs_nb = (n_dofs + DOT_TPB - 1) / DOT_TPB;

    for (int step = 1; step <= n_steps; step++) {
        cudaEventRecord(ev_rhs_s);

        // rhs = B * T
        cusparse_B_spmv(&csB, T_d, rhs_d);

        // rhs += rhs_const
        k_axpy_one<<<rhs_nb, DOT_TPB>>>(n_dofs, rhs_const_d, rhs_d);

        cudaEventRecord(ev_rhs_e);

        // PCG: A * T_new = rhs
        cudaEventRecord(ev_pcg_s);

        int cg_iters;
#ifdef USE_GINKGO
        if (use_ginkgo) {
            // same cold start as pcg_solve in the first step, warm start afterwards
            if (step == 1) cudaMemset(T_d, 0, n_dofs*sizeof(double));
            int conv = 0;
            cg_iters = gko_heat_solve(gk, &conv);
            if (!conv) gko_not_converged++;
        } else
#endif
        if (use_cusparse) {
            cg_iters = pcg_solve_cusparse(&ws, &csA, inv_diag_d,
                                           rhs_d, T_d, max_cg_iter, tol,
                                           step > 1, conv_check_freq);
        } else {
            cg_iters = pcg_solve(&ws, &ehyb_d, biasIdxBlock_d, inv_diag_d,
                                  rhs_d, T_d, max_cg_iter, tol,
                                  step > 1, conv_check_freq);
        }
        total_cg_iters += cg_iters;

        cudaEventRecord(ev_pcg_e);
        cudaEventSynchronize(ev_pcg_e);

        { float ms; cudaEventElapsedTime(&ms, ev_rhs_s, ev_rhs_e); rhs_accum_ms += ms; }
        { float ms; cudaEventElapsedTime(&ms, ev_pcg_s, ev_pcg_e); pcg_accum_ms += ms; }

        if (step <= 2 || step % 10 == 0 || step == n_steps) {
            printf("  Step %3d/%d, t=%6.1f s, CG iters=%3d\n",
                   step, n_steps, step*dt, cg_iters);
        }
    }

    cudaEventRecord(sim_stop);
    cudaEventSynchronize(sim_stop);
    float sim_time_ms;
    cudaEventElapsedTime(&sim_time_ms, sim_start, sim_stop);

    // =====================================================================
    // Download results
    // =====================================================================
    printf("\n=== Downloading Results ===\n");
    double* T_result_reorder = (double*)malloc(n_dofs * sizeof(double));
    double* T_result         = (double*)malloc(n_dofs * sizeof(double));
    cudaMemcpy(T_result_reorder, T_d, n_dofs*sizeof(double), cudaMemcpyDeviceToHost);
    vectorRecover(n_dofs, T_result_reorder, T_result, cooA.reorderList);

    double T_min = T_result[0], T_max = T_result[0];
    for (int i = 1; i < n_dofs; i++) {
        if (T_result[i] < T_min) T_min = T_result[i];
        if (T_result[i] > T_max) T_max = T_result[i];
    }

    if (dump_file[0] != '\0') {
        FILE* fd = fopen(dump_file, "wb");
        if (!fd) { printf("  ERROR: cannot write %s\n", dump_file); return 1; }
        fwrite(T_result, sizeof(double), n_dofs, fd);
        fclose(fd);
        printf("  Final temperature written to %s (%d doubles)\n", dump_file, n_dofs);
    }

    // =====================================================================
    // Summary
    // =====================================================================
    printf("\n=================================================================\n");
    printf("SIMULATION COMPLETE — Phase 6.3 (End-to-End)\n");
    printf("=================================================================\n");
    printf("  Backend: %s\n", use_ginkgo ? "Ginkgo" : (use_cusparse ? "cuSPARSE CSR" : "EHYB"));
    printf("  cuSPARSE config: %s, preprocess total %.3f ms\n",
           r3_alg().name, r3_preprocess_total_ms());
#ifdef USE_GINKGO
    if (use_ginkgo) printf("  Ginkgo steps not converged: %d\n", gko_not_converged);
#endif
    printf("  Mesh: %s\n", mesh_file);
    printf("  DOFs: %d, P%d elements\n", n_dofs, order);
    printf("  Steps: %d, dt=%.1f s, total=%.1f s physics time\n",
           n_steps, dt, n_steps*dt);
    printf("  Final temperature: [%.4f, %.4f] C\n", T_min, T_max);
    printf("  Total CG iterations: %d (avg %.1f/step)\n",
           total_cg_iters, (double)total_cg_iters/n_steps);
    printf("\n--- Timing ---\n");
    printf("  MFEM setup (mesh+assembly): %.1f ms\n", t_mfem_end - t_mfem_start);
    printf("  Preprocessing (reorder+EHYB): %.1f ms\n", t_pre_end - t_pre_start);
    printf("  GPU simulation: %.2f ms (%.4f ms/step)\n",
           sim_time_ms, sim_time_ms / n_steps);
    printf("  Total wall time: %.1f ms\n",
           (t_mfem_end - t_mfem_start) + (t_pre_end - t_pre_start) + sim_time_ms);
    printf("\n--- GPU Time Breakdown ---\n");
    printf("  RHS (B*T + c):   %8.2f ms (%5.1f%%)\n", rhs_accum_ms,
           100.0*rhs_accum_ms/sim_time_ms);
    printf("  PCG solve:       %8.2f ms (%5.1f%%)\n", pcg_accum_ms,
           100.0*pcg_accum_ms/sim_time_ms);
    float other = sim_time_ms - rhs_accum_ms - pcg_accum_ms;
    printf("  Other overhead:  %8.2f ms (%5.1f%%)\n", other,
           100.0*other/sim_time_ms);
    printf("=================================================================\n");

    // Validation
    printf("\n=== Validation ===\n");
    printf("  Expected (Phase 5/6.1/6.2, P1, 20 steps): T = [20.16, 37.15] C\n");
    printf("  Got:                                        T = [%.2f, %.2f] C\n", T_min, T_max);
    if (n_steps == 20 && fabs(dt - 5.0) < 0.1 && use_p1) {
        double err_min = fabs(T_min - 20.16);
        double err_max = fabs(T_max - 37.15);
        if (err_min < 0.1 && err_max < 0.1)
            printf("  PASSED (within 0.1 C of reference)\n");
        else
            printf("  CHECK: diff = [%.4f, %.4f] C\n", err_min, err_max);
    }

    // Cleanup
    free(T_result_reorder); free(T_result);
    cudaFree(T_d); cudaFree(rhs_d); cudaFree(rhs_const_d); cudaFree(inv_diag_d);
    pcg_workspace_free(&ws);
    ehybFreeDevice(&ehyb_d, biasIdxBlock_d);
    cusparse_B_free(&csB);
    if (use_cusparse) {
        cusparse_A_free(&csA);
    }
    if (use_cusparse || use_ginkgo) {
        free(A_rowPtr); free(A_colIdx); free(A_vals);
    }
#ifdef USE_GINKGO
    if (gk) gko_heat_free(gk);
#endif
    freeCOO(&cooA); freeCOO(&cooB);
    delete A_ptr; delete B_ptr;
    cudaEventDestroy(sim_start); cudaEventDestroy(sim_stop);
    cudaEventDestroy(ev_rhs_s); cudaEventDestroy(ev_rhs_e);
    cudaEventDestroy(ev_pcg_s); cudaEventDestroy(ev_pcg_e);

    return 0;
}
