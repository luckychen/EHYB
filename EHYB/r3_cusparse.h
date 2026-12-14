// r3_cusparse.h — one place that selects the cuSPARSE SpMV algorithm for the
// application baselines, runs cusparseSpMV_preprocess once per operator, and guards the device.
//
// Compile-checked with nvcc 12.9.86. Both applications include it through -I../EHYB.
//
// Environment variable R3_CUSPARSE_ALG, read once per process:
//   (unset) or default   CUSPARSE_SPMV_ALG_DEFAULT, no preprocessing   = the submitted programs
//   alg1                 CUSPARSE_SPMV_CSR_ALG1,    no preprocessing
//   alg2                 CUSPARSE_SPMV_CSR_ALG2,    no preprocessing
//   alg1_pre             CUSPARSE_SPMV_CSR_ALG1  +  cusparseSpMV_preprocess once per operator
//   alg2_pre             CUSPARSE_SPMV_CSR_ALG2  +  cusparseSpMV_preprocess once per operator
//
// cuSPARSE contract (CUDA 12.9 documentation of cusparseSpMV_preprocess):
// after cusparseSpMV_preprocess, alpha, beta, vecX, vecY and the VALUES of the matrix may change;
// the indices, the descriptor and the buffer must stay. So: preprocess once per operator, never
// again, also not after the CFD matrix values are reassembled.
#ifndef R3_CUSPARSE_H
#define R3_CUSPARSE_H

#include <cuda_runtime.h>
#include <cusparse.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct R3Alg {
    cusparseSpMVAlg_t alg;
    int pre;
    const char* name;
};

static inline const R3Alg& r3_alg()
{
    static R3Alg a = {CUSPARSE_SPMV_ALG_DEFAULT, 0, "default"};
    static int done = 0;
    if (!done) {
        done = 1;
        const char* e = getenv("R3_CUSPARSE_ALG");
        if (e == NULL || e[0] == '\0' || strcmp(e, "default") == 0) {
            // keep the submitted configuration
        } else if (strcmp(e, "alg1") == 0) {
            a.alg = CUSPARSE_SPMV_CSR_ALG1; a.pre = 0; a.name = "alg1";
        } else if (strcmp(e, "alg2") == 0) {
            a.alg = CUSPARSE_SPMV_CSR_ALG2; a.pre = 0; a.name = "alg2";
        } else if (strcmp(e, "alg1_pre") == 0) {
            a.alg = CUSPARSE_SPMV_CSR_ALG1; a.pre = 1; a.name = "alg1_pre";
        } else if (strcmp(e, "alg2_pre") == 0) {
            a.alg = CUSPARSE_SPMV_CSR_ALG2; a.pre = 1; a.name = "alg2_pre";
        } else {
            fprintf(stderr, "R3: unknown R3_CUSPARSE_ALG='%s' "
                            "(use default, alg1, alg2, alg1_pre, alg2_pre)\n", e);
            exit(2);
        }
        printf("R3 cuSPARSE config: %s (algorithm enum %d, preprocess %d)\n",
               a.name, (int)a.alg, a.pre);
    }
    return a;
}

// Device guard (optional check of the GPU that is used). Call it once, as the first
// CUDA-related statement of main(), before cudaSetDevice. It prints the UUID of logical device 0.
// If the environment variable R3_EXPECT_UUID is set, the process must see exactly one device and
// its UUID must be equal to R3_EXPECT_UUID; otherwise the process exits with status 3 before it
// creates a context on any GPU (cudaGetDeviceCount / cudaGetDeviceProperties create none).
static inline void r3_device_guard()
{
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    cudaDeviceProp p;
    char uuid[64] = "unknown";
    const char* name = "none";
    if (ndev > 0 && cudaGetDeviceProperties(&p, 0) == cudaSuccess) {
        const unsigned char* b = (const unsigned char*)p.uuid.bytes;
        snprintf(uuid, sizeof(uuid),
                 "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                 b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                 b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
        name = p.name;
    }
    printf("R3 device: %s (%s), visible devices: %d\n", uuid, name, ndev);
    const char* e = getenv("R3_EXPECT_UUID");
    if (e != NULL && e[0] != '\0') {
        if (ndev != 1 || strcmp(e, uuid) != 0) {
            fprintf(stderr, "R3 DEVICE GUARD FAILED: expected exactly one device with UUID %s\n", e);
            exit(3);
        }
    }
}

// The algorithm to pass to cusparseSpMV_bufferSize, cusparseSpMV_preprocess and cusparseSpMV.
#define R3_SPMV_ALG (r3_alg().alg)

static inline double& r3_preprocess_total_ms()
{
    static double total = 0.0;
    return total;
}

// Run cusparseSpMV_preprocess for one operator if the selected configuration asks for it.
// Call it once, right after the SpMV buffer of this operator has been allocated.
//
//   h              cuSPARSE handle used for this operator's SpMV calls
//   A, vx, vy      the operator's matrix and dense-vector descriptors
//   n_rows, n_cols matrix dimensions (vy has n_rows entries, vx has n_cols entries)
//   buffer         the SpMV buffer of this operator (may be NULL if its size is 0)
//   keep_x, keep_y device pointers that the vector descriptors must point to afterwards, or NULL
//                  when every SpMV call sets the pointers itself with cusparseDnVecSetValues
//   label          short operator name for the log line
//
// The descriptors are pointed at two zero-filled scratch vectors for the call (several
// descriptors in the applications are created with a null or temporary pointer).
static inline void r3_preprocess(cusparseHandle_t h, cusparseSpMatDescr_t A,
                                 cusparseDnVecDescr_t vx, cusparseDnVecDescr_t vy,
                                 int n_rows, int n_cols, void* buffer,
                                 double* keep_x, double* keep_y, const char* label)
{
    const R3Alg& a = r3_alg();
    if (!a.pre) return;

    double *sx = NULL, *sy = NULL;
    if (cudaMalloc(&sx, (size_t)n_cols * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&sy, (size_t)n_rows * sizeof(double)) != cudaSuccess) {
        fprintf(stderr, "R3 preprocess %s: scratch allocation failed\n", label);
        exit(3);
    }
    cudaMemset(sx, 0, (size_t)n_cols * sizeof(double));
    cudaMemset(sy, 0, (size_t)n_rows * sizeof(double));
    cusparseDnVecSetValues(vx, sx);
    cusparseDnVecSetValues(vy, sy);

    const double one = 1.0, zero = 0.0;
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    cusparseStatus_t st = cusparseSpMV_preprocess(h, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                  &one, A, vx, &zero, vy,
                                                  CUDA_R_64F, a.alg, buffer);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    if (st != CUSPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "R3 preprocess %s: cusparseSpMV_preprocess failed with status %d\n",
                label, (int)st);
        exit(3);
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r3_preprocess_total_ms() += ms;
    printf("R3 preprocess %-8s %10.3f ms\n", label, ms);

    if (keep_x) cusparseDnVecSetValues(vx, keep_x);
    if (keep_y) cusparseDnVecSetValues(vy, keep_y);
    cudaFree(sx);
    cudaFree(sy);
}

#endif
