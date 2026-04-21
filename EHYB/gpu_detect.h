// gpu_detect.h — Runtime GPU Detection and Configuration
// Phase 6.2 GPU_testbench

#ifndef GPU_DETECT_H
#define GPU_DETECT_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

typedef enum {
    ARCH_OLDER = 0,
    ARCH_VOLTA = 70,   // V100
    ARCH_AMPERE = 80,  // A100
    ARCH_ADA = 89,     // RTX 6000 Ada, RTX 4090
    ARCH_HOPPER = 90   // H100, H200
} GPUArchClass;

typedef struct {
    int smCount;                      // Number of SMs
    int computeCapability;            // e.g., 89 for sm_89
    int major, minor;                 // Compute capability breakdown
    size_t maxSharedMemPerBlock;      // Default shared memory per block
    size_t sharedMemPerMultiprocessor;
    int maxThreadsPerBlock;
    char deviceName[256];
    size_t totalGlobalMem;
    int memoryClockRate;
    int memoryBusWidth;
    GPUArchClass archClass;
} GPUConfig;

typedef struct {
    int smCount;              // Effective SM count for partitioning
    int nParts;               // Number of partitions
    uint16_t vectorCacheSize; // Vector cache size per partition
    int kernelPerPart;        // Kernels per partition
    int threadELL;            // Threads per ELL block
    int warpSz;               // Warp size (32) - renamed to avoid kernel.h macro conflict
    int warpsPerBlock;        // Warps per block
    size_t sharedMemLimit;    // Configured max shared memory - renamed to avoid macro
} EHYBParams;

// Detect GPU and return configuration
// Call this once at program startup
GPUConfig detectGPU(int deviceId);

// Configure shared memory for a kernel (if >48KB needed)
// Call before launching EHYB kernels
cudaError_t configureSharedMemory(const void* kernel, size_t sharedMemSize);

// Print GPU info for debugging/logging
void printGPUInfo(const GPUConfig *config);

// Validate GPU is suitable for EHYB
// Returns 1 if OK, 0 if below recommended spec
int validateGPU(const GPUConfig *config);

// Calculate optimal EHYB parameters for given matrix size
EHYBParams calculateEHYBParams(const GPUConfig *config, int matrixDim);

#endif // GPU_DETECT_H