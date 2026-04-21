// gpu_detect.cu — Runtime GPU Detection and Configuration
// Phase 6.2 GPU_testbench

#include "gpu_detect.h"
#include <stdio.h>
#include <cstring>

GPUConfig detectGPU(int deviceId)
{
    GPUConfig config;
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, deviceId);

    if (err != cudaSuccess) {
        fprintf(stderr, "Error detecting GPU: %s\n", cudaGetErrorString(err));
        config.smCount = 0;
        config.computeCapability = 0;
        return config;
    }

    config.smCount = prop.multiProcessorCount;
    config.computeCapability = prop.major * 10 + prop.minor;
    config.maxSharedMemPerBlock = prop.sharedMemPerBlock;
    config.sharedMemPerMultiprocessor = prop.sharedMemPerMultiprocessor;
    config.maxThreadsPerBlock = prop.maxThreadsPerBlock;
    config.major = prop.major;
    config.minor = prop.minor;
    config.totalGlobalMem = prop.totalGlobalMem;
    config.memoryClockRate = prop.memoryClockRate;
    config.memoryBusWidth = prop.memoryBusWidth;

    strncpy(config.deviceName, prop.name, 255);
    config.deviceName[255] = '\0';

    // Detect architecture class
    if (config.computeCapability >= 90) {
        config.archClass = ARCH_HOPPER;
    } else if (config.computeCapability >= 89) {
        config.archClass = ARCH_ADA;
    } else if (config.computeCapability >= 80) {
        config.archClass = ARCH_AMPERE;
    } else if (config.computeCapability >= 70) {
        config.archClass = ARCH_VOLTA;
    } else {
        config.archClass = ARCH_OLDER;
    }

    return config;
}

cudaError_t configureSharedMemory(const void* kernel, size_t sharedMemSize)
{
    // For Ada (sm_89) and Hopper (sm_90), can configure up to 100KB+ shared memory
    cudaError_t err = cudaFuncSetAttribute(kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            sharedMemSize);
    return err;
}

void printGPUInfo(const GPUConfig *config)
{
    printf("=================================================================\n");
    printf("GPU Detection Results\n");
    printf("=================================================================\n");
    printf("Device Name:          %s\n", config->deviceName);
    printf("Compute Capability:   sm_%d%d\n", config->major, config->minor);
    printf("SM Count:             %d\n", config->smCount);
    printf("Max Threads/Block:    %d\n", config->maxThreadsPerBlock);
    printf("Shared Mem/Block:      %.2f KB (default)\n", config->maxSharedMemPerBlock / 1024.0);
    printf("Shared Mem/SM:         %.2f KB\n", config->sharedMemPerMultiprocessor / 1024.0);
    printf("Global Memory:         %.2f GB\n", config->totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Memory Clock:          %d MHz\n", config->memoryClockRate / 1000);
    printf("Memory Bus Width:      %d bits\n", config->memoryBusWidth);

    const char* archName;
    switch (config->archClass) {
        case ARCH_HOPPER: archName = "Hopper (H100/H200)"; break;
        case ARCH_ADA:    archName = "Ada Lovelace (RTX 40/6000 Ada)"; break;
        case ARCH_AMPERE: archName = "Ampere (A100)"; break;
        case ARCH_VOLTA:  archName = "Volta (V100)"; break;
        default:          archName = "Older/Unknown"; break;
    }
    printf("Architecture Class:    %s\n", archName);
    printf("=================================================================\n");
}

int validateGPU(const GPUConfig *config)
{
    if (config->computeCapability < 70) {
        fprintf(stderr, "WARNING: GPU compute capability sm_%d%d is below recommended sm_70\n",
                config->major, config->minor);
        fprintf(stderr, "         EHYB may not perform optimally on this device.\n");
        return 0;
    }
    return 1;
}

// Calculate optimal EHYB parameters based on GPU config
EHYBParams calculateEHYBParams(const GPUConfig *config, int matrixDim)
{
    EHYBParams params;

    // Base thread count for ELL blocks
    params.threadELL = 1024;
    params.warpSz = 32;
    params.warpsPerBlock = params.threadELL / params.warpSz;

    // Partition count based on SM count
    params.smCount = config->smCount;

    // Shared memory allocation strategy:
    // Goal: Maximize occupancy by allowing multiple blocks per SM
    // Target: 3-4 blocks per SM for good occupancy

    // Use the per-SM shared memory to determine max configurable per block
    // A100 (Ampere): 164KB per SM, max ~163KB per block
    // Ada (sm_89):   100KB per SM
    // Hopper (sm_90): 228KB per SM
    size_t maxSharedMemTotal = config->sharedMemPerMultiprocessor;
    // The max configurable per block is typically (sharedMemPerSM - 1KB) for driver overhead
    size_t maxSharedMemPerBlock = maxSharedMemTotal - 1024;

    // Partitioning strategy:
    // nParts = partFactor * smCount (always a multiple of SM count)
    // Find the smallest partFactor (starting from 1) where
    // vectorCacheSize * sizeof(double) fits under maxSharedMemPerBlock
    int partFactor = 1;
    int vectorCacheSize;

    do {
        vectorCacheSize = (int)ceil((double)matrixDim / (partFactor * params.smCount * params.threadELL)) * params.threadELL;
        if (vectorCacheSize * sizeof(double) <= maxSharedMemPerBlock) {
            break;  // Smallest multiplier that fits
        }
        partFactor++;
    } while (partFactor < 20);

    params.vectorCacheSize = (uint16_t)vectorCacheSize;
    params.nParts = partFactor * params.smCount;
    params.kernelPerPart = 1;

    // For smaller matrices, can have multiple kernels per partition
    if (params.nParts <= params.smCount / 2) {
        // Adjust for better utilization
        int kArray[4] = {8, 5, 4, 2};
        for (int i = 0; i < 4; i++) {
            params.kernelPerPart = kArray[i];
            params.vectorCacheSize = params.kernelPerPart *
                (int)ceil((double)matrixDim / (params.smCount * params.threadELL)) * params.threadELL;
            if (params.vectorCacheSize * sizeof(double) <= maxSharedMemPerBlock) {
                break;
            }
        }
        params.nParts = params.smCount / params.kernelPerPart;
    }

    params.sharedMemLimit = maxSharedMemPerBlock;

    return params;
}