#ifndef KERNEL_H
#define KERNEL_H

#include <stdlib.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
//#include <mpi.h>

#include <cublas_v2.h>
#include <cusparse_v2.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include "spmv.h"
#include "arch_config.h"
#define warpSize     32
#define smSize       PRESET_SM_COUNT         // compile-time SM count (see arch_config.h)
#define smSize2      PRESET_SM_COUNT
#define maxSharedMem PRESET_SHARED_MEM_PER_SM  // compile-time max shared mem per SM

const int threadELL = 1024;
const int warpPerBlock = threadELL/warpSize;
const int elementSize = 8; //if single precision, 4, if higher precision, 8

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}


extern "C"
void initialize_all(const int dimension, double *pk_d, double *bp_d, double *x, double *zk, const double *vector_in_d);
void initialize_bp(int num, double *x);
void initialize_r(int num, double *rk, double *vector_in);
void myxpy(const int dimension, double gamak, const double *x, double *y);

//void matrixVectorEHYB_NC(matrixEHYB* inputMatrix,
//		//int16_t* biasIdxBlock_d,
//		double* vector_in_d,
//		double* vector_out_d);

void matrixVectorEHYB(matrixEHYB* inputMatrix,
		//int16_t* biasIdxBlock_d,
		double* vector_in_d,
		double* vector_out_d);

void matrixVectorEHYB_small(matrixEHYB* inputMatrix_d,
		int* biasIdxBlock_d,
		double* vectorIn_d,
		double* vectorOut_d);

// Float EHYB SpMV launcher
void matrixVectorEHYBf(matrixEHYBf* inputMatrix_d,
		float* vectorIn_d,
		float* vectorOut_d);

// Diagonal preconditioner: z[i] = r[i] * inv_diag[i]  (fused copy+scale)
void applyDiagScale(int n, const double* inv_diag_d, const double* r_d, double* z_d);

// In-place diagonal scale: y[i] *= inv_diag[i]
void applyDiagPrecond(int n, const double* inv_diag_d, double* y_d);

// Float diagonal preconditioner: z[i] = r[i] * inv_diag[i]
void applyDiagScaleF(int n, const float* inv_diag_d, const float* r_d, float* z_d);

#endif
