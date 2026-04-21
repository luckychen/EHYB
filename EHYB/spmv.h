#ifndef SPMV_H
#define SPMV_H

#include <omp.h>
#include <stdint.h>

typedef struct _cb{
	bool PRECOND;
	bool GPU;
	bool RODR;
	bool CACHE;
	bool BLOCK;
	bool FACT;
	bool SORT;
}cb_s;

typedef struct _matrixCOO{
    int totalNum;
    int dimension;                 
    int maxCol;
	int nParts;
	uint16_t vectorCacheSize;
	int16_t kernelPerPart;
    int* rowIdx;                 
    int* numInRow;
    int* numInRow2;//"real" numInRow for vetex goto blockELL
    int* I;
    int* J;
    double* V;
    double* diag;
	int* partBoundary;
	int* reorderList;
    int* origFlatIdx;  // origFlatIdx[new_flat] = original_flat, set by matrixReorder
}matrixCOO;

typedef struct _matrixEHYB{
	int dimension;
	int	nParts;
	int16_t vectorCacheSize;
	int	kernelPerPart;
	int	numOfRowER;
	int* warpIdxER_d;
	//int	threadSizeER;
	//int	blockSizeER;
	int* reorderList;
	int* reorderListER;
	int16_t* widthVecBlockELL;
	int* biasVecBlockELL;
	int16_t* colBlockELL;
	double* valBlockELL;
	int* partBoundary;
	int16_t* widthVecER;
	int* rowVecER;
	int* biasVecER; 
	int* colER;
	double* valER;
	double* outER;
}matrixEHYB;

// Float variant of matrixEHYB — same layout but float for value fields.
// Column indices (int16_t colBlockELL, int colER) are shared-type and kept int.
typedef struct _matrixEHYBf{
	int dimension;
	int	nParts;
	int16_t vectorCacheSize;
	int	kernelPerPart;
	int	numOfRowER;
	int* warpIdxER_d;
	int* reorderList;
	int* reorderListER;
	int16_t* widthVecBlockELL;
	int* biasVecBlockELL;
	int16_t* colBlockELL;
	float* valBlockELL;
	int* partBoundary;
	int16_t* widthVecER;
	int* rowVecER;
	int* biasVecER;
	int* colER;
	float* valER;
	float* outER;
}matrixEHYBf;

inline void init_cb(cb_s* in_s)
{
	in_s->PRECOND = false;
    in_s->GPU = false;
    in_s->RODR = true; 
    in_s->BLOCK = true;
    in_s->CACHE = true;
	in_s->FACT = true;
}

extern "C"
void spmvGPuEHYB(matrixCOO* localMatrix,
		const double* vectorIn, double* vectorOut,
		const int MAXIter, int* realIter);

// Get EHYB timing results (call after spmvGPuEHYB)
extern "C" double getEHYB_TimeMs();
extern "C" double getEHYB_GFLOPS();
extern "C" void setEHYB_TimeMs(double v);
extern "C" void setEHYB_GFLOPS(double v);

// Float (FP32) EHYB SpMV — converts double EHYB to float on-device
extern "C"
void spmvGPuEHYBf(matrixCOO* localMatrix,
		const double* vectorIn, double* vectorOut,
		const int MAXIter, int* realIter);

extern "C" double getEHYBf_TimeMs();
extern "C" double getEHYBf_GFLOPS();
extern "C" void setEHYBf_TimeMs(double v);
extern "C" void setEHYBf_GFLOPS(double v);

// Refactored EHYB device API for reuse across PCG iterations
// Setup: COO -> EHYB conversion + GPU upload. biasIdxBlock_d_out is NULL
// for large-matrix path (nParts > smSize/2), allocated otherwise.
extern "C"
void ehybSetupDevice(matrixCOO* coo, matrixEHYB* ehyb_d,
                     int** biasIdxBlock_d_out,
                     int* sizeBlockELL_out, int* sizeER_out);

// Single SpMV: resets warpIdxER counter then calls matrixVectorEHYB[_small]
extern "C"
void ehybSpMV(matrixEHYB* ehyb_d, int* biasIdxBlock_d,
              double* x_d, double* y_d);

// Free all device-side EHYB data allocated by ehybSetupDevice
extern "C"
void ehybFreeDevice(matrixEHYB* ehyb_d, int* biasIdxBlock_d);

// Float EHYB device API (parallel to double API above)
extern "C"
void ehybSetupDeviceF(matrixCOO* coo, matrixEHYBf* ehyb_d);

extern "C"
void ehybSpMVf(matrixEHYBf* ehyb_d, float* x_d, float* y_d);

extern "C"
void ehybFreeDeviceF(matrixEHYBf* ehyb_d);

void solverGPuUnprecondCUSPARSE(matrixCOO* localMatrix,
		const double *vector_in, double *vector_out,
		const int MAXIter);

void spmvGeneric(matrixCOO* localMatrix,
		const double *vector_in, double *vector_out,
		const int MAXIter);
#endif

