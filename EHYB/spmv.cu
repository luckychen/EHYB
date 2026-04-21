// spmv.cu — EHYB SpMV Implementation (minimal version for testbench)
// Adapted from EHYB_SPMV_GPU/spmv.cu

#include "kernel.h"
#include "spmv.h"
#include "convert.h"
#include "reordering.h"

static void cudaMallocTransDataEHYB(matrixEHYB* localMatrix, matrixEHYB* localMatrix_d,
		const int sizeBlockELL, const int sizeER)
{
	localMatrix_d->dimension = localMatrix->dimension;
	localMatrix_d->kernelPerPart = localMatrix->kernelPerPart;
	localMatrix_d->numOfRowER = localMatrix->numOfRowER;
	localMatrix_d->nParts = localMatrix->nParts;
	localMatrix_d->vectorCacheSize = localMatrix->vectorCacheSize;

	int blockNumER = (int)ceil(((double) localMatrix->numOfRowER)/warpSize);
	int warpIdxER = 0;
	int blockPerPart = (localMatrix->vectorCacheSize/warpSize);

    cudaMalloc((void **) &(localMatrix_d->warpIdxER_d), sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->outER), localMatrix_d->numOfRowER*sizeof(double));
    cudaMalloc((void **) &(localMatrix_d->biasVecBlockELL), localMatrix->nParts*blockPerPart*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->widthVecBlockELL), localMatrix->nParts*blockPerPart*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->partBoundary), (localMatrix->nParts+1)*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->valBlockELL), sizeBlockELL*sizeof(double));
    cudaMalloc((void **) &(localMatrix_d->colBlockELL), sizeBlockELL*sizeof(int16_t));

    cudaMalloc((void **) &(localMatrix_d->rowVecER), localMatrix_d->numOfRowER*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->biasVecER), blockNumER*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->widthVecER), blockNumER*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->colER), sizeER*sizeof(int));
    cudaMalloc((void **) &(localMatrix_d->valER), sizeER*sizeof(double));

    cudaMemcpy(localMatrix_d->warpIdxER_d, &warpIdxER, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->biasVecBlockELL, localMatrix->biasVecBlockELL, localMatrix->nParts*blockPerPart*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->widthVecBlockELL, localMatrix->widthVecBlockELL, localMatrix->nParts*blockPerPart*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->partBoundary, localMatrix->partBoundary, (localMatrix->nParts+1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->valBlockELL, localMatrix->valBlockELL, sizeBlockELL*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->colBlockELL, localMatrix->colBlockELL, sizeBlockELL*sizeof(int16_t), cudaMemcpyHostToDevice);

    cudaMemcpy(localMatrix_d->rowVecER, localMatrix->rowVecER, localMatrix_d->numOfRowER*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->biasVecER, localMatrix->biasVecER, blockNumER*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->widthVecER, localMatrix->widthVecER, blockNumER*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->colER, localMatrix->colER, sizeER*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(localMatrix_d->valER, localMatrix->valER, sizeER*sizeof(double), cudaMemcpyHostToDevice);
}

extern "C"
void spmvGPuEHYB(matrixCOO* localMatrix,
		const double *vectorIn, double *vectorOut,
		const int MAXIter, int *realIter)
{
	int sizeBlockELL, sizeER;
	int dimension = localMatrix->dimension;
	int totalNum = localMatrix->totalNum;
	matrixEHYB localMatrixEHYB, localMatrixEHYB_d;

	COO2EHYB(localMatrix,
			&localMatrixEHYB,
			&sizeBlockELL,
			&sizeER);

	cudaMallocTransDataEHYB(&localMatrixEHYB,
			&localMatrixEHYB_d,
			sizeBlockELL,
			sizeER);

	double *vectorIn_d, *vectorOut_d;
	int *biasIdxBlock_d = NULL;
	if(localMatrix->nParts <= smSize/2){
		cudaMalloc((void**) &biasIdxBlock_d, localMatrix->nParts*sizeof(int));
	}
	size_t size1 = dimension*sizeof(double);
	cudaMalloc((void **) &vectorOut_d, size1);
	cudaMalloc((void **) &vectorIn_d, size1);
	int iter = 0;

	// Warmup with sync
	cudaMemcpy(vectorIn_d, vectorIn, dimension*sizeof(double), cudaMemcpyHostToDevice);

	// L2 cache persistence for input vector (sm_80+)
	// Set EHYB_NO_L2=1 to disable (for A/B benchmarking)
	cudaStream_t stream = 0;
	int l2PersistEnabled = 0;
	int l2Disabled = (getenv("EHYB_NO_L2") != NULL);
	{
		int currentDev; cudaGetDevice(&currentDev);
		cudaDeviceProp prop;
		cudaGetDeviceProperties(&prop, currentDev);
		int computeCapability = prop.major * 10 + prop.minor;
		if (computeCapability >= 80 && !l2Disabled) {
			size_t vectorBytes = dimension * sizeof(double);
			size_t l2Reserve = (size_t)(prop.l2CacheSize * 0.75);
			if (l2Reserve > vectorBytes) l2Reserve = vectorBytes;
			cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2Reserve);
			cudaStreamAttrValue attr = {};
			attr.accessPolicyWindow.base_ptr  = (void*)vectorIn_d;
			attr.accessPolicyWindow.num_bytes  = vectorBytes;
			attr.accessPolicyWindow.hitRatio   = 1.0f;
			attr.accessPolicyWindow.hitProp    = cudaAccessPropertyPersisting;
			attr.accessPolicyWindow.missProp   = cudaAccessPropertyStreaming;
			cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
			l2PersistEnabled = 1;
			printf("  L2 persistence: reserving %.2f MB for input vector (%.2f MB), L2 total %.2f MB\n",
				l2Reserve / (1024.0*1024.0), vectorBytes / (1024.0*1024.0),
				prop.l2CacheSize / (1024.0*1024.0));
		}
	}

	for(int i = 0; i < 10; ++i){
		// Reset ER warp counter before every SpMV call
		cudaMemsetAsync(localMatrixEHYB_d.warpIdxER_d, 0, sizeof(int));
		if(localMatrix->nParts <= smSize/2)
		    matrixVectorEHYB_small(&localMatrixEHYB_d, biasIdxBlock_d, vectorIn_d, vectorOut_d);
		else
		    matrixVectorEHYB(&localMatrixEHYB_d, vectorIn_d, vectorOut_d);
	}
	cudaDeviceSynchronize();

	// Timed run with CUDA events
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	cudaEventRecord(start);
	while (iter < MAXIter){
		// Reset ER warp counter — without this, subsequent calls skip
		// the ER phase entirely (warpIdxER stays at its final value).
		cudaMemsetAsync(localMatrixEHYB_d.warpIdxER_d, 0, sizeof(int));
		if(localMatrix->nParts <= smSize/2)
		    matrixVectorEHYB_small(&localMatrixEHYB_d, biasIdxBlock_d, vectorIn_d, vectorOut_d);
		else
		    matrixVectorEHYB(&localMatrixEHYB_d, vectorIn_d, vectorOut_d);
		iter++;
	}
	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	float ms;
	cudaEventElapsedTime(&ms, start, stop);
	cudaMemcpy(vectorOut, vectorOut_d, dimension*sizeof(double), cudaMemcpyDeviceToHost);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);

	// Reset L2 persistence
	if (l2PersistEnabled) {
		cudaStreamAttrValue attr = {};
		attr.accessPolicyWindow.num_bytes = 0;
		cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
		cudaCtxResetPersistingL2Cache();
	}

	// Print and also save to global for testbench
	double gflops = (1e-9*(totalNum*2)*1000*iter)/ms;
	double time_per_iter = ms / iter;
	printf("  EHYB: iter=%d, time=%.3f ms (%.4f ms/iter), GFLOPS=%.2f\n",
			iter, ms, time_per_iter, gflops);
	*realIter = iter;

	// Store timing results for external access
	setEHYB_TimeMs(time_per_iter);
	setEHYB_GFLOPS(gflops);

	cudaFree(localMatrixEHYB_d.valER);
	cudaFree(localMatrixEHYB_d.colER);
	cudaFree(localMatrixEHYB_d.biasVecER);
	cudaFree(localMatrixEHYB_d.widthVecER);
	cudaFree(localMatrixEHYB_d.rowVecER);
	cudaFree(localMatrixEHYB_d.biasVecBlockELL);
	cudaFree(localMatrixEHYB_d.widthVecBlockELL);
	cudaFree(localMatrixEHYB_d.colBlockELL);
	cudaFree(localMatrixEHYB_d.valBlockELL);
	cudaFree(localMatrixEHYB_d.partBoundary);
	if(biasIdxBlock_d) cudaFree(biasIdxBlock_d);
	cudaFree(vectorIn_d);
	cudaFree(vectorOut_d);
}

// =====================================================================
// Refactored EHYB device API for PCG solver
// =====================================================================

extern "C"
void ehybSetupDevice(matrixCOO* coo, matrixEHYB* ehyb_d,
                     int** biasIdxBlock_d_out,
                     int* sizeBlockELL_out, int* sizeER_out)
{
    int sizeBlockELL, sizeER;
    matrixEHYB ehyb_h;

    COO2EHYB(coo, &ehyb_h, &sizeBlockELL, &sizeER);
    cudaMallocTransDataEHYB(&ehyb_h, ehyb_d, sizeBlockELL, sizeER);

    *biasIdxBlock_d_out = NULL;

    if (sizeBlockELL_out) *sizeBlockELL_out = sizeBlockELL;
    if (sizeER_out)       *sizeER_out       = sizeER;
}

extern "C"
void ehybSpMV(matrixEHYB* ehyb_d, int* biasIdxBlock_d,
              double* x_d, double* y_d)
{
    cudaMemsetAsync(ehyb_d->warpIdxER_d, 0, sizeof(int));
    matrixVectorEHYB(ehyb_d, x_d, y_d);
}

extern "C"
void ehybFreeDevice(matrixEHYB* ehyb_d, int* biasIdxBlock_d)
{
    cudaFree(ehyb_d->warpIdxER_d);
    cudaFree(ehyb_d->outER);
    cudaFree(ehyb_d->biasVecBlockELL);
    cudaFree(ehyb_d->widthVecBlockELL);
    cudaFree(ehyb_d->colBlockELL);
    cudaFree(ehyb_d->valBlockELL);
    cudaFree(ehyb_d->partBoundary);
    cudaFree(ehyb_d->rowVecER);
    cudaFree(ehyb_d->biasVecER);
    cudaFree(ehyb_d->widthVecER);
    cudaFree(ehyb_d->colER);
    cudaFree(ehyb_d->valER);
    if (biasIdxBlock_d) cudaFree(biasIdxBlock_d);
}

// =====================================================================
// Float EHYB device API for PCG solver
// =====================================================================

extern "C"
void ehybSetupDeviceF(matrixCOO* coo, matrixEHYBf* ehyb_d)
{
	int sizeBlockELL, sizeER;
	matrixEHYB ehyb_h;

	COO2EHYB(coo, &ehyb_h, &sizeBlockELL, &sizeER);

	int blockNumER = (int)ceil((double)ehyb_h.numOfRowER / warpSize);
	int blockPerPart = ehyb_h.vectorCacheSize / warpSize;

	ehyb_d->dimension      = ehyb_h.dimension;
	ehyb_d->nParts         = ehyb_h.nParts;
	ehyb_d->vectorCacheSize = ehyb_h.vectorCacheSize;
	ehyb_d->kernelPerPart  = ehyb_h.kernelPerPart;
	ehyb_d->numOfRowER     = ehyb_h.numOfRowER;

	cudaMalloc((void**)&ehyb_d->warpIdxER_d,    sizeof(int));
	cudaMalloc((void**)&ehyb_d->outER,           ehyb_h.numOfRowER * sizeof(float));
	cudaMalloc((void**)&ehyb_d->biasVecBlockELL, ehyb_h.nParts * blockPerPart * sizeof(int));
	cudaMalloc((void**)&ehyb_d->widthVecBlockELL,ehyb_h.nParts * blockPerPart * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d->partBoundary,    (ehyb_h.nParts + 1) * sizeof(int));
	cudaMalloc((void**)&ehyb_d->valBlockELL,     sizeBlockELL * sizeof(float));
	cudaMalloc((void**)&ehyb_d->colBlockELL,     sizeBlockELL * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d->rowVecER,        ehyb_h.numOfRowER * sizeof(int));
	cudaMalloc((void**)&ehyb_d->biasVecER,       blockNumER * sizeof(int));
	cudaMalloc((void**)&ehyb_d->widthVecER,      blockNumER * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d->colER,           sizeER * sizeof(int));
	cudaMalloc((void**)&ehyb_d->valER,           sizeER * sizeof(float));

	// Convert double→float for value arrays and upload
	float* tmp_f = (float*)malloc(sizeBlockELL * sizeof(float));
	for(int i = 0; i < sizeBlockELL; i++) tmp_f[i] = (float)ehyb_h.valBlockELL[i];
	cudaMemcpy(ehyb_d->valBlockELL, tmp_f, sizeBlockELL * sizeof(float), cudaMemcpyHostToDevice);
	free(tmp_f);

	tmp_f = (float*)malloc(sizeER * sizeof(float));
	for(int i = 0; i < sizeER; i++) tmp_f[i] = (float)ehyb_h.valER[i];
	cudaMemcpy(ehyb_d->valER, tmp_f, sizeER * sizeof(float), cudaMemcpyHostToDevice);
	free(tmp_f);

	int zero = 0;
	cudaMemcpy(ehyb_d->warpIdxER_d,     &zero,                   sizeof(int),                           cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->biasVecBlockELL,  ehyb_h.biasVecBlockELL, ehyb_h.nParts*blockPerPart*sizeof(int),     cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->widthVecBlockELL, ehyb_h.widthVecBlockELL,ehyb_h.nParts*blockPerPart*sizeof(int16_t), cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->partBoundary,     ehyb_h.partBoundary,    (ehyb_h.nParts+1)*sizeof(int),         cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->colBlockELL,      ehyb_h.colBlockELL,     sizeBlockELL*sizeof(int16_t),          cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->rowVecER,         ehyb_h.rowVecER,        ehyb_h.numOfRowER*sizeof(int),         cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->biasVecER,        ehyb_h.biasVecER,       blockNumER*sizeof(int),                cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->widthVecER,       ehyb_h.widthVecER,      blockNumER*sizeof(int16_t),            cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d->colER,            ehyb_h.colER,           sizeER*sizeof(int),                    cudaMemcpyHostToDevice);
}

extern "C"
void ehybSpMVf(matrixEHYBf* ehyb_d, float* x_d, float* y_d)
{
	cudaMemsetAsync(ehyb_d->warpIdxER_d, 0, sizeof(int));
	matrixVectorEHYBf(ehyb_d, x_d, y_d);
}

extern "C"
void ehybFreeDeviceF(matrixEHYBf* ehyb_d)
{
	cudaFree(ehyb_d->warpIdxER_d);
	cudaFree(ehyb_d->outER);
	cudaFree(ehyb_d->biasVecBlockELL);
	cudaFree(ehyb_d->widthVecBlockELL);
	cudaFree(ehyb_d->colBlockELL);
	cudaFree(ehyb_d->valBlockELL);
	cudaFree(ehyb_d->partBoundary);
	cudaFree(ehyb_d->rowVecER);
	cudaFree(ehyb_d->biasVecER);
	cudaFree(ehyb_d->widthVecER);
	cudaFree(ehyb_d->colER);
	cudaFree(ehyb_d->valER);
}

// Global to return timing to testbench
static double g_ehyb_time_ms = 0;
static double g_ehyb_gflops = 0;

extern "C" double getEHYB_TimeMs() { return g_ehyb_time_ms; }
extern "C" double getEHYB_GFLOPS() { return g_ehyb_gflops; }
extern "C" void setEHYB_TimeMs(double v) { g_ehyb_time_ms = v; }
extern "C" void setEHYB_GFLOPS(double v) { g_ehyb_gflops = v; }

// Globals for float EHYB timing
static double g_ehybf_time_ms = 0;
static double g_ehybf_gflops  = 0;
extern "C" double getEHYBf_TimeMs() { return g_ehybf_time_ms; }
extern "C" double getEHYBf_GFLOPS() { return g_ehybf_gflops; }
extern "C" void setEHYBf_TimeMs(double v) { g_ehybf_time_ms = v; }
extern "C" void setEHYBf_GFLOPS(double v) { g_ehybf_gflops = v; }

// Float (FP32) EHYB SpMV: converts double EHYB structure to float on-device,
// runs timed iterations, stores result back as double for comparison.
extern "C"
void spmvGPuEHYBf(matrixCOO* localMatrix,
		const double *vectorIn, double *vectorOut,
		const int MAXIter, int *realIter)
{
	int sizeBlockELL, sizeER;
	int dimension = localMatrix->dimension;
	int totalNum = localMatrix->totalNum;

	// Reuse double COO→EHYB conversion
	matrixEHYB ehyb_h;
	matrixEHYBf ehyb_d;

	COO2EHYB(localMatrix, &ehyb_h, &sizeBlockELL, &sizeER);

	int blockNumER = (int)ceil((double)ehyb_h.numOfRowER / warpSize);
	int blockPerPart = ehyb_h.vectorCacheSize / warpSize;

	// Copy scalar fields
	ehyb_d.dimension     = ehyb_h.dimension;
	ehyb_d.nParts        = ehyb_h.nParts;
	ehyb_d.vectorCacheSize = ehyb_h.vectorCacheSize;
	ehyb_d.kernelPerPart = ehyb_h.kernelPerPart;
	ehyb_d.numOfRowER    = ehyb_h.numOfRowER;

	// Allocate device memory (float for value arrays, int for indices)
	cudaMalloc((void**)&ehyb_d.warpIdxER_d,    sizeof(int));
	cudaMalloc((void**)&ehyb_d.outER,           ehyb_h.numOfRowER * sizeof(float));
	cudaMalloc((void**)&ehyb_d.biasVecBlockELL, ehyb_h.nParts * blockPerPart * sizeof(int));
	cudaMalloc((void**)&ehyb_d.widthVecBlockELL,ehyb_h.nParts * blockPerPart * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d.partBoundary,    (ehyb_h.nParts + 1) * sizeof(int));
	cudaMalloc((void**)&ehyb_d.valBlockELL,     sizeBlockELL * sizeof(float));
	cudaMalloc((void**)&ehyb_d.colBlockELL,     sizeBlockELL * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d.rowVecER,        ehyb_h.numOfRowER * sizeof(int));
	cudaMalloc((void**)&ehyb_d.biasVecER,       blockNumER * sizeof(int));
	cudaMalloc((void**)&ehyb_d.widthVecER,      blockNumER * sizeof(int16_t));
	cudaMalloc((void**)&ehyb_d.colER,           sizeER * sizeof(int));
	cudaMalloc((void**)&ehyb_d.valER,           sizeER * sizeof(float));

	// Convert double→float for value arrays and upload
	float* tmp_f = (float*)malloc(sizeBlockELL * sizeof(float));
	for(int i = 0; i < sizeBlockELL; i++) tmp_f[i] = (float)ehyb_h.valBlockELL[i];
	cudaMemcpy(ehyb_d.valBlockELL, tmp_f, sizeBlockELL * sizeof(float), cudaMemcpyHostToDevice);
	free(tmp_f);

	tmp_f = (float*)malloc(sizeER * sizeof(float));
	for(int i = 0; i < sizeER; i++) tmp_f[i] = (float)ehyb_h.valER[i];
	cudaMemcpy(ehyb_d.valER, tmp_f, sizeER * sizeof(float), cudaMemcpyHostToDevice);
	free(tmp_f);

	// Upload integer/index arrays unchanged
	int zero = 0;
	cudaMemcpy(ehyb_d.warpIdxER_d,     &zero,                   sizeof(int),                          cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.biasVecBlockELL,  ehyb_h.biasVecBlockELL, ehyb_h.nParts*blockPerPart*sizeof(int),    cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.widthVecBlockELL, ehyb_h.widthVecBlockELL,ehyb_h.nParts*blockPerPart*sizeof(int16_t),cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.partBoundary,     ehyb_h.partBoundary,    (ehyb_h.nParts+1)*sizeof(int),        cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.colBlockELL,      ehyb_h.colBlockELL,     sizeBlockELL*sizeof(int16_t),         cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.rowVecER,         ehyb_h.rowVecER,        ehyb_h.numOfRowER*sizeof(int),        cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.biasVecER,        ehyb_h.biasVecER,       blockNumER*sizeof(int),               cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.widthVecER,       ehyb_h.widthVecER,      blockNumER*sizeof(int16_t),           cudaMemcpyHostToDevice);
	cudaMemcpy(ehyb_d.colER,            ehyb_h.colER,           sizeER*sizeof(int),                   cudaMemcpyHostToDevice);

	// Convert input vector double→float
	float *vectorIn_d, *vectorOut_d;
	cudaMalloc((void**)&vectorIn_d,  dimension * sizeof(float));
	cudaMalloc((void**)&vectorOut_d, dimension * sizeof(float));

	float* tmp_x = (float*)malloc(dimension * sizeof(float));
	for(int i = 0; i < dimension; i++) tmp_x[i] = (float)vectorIn[i];
	cudaMemcpy(vectorIn_d, tmp_x, dimension * sizeof(float), cudaMemcpyHostToDevice);
	free(tmp_x);

	// L2 cache persistence for input vector (sm_80+)
	cudaStream_t stream = 0;
	int l2PersistEnabled = 0;
	int l2Disabled = (getenv("EHYB_NO_L2") != NULL);
	{
		int currentDev; cudaGetDevice(&currentDev);
		cudaDeviceProp prop;
		cudaGetDeviceProperties(&prop, currentDev);
		int computeCapability = prop.major * 10 + prop.minor;
		if (computeCapability >= 80 && !l2Disabled) {
			size_t vectorBytes = dimension * sizeof(float);
			size_t l2Reserve = (size_t)(prop.l2CacheSize * 0.75);
			if (l2Reserve > vectorBytes) l2Reserve = vectorBytes;
			cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2Reserve);
			cudaStreamAttrValue attr = {};
			attr.accessPolicyWindow.base_ptr  = (void*)vectorIn_d;
			attr.accessPolicyWindow.num_bytes  = vectorBytes;
			attr.accessPolicyWindow.hitRatio   = 1.0f;
			attr.accessPolicyWindow.hitProp    = cudaAccessPropertyPersisting;
			attr.accessPolicyWindow.missProp   = cudaAccessPropertyStreaming;
			cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
			l2PersistEnabled = 1;
			printf("  L2 persistence (f32): reserving %.2f MB for input vector (%.2f MB)\n",
				l2Reserve / (1024.0*1024.0), vectorBytes / (1024.0*1024.0));
		}
	}

	// Warmup
	for(int i = 0; i < 10; ++i){
		cudaMemsetAsync(ehyb_d.warpIdxER_d, 0, sizeof(int));
		matrixVectorEHYBf(&ehyb_d, vectorIn_d, vectorOut_d);
	}
	cudaDeviceSynchronize();

	// Timed run
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	int iter = 0;
	cudaEventRecord(start);
	while(iter < MAXIter){
		cudaMemsetAsync(ehyb_d.warpIdxER_d, 0, sizeof(int));
		matrixVectorEHYBf(&ehyb_d, vectorIn_d, vectorOut_d);
		iter++;
	}
	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	float ms;
	cudaEventElapsedTime(&ms, start, stop);

	// Copy result back as float, then convert to double
	float* tmp_y = (float*)malloc(dimension * sizeof(float));
	cudaMemcpy(tmp_y, vectorOut_d, dimension * sizeof(float), cudaMemcpyDeviceToHost);
	for(int i = 0; i < dimension; i++) vectorOut[i] = (double)tmp_y[i];
	free(tmp_y);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);

	// Reset L2 persistence
	if (l2PersistEnabled) {
		cudaStreamAttrValue attr = {};
		attr.accessPolicyWindow.num_bytes = 0;
		cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
		cudaCtxResetPersistingL2Cache();
	}

	double gflops = (1e-9*(totalNum*2)*1000*iter)/ms;
	double time_per_iter = ms / iter;
	printf("  EHYBf: iter=%d, time=%.3f ms (%.4f ms/iter), GFLOPS=%.2f\n",
			iter, ms, time_per_iter, gflops);
	*realIter = iter;

	setEHYBf_TimeMs(time_per_iter);
	setEHYBf_GFLOPS(gflops);

	// Cleanup
	cudaFree(ehyb_d.valER);    cudaFree(ehyb_d.colER);
	cudaFree(ehyb_d.biasVecER);cudaFree(ehyb_d.widthVecER);
	cudaFree(ehyb_d.rowVecER); cudaFree(ehyb_d.biasVecBlockELL);
	cudaFree(ehyb_d.widthVecBlockELL); cudaFree(ehyb_d.colBlockELL);
	cudaFree(ehyb_d.valBlockELL);      cudaFree(ehyb_d.partBoundary);
	cudaFree(ehyb_d.outER);    cudaFree(ehyb_d.warpIdxER_d);
	cudaFree(vectorIn_d); cudaFree(vectorOut_d);
}