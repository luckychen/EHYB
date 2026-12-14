// r2_gx.h — GX variants and the EHYB_v2 launcher
#ifndef R2_GX_H
#define R2_GX_H

#include <cuda_runtime.h>
#include <cmath>
#include "spmv.h"
#include "arch_config.h"

enum GxMode { GX_PLAIN = 0, GX_LDG, GX_CA, GX_CG, GX_CS, GX_PREFETCH };

// One SpMV: gx ELL kernel (no dynamic smem) + vecReorderER scatter.
// The caller must cudaMemsetAsync the ER counter first (same as ehybSpMV).
extern "C" void gx_matrixVector(matrixEHYB* m, double* x_d, double* y_d, int mode);

// EHYB_v2: attribute set once; ER counter reset device-side in the scatter kernel.
extern "C" int  ehyb_v2_setup(matrixEHYB* m);
extern "C" void ehyb_v2_call(matrixEHYB* m, double* x_d, double* y_d);

#endif
