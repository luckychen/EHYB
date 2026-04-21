# EHYB Core GPU Kernel Library

This folder contains the core EHYB (Explicit-caching Hybrid) sparse matrix-vector multiplication (SpMV) GPU kernel library. It is the **only** GPU-architecture-specific part of the repository — all other simulation code is architecture-neutral.

## What is EHYB?

EHYB is a hybrid sparse matrix format combining BlockELL (for regular, partition-local rows) and ER (Extended Remainder, for irregular outlier rows). With mt-metis reordering, it achieves significant SpMV speedup over cuSPARSE CSR on finite-element matrices.

## GPU Architecture Configuration

Before building, edit `arch_config.h` to match your GPU:

| GPU              | Compute | SMs   | Shared Mem / SM | `PRESET_SM_COUNT` | `PRESET_SHARED_MEM_PER_SM` |
|------------------|---------|-------|-----------------|-------------------|----------------------------|
| A100 80GB SXM4   | sm_80   | 108   | 164 KB          | 108               | 164 * 1024                 |
| RTX 6000 Ada     | sm_89   | 142   | 100 KB          | **142**           | **100 * 1024**             |
| RTX 4090         | sm_89   | 128   | 100 KB          | 128               | 100 * 1024                 |
| H100 SXM5        | sm_90   | 132   | 228 KB          | 132               | 228 * 1024                 |
| V100 (Volta)     | sm_70   | 80    | 96 KB           | 80                | 96 * 1024                  |

**Current default**: RTX 6000 Ada (142 SMs, 100 KB shared mem).

After changing `arch_config.h`, run `make` to rebuild the `.o` files.

## Files

- `kernel.cu/h` — EHYB CUDA kernels (BlockELL + ER SpMV)
- `spmv.cu/h` — SpMV API and matrix structures (matrixCOO, matrixEHYB)
- `convert.c/h` — COO to EHYB format conversion
- `reordering.c/h` — mt-metis graph partitioning and vector reordering
- `mmio.c/h` — Matrix Market I/O
- `gpu_detect.cu/h` — Runtime GPU detection and EHYB parameter calculation
- `bicgstab_solver.cu/h` — BiCGSTAB solver using EHYB SpMV
- `arch_config.h` — **Edit this for your GPU** (compile-time SM count, shared memory)
- `Partition.h`, `mtmetis.h` — mt-metis headers
- `libmtmetis.a` — Pre-built mt-metis static library
- `Makefile` — Builds all `.o` files

## Building

```bash
cd EHYB
make
```

This produces `.o` files that the simulation Makefiles in `../heat_transfer/` and `../CFD/` link against.

## Dependencies

- CUDA toolkit (nvcc)
- OpenMP (`-fopenmp`)
- mt-metis (provided as `libmtmetis.a`)

## Note for Reviewers

The EHYB kernels are fully self-contained. To port to a different GPU, change only `arch_config.h` and rebuild. The simulation code in `heat_transfer/` and `CFD/` is architecture-neutral — it calls the EHYB API (`ehybSetupDevice`, `ehybSpMV`, etc.) without knowing the underlying SM count or shared memory layout.
