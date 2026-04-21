# EHYB: Explicit-Caching Hybrid Sparse Format for GPU FEM Simulations

This repository provides a standalone, reproducible implementation of the EHYB GPU sparse matrix format and two complete finite-element simulation benchmarks:

1. **Heat Transfer** — Transient heat conduction on a steel differential gear casing (234K nodes, symmetric SPD, PCG solver)
2. **CFD Helmet Aerodynamics** — Transient incompressible Navier-Stokes with Smagorinsky LES on a cycling helmet mesh (94K velocity DOFs, non-symmetric Oseen, BiCGSTAB solver)

EHYB achieves **4.59x SpMV speedup** on the CFD non-symmetric matrix and **2.60x** on the heat transfer symmetric matrix vs cuSPARSE CSR on an NVIDIA RTX 6000 Ada GPU.

---

## Repository Structure

```
EHYB/
├── mfem-install/          # Bundled MFEM headers + static library (no external install needed)
│   ├── include/           # MFEM headers (~293 files)
│   └── lib/libmfem.a      # Pre-built MFEM static library (~47 MB)
├── EHYB/                  # Core EHYB GPU kernel library (arch-specific)
│   ├── kernel.cu/h        # BlockELL + ER SpMV CUDA kernels
│   ├── spmv.cu/h          # SpMV API and matrix structures
│   ├── convert.c/h        # COO -> EHYB format conversion
│   ├── reordering.c/h     # mt-metis graph partitioning
│   ├── gpu_detect.cu/h    # Runtime GPU detection
│   ├── bicgstab_solver.cu/h  # EHYB BiCGSTAB solver
│   ├── arch_config.h      # GPU architecture compile-time settings
│   ├── libmtmetis.a       # mt-metis static library
│   └── README.md          # GPU architecture setup guide
├── heat_transfer/           # Heat transfer simulation
│   ├── heat3d_gpu.cu      # End-to-end MFEM + GPU solver
│   ├── gear_casing.mesh   # Differential gear casing mesh (234K nodes, 1.09M tets)
│   ├── physics.yaml       # Material properties and boundary conditions
│   ├── visualize_fast.py  # 3D temperature visualization
│   └── README.md
└── CFD/                     # CFD helmet aerodynamics simulation
    ├── navier_helmet_gpu.cu      # EHYB variant (BiCGSTAB + EHYB SpMV)
    ├── navier_helmet_cusparse.cu # cuSPARSE CSR baseline variant
    ├── helmet.mesh               # Helmet + wind tunnel mesh (20K elements, 94K DOFs)
    ├── assemble_*.cuh            # GPU assembly kernels (C, H+SUPG, Smagorinsky)
    └── README.md
```

---

## Quick Start

### Prerequisites

1. **CUDA Toolkit** (nvcc) — tested with CUDA 12.9
2. **OpenMP** — for mt-metis partitioning (`-fopenmp`)
3. A **CUDA-capable GPU** with compute capability >= sm_70 (Volta or newer)

MFEM headers and the pre-built `libmfem.a` are bundled in `mfem-install/` — no separate MFEM installation required.

### Step 1: Configure GPU Architecture

Edit `EHYB/arch_config.h` to match your GPU. Common settings:

| GPU            | `PRESET_SM_COUNT` | `PRESET_SHARED_MEM_PER_SM` |
|----------------|-------------------|----------------------------|
| A100 80GB      | 108               | 164 * 1024                 |
| RTX 6000 Ada   | 142               | 100 * 1024                 |
| RTX 4090       | 128               | 100 * 1024                 |
| H100           | 132               | 228 * 1024                 |

### Step 2: Build EHYB Core Library

```bash
cd EHYB
make
```

This produces `.o` files used by both simulations.

### Step 3: Build Simulations

```bash
cd ../heat_transfer
make

cd ../CFD
make
```

### Step 4: Run

**Heat transfer** (200 steps, 1000 s simulation):
```bash
cd heat_transfer
LD_LIBRARY_PATH=$CUDA_HOME/lib ./heat3d_gpu -d 0 -s 200
```

**CFD helmet** (4000 steps, 2 s simulation):
```bash
cd CFD
LD_LIBRARY_PATH=$CUDA_HOME/lib ./navier_helmet_gpu -m helmet.mesh -n 4000 -kA 5
```

---

## Configurable Paths

Each `Makefile` accepts environment overrides:

```bash
# Example: custom CUDA or MFEM install
make CUDA_HOME=/usr/local/cuda MFEM_DIR=/opt/mfem-install
```

- `CUDA_HOME` — CUDA toolkit path (default: `/usr/local/cuda`)
- `MFEM_DIR` — MFEM bundled in `mfem-install/` (default: `../mfem-install`)

---

## Paper Reference

This code accompanies the JPDC special issue submission:

> **EHYB: An Explicit-Caching Hybrid Sparse Format for GPU-Accelerated Finite Element Simulations**
> Chong Chen, Research Computing Office, Oregon State University
>
> Key results:
> - **4.59x SpMV speedup** on CFD Oseen matrix (94K x 94K, 7.36M NNZ) vs cuSPARSE CSR
> - **2.60x SpMV speedup** on heat transfer matrix (234K x 234K, 3.07M NNZ) vs cuSPARSE CSR
> - **2.13x end-to-end** speedup in full 4000-step CFD simulation
> - **3.74x assembly speedup** from EHYB partition-local atomicAdd L2 cache locality (novel finding)

---

## License

This repository is provided for reproducibility of the research paper. MFEM is LGPL-licensed; EHYB kernels and simulation code are original work.
