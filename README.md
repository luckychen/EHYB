# EHYB: Explicit-Caching Hybrid Sparse Format for GPU FEM Simulations

This repository contains the EHYB GPU sparse matrix format, the two complete finite-element
simulations of the paper, the baselines they are compared with (cuSPARSE and Ginkgo), the
standalone SpMV benchmark drivers, and scripts that rerun the paper's application measurements.

1. **Heat transfer**: transient heat conduction in a steel differential gear casing
   (234K nodes, symmetric positive definite matrix, Jacobi-preconditioned CG).
2. **CFD**: transient incompressible Navier-Stokes with Smagorinsky LES around a cycling helmet
   (94K velocity unknowns, non-symmetric Oseen matrix updated on the GPU every few steps,
   Jacobi-preconditioned BiCGSTAB).

The measured results are in the paper. This README only says how to obtain them.

---

## Repository structure

```
mfem-install/            MFEM headers and pre-built static library (no separate MFEM install needed)
EHYB/                    EHYB kernels, conversion, mt-METIS reordering, BiCGSTAB, cuSPARSE settings
heat_transfer/           heat transfer simulation
    heat3d_gpu.cu          MFEM assembly + GPU time loop (EHYB, or cuSPARSE with -c)
    heat_ginkgo.cpp/h      Ginkgo CG backend (program heat3d_ginkgo, option -g)
    gear_casing.mesh, physics.yaml
CFD/                     CFD simulation
    navier_helmet_gpu.cu        EHYB program (EHYB SpMV and EHYB matrix update)
    navier_helmet_cusparse.cu   cuSPARSE CSR program (CSR SpMV and CSR matrix update)
    cfd_ginkgo.cpp/h            Ginkgo BiCGSTAB backend (program navier_helmet_ginkgo, option -g)
    assemble_*.cuh, smagorinsky.cuh, add_hc.cuh   GPU matrix-update kernels
    helmet.mesh
benchmarks/spmv_legacy/  standalone SpMV driver r2_bench (EHYB, its variants, cuSPARSE CSR/COO/SELL)
benchmarks/ginkgo/       standalone Ginkgo SpMV driver gko_spmv
reproduce/               build and run scripts for the paper's measurements
```

---

## Requirements

- CUDA Toolkit 12.x with `nvcc` (measured with CUDA 12.9, nvcc 12.9.86, gcc 13.3).
- OpenMP (mt-METIS runs with OpenMP threads; the paper used `OMP_NUM_THREADS=16`).
- An NVIDIA GPU of compute capability 8.0, 8.9 or 9.0 (the Makefiles build for all three;
  add your `sm_XX` to the `-gencode` lines otherwise). The paper's measurements were taken on
  an RTX 6000 Ada (sm_89).
- For the Ginkgo comparisons only: Ginkgo 1.11.0 built with CUDA (see below), `cmake` and `git`.

The GPU-specific constants are in `EHYB/arch_config.h` (number of SMs and shared memory per SM;
the RTX 6000 Ada values are the defaults). See `EHYB/README.md`.

---

## Build

Set `CUDA_HOME` to the CUDA installation (the directory that contains `bin/nvcc`).

```bash
export CUDA_HOME=/usr/local/cuda            # or your installation
bash reproduce/build_ginkgo.sh              # optional: Ginkgo 1.11.0 into $HOME/ginkgo-1.11.0/install
bash reproduce/build.sh                     # everything; the Ginkgo programs only if GINKGO_DIR exists
```

`reproduce/build.sh` builds `EHYB/*.o`, then `heat3d_gpu`, `navier_helmet_gpu`,
`navier_helmet_cusparse`, `r2_bench`, and, if Ginkgo is installed at `GINKGO_DIR`
(default `$HOME/ginkgo-1.11.0/install`), `heat3d_ginkgo`, `navier_helmet_ginkgo` and `gko_spmv`.
The same steps by hand:

```bash
(cd EHYB && make CUDA_HOME=$CUDA_HOME)
(cd heat_transfer && make CUDA_HOME=$CUDA_HOME)
(cd CFD && make CUDA_HOME=$CUDA_HOME)
(cd heat_transfer && make CUDA_HOME=$CUDA_HOME GINKGO_DIR=$GINKGO_DIR heat3d_ginkgo)
(cd CFD && make CUDA_HOME=$CUDA_HOME GINKGO_DIR=$GINKGO_DIR navier_helmet_ginkgo)
```

At run time the CUDA libraries must be found, for example
`export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib`.

---

## Run settings common to all programs

- **GPU.** Every program uses logical device 0. Select the GPU with `CUDA_VISIBLE_DEVICES`.
  If `R3_EXPECT_UUID` is set, a program refuses to run (exit status 3) unless exactly one GPU
  is visible and its UUID (see `nvidia-smi -L`) is the given one.
- **cuSPARSE configuration.** `R3_CUSPARSE_ALG` selects the cuSPARSE SpMV algorithm in every
  program: `default` (`CUSPARSE_SPMV_ALG_DEFAULT`, no preprocessing), `alg1`, `alg2`,
  `alg1_pre`, `alg2_pre` (`CUSPARSE_SPMV_CSR_ALG1/2` with `cusparseSpMV_preprocess` called once
  per operator). The paper's cuSPARSE baseline is `alg1_pre`. Each program prints the setting
  it used (`R3 cuSPARSE config: ...`).
- Each program prints its simulation time and the times of its parts (matrix update, solvers,
  setup) at the end of the run.

---

## The two simulations

Heat transfer (200 steps), in `heat_transfer/`:

```bash
R3_CUSPARSE_ALG=alg1_pre ./heat3d_gpu -d 0 -s 200 -m gear_casing.mesh -p physics.yaml        # EHYB
R3_CUSPARSE_ALG=alg1_pre ./heat3d_gpu -d 0 -s 200 -m gear_casing.mesh -p physics.yaml -c     # cuSPARSE CSR
```

CFD (4000 steps, time step 5e-4 s, matrix update every 5 steps), in `CFD/`:

```bash
./navier_helmet_gpu                               -m helmet.mesh -n 4000 -dt 5e-4 -kA 5   # EHYB
R3_CUSPARSE_ALG=alg1_pre ./navier_helmet_cusparse -m helmet.mesh -n 4000 -dt 5e-4 -kA 5   # cuSPARSE CSR
```

`-kA 1` updates the matrix in every step. Further options: `-f` (heat) and `-cf` (CFD) set how
often the Krylov solver tests convergence (defaults 10 and 8); `-o <file>` (heat) writes the
final temperature field for comparison between runs.

## The comparison with Ginkgo

`heat3d_ginkgo` and `navier_helmet_ginkgo` are the cuSPARSE programs above with their Krylov
solver replaced by Ginkgo 1.11.0 (option `-g <format>`): Ginkgo's CG (heat) or BiCGSTAB (CFD)
with a scalar Jacobi preconditioner, the same matrices, ordering and stopping criterion. Ginkgo tests convergence in every iteration, so the comparison runs the EHYB and
cuSPARSE programs with `-f 1` / `-cf 1` as well.

- Heat: the matrix is given to Ginkgo as a host CSR copy. `-g sellp` uses SELL-P; `-g csr` uses
  CSR, which keeps Ginkgo's classical strategy because the matrix is copied from the host.
- CFD: Ginkgo works in place on the device CSR arrays that the CSR matrix-update kernel writes.
  `-g csr` uses Ginkgo's default strategy (it selects `load_balance` on this matrix);
  `-g csr_classical` the classical one.

```bash
# heat_transfer/
./heat3d_gpu    -d 0 -s 200 -m gear_casing.mesh -p physics.yaml -f 1                 # EHYB
R3_CUSPARSE_ALG=alg1_pre ./heat3d_gpu -d 0 -s 200 -m gear_casing.mesh -p physics.yaml -c -f 1
./heat3d_ginkgo -d 0 -s 200 -m gear_casing.mesh -p physics.yaml -g csr
./heat3d_ginkgo -d 0 -s 200 -m gear_casing.mesh -p physics.yaml -g sellp
# CFD/  (all with R3_CUSPARSE_ALG=alg1_pre)
./navier_helmet_gpu      -m helmet.mesh -n 4000 -dt 5e-4 -kA 5 -cf 1
./navier_helmet_cusparse -m helmet.mesh -n 4000 -dt 5e-4 -kA 5 -cf 1
./navier_helmet_ginkgo   -m helmet.mesh -n 4000 -dt 5e-4 -kA 5 -g csr
./navier_helmet_ginkgo   -m helmet.mesh -n 4000 -dt 5e-4 -kA 5 -g csr_classical
```

## Rerunning the paper's application measurements

```bash
bash reproduce/run_apps.sh <out_dir> heat      # heat transfer table   (5 runs per configuration)
bash reproduce/run_apps.sh <out_dir> cfd       # CFD table             (3 runs)
bash reproduce/run_apps.sh <out_dir> cfdka     # matrix update every 2 and every 1 steps (3 runs)
bash reproduce/run_apps.sh <out_dir> ginkgo    # comparison with Ginkgo (3 runs; needs the Ginkgo programs)
python3 reproduce/summarize.py <out_dir>       # medians per configuration and ratios to EHYB
```

`run_apps.sh` runs one process at a time with exactly the command lines and settings used for
the paper, writes one log per run to `<out_dir>/logs/`, and records the GPU state before and
after each run. Set `EHYB_GPU_UUID=<GPU-...>` to bind every process to that GPU and have each
program verify it; the script then also waits until no other process computes on that GPU.
Run on an otherwise idle GPU.

---

## Standalone SpMV

`benchmarks/spmv_legacy/r2_bench` (build: `make CUDA_HOME=$CUDA_HOME ARCH=89 r2_bench` in that
directory; `PRESET_SM=<SMs> PRESET_SMEM=<bytes>` for a GPU other than the RTX 6000 Ada) measures
one matrix with a list of variants and requires exactly one visible GPU. Each variant is first checked against a long-double CPU
reference (`|y - y_ref| <= 1e-12 * s_row + 1e-14 * s_max`), then timed: 50 warm-up calls and
11 CUDA-event-timed batches of 1000 calls (200 if a call takes more than 0.5 ms); the result is
the median batch mean. Setup, preprocessing and uploads are timed separately.

```bash
./r2_bench --matrix <file.mtx> --name <name> --mode measure --expect-uuid <GPU-...> \
           --variants EHYB --output <name>.EHYB.json
```

Variants include `EHYB` (as in the paper: explicit shared-memory copy of the vector slice, L2
persistence window on the input vector), `EHYB_noL2`; cuSPARSE `CSR_ALG1`, `CSR_ALG2`,
`COO_ALG1`, `COO_ALG2` and `SELL_32`/`64`/`128`/`256`, each also with `_pre` (preprocessing);
`R_CSR_ALG1_pre`, `R_CSR_ALG2_pre`, `R_SELL_32`/`64`/`128`/`256` (cuSPARSE on the EHYB row and
column order); the EHYB layout with a global load of `x` instead of the shared-memory copy:
`GX_plain`, `GX_plain_L2x`, `GX_ldg`, `GX_ptx_ca`, `GX_ptx_cg`, `GX_ptx_cs`, `GX_prefetch`.
`--mode check` only runs the numerical checks. The paper's protocol is one variant per process
on an otherwise idle GPU: `reproduce/run_spmv.sh <file.mtx> <name> <out_dir>`.

`benchmarks/ginkgo/gko_spmv` measures Ginkgo's formats with the same input vector, check and
timing (CSR with each strategy, ELL, SELL-P, hybrid, COO):

```bash
./gko_spmv --matrix <file.mtx> --name <name> --expect-uuid <GPU-...> --variants GKO_SELLP --output <name>.GKO_SELLP.json
```

The SuiteSparse matrices of the paper are at `https://sparse.tamu.edu/<group>/<name>`:
Fluorem/PR02R, GHS_psdef/bmw7st_1, Wissgott/parabolic_fem, AMD/G3_circuit, GHS_psdef/apache2,
CEMW/tmt_unsym, Schmid/thermal2, Bodendiek/CurlCurl_2. The two application matrices are not
included. They can be assembled with MFEM from the meshes in this repository and written in
Matrix Market format with `mfem::SparseMatrix::PrintMM`:

- `A_heat`: the left-hand-side matrix of the theta scheme of the heat-transfer program (mass,
  conduction and Robin boundary terms; P1 elements on `heat_transfer/gear_casing.mesh`,
  theta = 0.57 and dt = 5 s as in `physics.yaml`); 234,158 rows, 3,072,242 nonzeros.
- `A_oseen`: the complete Oseen matrix of the CFD flow at t = 0.5 s (P2 velocity on
  `CFD/helmet.mesh`, time step 1e-3 s), including the convection couplings between velocity
  components; 94,365 rows, 7,363,791 nonzeros. The GPU programs store the operator without
  these couplings (2,454,597 nonzeros).

---

## Paper

> **EHYB: An Explicit-Caching Hybrid Sparse Format for GPU-Accelerated Finite Element Simulations**
> Chong Chen, Research Computing Office, Oregon State University
> (Journal of Parallel and Distributed Computing, revised version under review)

---

## License

This repository is provided for reproducibility of the research paper. MFEM is LGPL-licensed; EHYB kernels and simulation code are original work.
