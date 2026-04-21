# CFD Helmet Aerodynamics Simulation

Transient incompressible Navier-Stokes with Smagorinsky LES turbulence model on a cycling helmet mesh. Chorin-Temam fractional-step projection method with GPU-accelerated EHYB SpMV solver.

## Physics

- **Fluid**: Air (ρ=1.196, ν=1.529e-5)
- **Inlet velocity**: 1.0 m/s
- **Reynolds number**: ~16,000 (based on helmet length L~0.25m)
- **Turbulence**: Smagorinsky LES with C_s=0.1
- **Stabilization**: SUPG streamline + crosswind diffusion (cd=0.1)
- **Elements**: Taylor-Hood P2/P1 (velocity P2, pressure P1)
- **Mesh**: 19,790 tetrahedral elements, 94,365 velocity DOFs, 4,523 pressure DOFs

## Files

- `navier_helmet_gpu.cu` — EHYB variant (GPU BiCGSTAB + EHYB SpMV + GPU assembly)
- `navier_helmet_cusparse.cu` — cuSPARSE CSR baseline (same physics, different SpMV backend)
- `helmet.mesh` — MFEM mesh file (helmet inside wind tunnel)
- `assemble_c_ehyb.cuh` — GPU convection matrix C(u^n) assembly kernel
- `assemble_hs_ehyb.cuh` — GPU H+SUPG assembly kernel
- `smagorinsky.cuh` — Smagorinsky turbulent viscosity kernel
- `add_hc.cuh` — A_oseen = H + C combination kernel
- `Makefile` — Standalone build for both variants

## Build

```bash
cd EHYB && make           # build EHYB kernel objects (once)
cd ../CFD
make                      # builds navier_helmet_gpu and navier_helmet_cusparse
```

`make` uses the bundled MFEM in `../mfem-install/` by default. Override with `MFEM_DIR=/path/to/your/mfem` if needed.

## Run

### EHYB variant (recommended)

4000 steps, dt=5e-4, assemble every 5 steps:
```bash
LD_LIBRARY_PATH=$CUDA_HOME/lib ./navier_helmet_gpu -m helmet.mesh -n 4000 -dt 5e-4 -kA 5
```

### cuSPARSE CSR baseline

```bash
LD_LIBRARY_PATH=$CUDA_HOME/lib ./navier_helmet_cusparse -m helmet.mesh -n 4000 -dt 5e-4 -kA 5
```

### Options

```
-m <file>   Mesh file (required)
-n <N>      Number of time steps (default: 100)
-dt <val>   Time step size (default: 5e-4)
-kA <freq>  Assembly frequency: reassemble H every N steps (default: 5)
-ic <file>  Initial velocity field from file (optional restart)
```

## Expected Performance (RTX 6000 Ada, 4000 steps, dt=5e-4, kA=5)

| Component      | EHYB       | cuSPARSE   | EHYB Speedup |
|----------------|------------|------------|--------------|
| Total loop     | 18.90 s    | 40.13 s    | **2.13x**    |
| Per-step       | 4.73 ms    | 10.07 ms   | **2.13x**    |
| Assembly/call  | 5.43 ms    | 20.3 ms    | **3.74x**    |
| BiCGSTAB/step  | 3.33 ms    | 5.69 ms    | **1.71x**    |
| Pressure/step  | 0.23 ms    | 0.24 ms    | 1.03x        |

- Preprocessing (mt-metis + EHYB): ~177 ms (one-time)
- Amortization: 35 steps (~0.9% of 4000-step run)
- Final |u|_max: 1.3411 m/s (identical for both backends)
- Avg BiCGSTAB iters/step: 20.4

## Assembly Speedup Note

The 3.74x assembly speedup is **format-inherent**: EHYB's partition-local BlockELL layout gives atomicAdd L2 cache locality, while CSR scatters randomly across the global matrix. Both kernels use the same shared-memory optimization; applying EHYB's loop structure to CSR makes CSR slower (30 ms). Verified fair comparison.

## Notes

- The EHYB variant uses dense S_p^{-1} precomputed via Cholesky once (242 ms), applied as cublasDgemv each step (0.23 ms).
- The cuSPARSE variant uses iterative CG for pressure (no dense inversion).
- Both produce identical physics (same |u|_max trajectory, same iteration counts).
- The CFD case demonstrates EHYB on a highly non-symmetric Oseen matrix (avg 78 NNZ/row, max 360) — the strongest speedup scenario.
