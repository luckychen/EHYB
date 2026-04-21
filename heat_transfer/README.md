# Heat Transfer Simulation

Transient heat conduction on a steel differential gear casing using MFEM finite-element assembly on CPU and EHYB GPU-accelerated PCG solver.

## Physics

- **Material**: Steel (density=7850, conductivity=50, specific heat=500)
- **Boundary conditions**:
  - Neumann heat flux 8000 W/m² (attribute 1)
  - Neumann heat flux 9000 W/m² (attribute 2)
  - Robin convective cooling h=20, T_amb=5°C (attribute 3)
  - Insulated (attribute 4)
- **Time stepping**: Theta-scheme (θ=0.57), dt=5s
- **Mesh**: 234,158 nodes, 1,089,324 tetrahedra (P1 elements)

## Files

- `heat3d_gpu.cu` — End-to-end solver (MFEM assembly + EHYB GPU PCG)
- `gear_casing.mesh` — MFEM mesh file (steel differential gear casing geometry)
- `physics.yaml` — Material properties and boundary condition parameters
- `visualize_fast.py` — Python script for 3D temperature visualization
- `Makefile` — Standalone build

## Build

```bash
cd EHYB && make           # build EHYB kernel objects (once)
cd ../heat_transfer
make                      # builds heat3d_gpu
```

`make` uses the bundled MFEM in `../mfem-install/` by default. Override with `MFEM_DIR=/path/to/your/mfem` if needed.

## Run

Default: 20 steps (100 s), EHYB backend, GPU device 0
```bash
LD_LIBRARY_PATH=$CUDA_HOME/lib ./heat3d_gpu
```

200 steps (1000 s), GPU device 1:
```bash
LD_LIBRARY_PATH=$CUDA_HOME/lib ./heat3d_gpu -d 1 -s 200
```

cuSPARSE CSR comparison:
```bash
LD_LIBRARY_PATH=$CUDA_HOME/lib ./heat3d_gpu -d 1 -s 200 -c
```

Full options:
```
-d <id>    GPU device ID (default: 0)
-s <N>     Number of time steps (default: 20)
-p1 / -p2  P1 (default) or P2 elements
-c          Use cuSPARSE CSR instead of EHYB
-t <tol>   CG tolerance (default: 1e-12)
-i <max>   Max CG iterations (default: 2000)
-f <freq>  Convergence check batch size (default: 10)
```

## Expected Performance (RTX 6000 Ada, P1, 200 steps)

| Backend | Simulation Time | Speedup |
|---------|-----------------|---------|
| EHYB    | ~2056 ms        | 1.36x   |
| cuSPARSE| ~2797 ms        | baseline|

MFEM setup (mesh + assembly): ~5.3 s (one-time)
Preprocessing (mt-metis + EHYB): ~136 ms (one-time)
CG iterations: ~217 avg/step

## Visualization

```bash
python3 visualize_fast.py
```

Generates `heat_transfer_3d.png` showing temperature distribution on the gear casing.

## Notes

- The solver uses fused PCG kernels and async batch convergence checking for optimal GPU performance.
- EHYB preprocessing amortizes after ~37 steps (18.5% of a 200-step run).
- The heat transfer case demonstrates EHYB on a symmetric SPD matrix (avg 13.1 NNZ/row).
