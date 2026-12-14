#!/usr/bin/env bash
# build.sh: build the EHYB objects, both simulations, the standalone SpMV driver and, if Ginkgo
# 1.11.0 is installed at GINKGO_DIR, the Ginkgo programs.
#
# Usage:  bash reproduce/build.sh
#   CUDA_HOME   CUDA installation (required)
#   GINKGO_DIR  Ginkgo install prefix (default: $HOME/ginkgo-1.11.0/install, as made by build_ginkgo.sh)
#   ARCH        compute capability for the standalone drivers (default 89; the simulations are
#               built for sm_80, sm_89 and sm_90)
set -euo pipefail
: "${CUDA_HOME:?set CUDA_HOME to the CUDA installation}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GINKGO_DIR=${GINKGO_DIR:-$HOME/ginkgo-1.11.0/install}
ARCH=${ARCH:-89}
export PATH=$CUDA_HOME/bin:$PATH

make -C "$REPO/EHYB" CUDA_HOME="$CUDA_HOME"
make -C "$REPO/heat_transfer" CUDA_HOME="$CUDA_HOME"
make -C "$REPO/CFD" CUDA_HOME="$CUDA_HOME"
make -C "$REPO/benchmarks/spmv_legacy" CUDA_HOME="$CUDA_HOME" ARCH="$ARCH" r2_bench

built="EHYB objects, heat_transfer/heat3d_gpu, CFD/navier_helmet_gpu, CFD/navier_helmet_cusparse, benchmarks/spmv_legacy/r2_bench"
if [ -f "$GINKGO_DIR/include/ginkgo/ginkgo.hpp" ]; then
    make -C "$REPO/heat_transfer" CUDA_HOME="$CUDA_HOME" GINKGO_DIR="$GINKGO_DIR" heat3d_ginkgo
    make -C "$REPO/CFD" CUDA_HOME="$CUDA_HOME" GINKGO_DIR="$GINKGO_DIR" navier_helmet_ginkgo
    GL=$(ls -d "$GINKGO_DIR/lib64" 2> /dev/null || echo "$GINKGO_DIR/lib")
    CT=$(ls -d "$CUDA_HOME/targets/x86_64-linux" 2> /dev/null || echo "$CUDA_HOME")
    g++ -O3 -std=c++17 -I"$GINKGO_DIR/include" -I"$CT/include" "$REPO/benchmarks/ginkgo/gko_spmv.cpp" \
        -L"$GL" -Wl,-rpath,"$GL" -lginkgo -lginkgo_omp -lginkgo_cuda -lginkgo_reference -lginkgo_hip \
        -lginkgo_dpcpp -lginkgo_device -L"$CT/lib" -Wl,-rpath-link,"$CT/lib" -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib" -lcudart \
        -o "$REPO/benchmarks/ginkgo/gko_spmv"
    built="$built, heat_transfer/heat3d_ginkgo, CFD/navier_helmet_ginkgo, benchmarks/ginkgo/gko_spmv"
else
    echo "Ginkgo not found at $GINKGO_DIR: the Ginkgo programs are not built (see reproduce/build_ginkgo.sh)."
fi
echo "BUILD OK: $built"
