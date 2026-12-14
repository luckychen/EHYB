#!/usr/bin/env bash
# build_ginkgo.sh: build Ginkgo 1.11.0 (the version used in the paper) with its CUDA backend.
#
# Usage:  bash reproduce/build_ginkgo.sh [prefix]     (default prefix: $HOME/ginkgo-1.11.0)
#   CUDA_HOME          CUDA installation (required)
#   CUDA_ARCH          CUDA architecture to build for (default 89, the RTX 6000 Ada)
#   JOBS               parallel compile jobs (default 8)
#   NVTX3_INCLUDE_DIR  only if CMake cannot find the NVTX3 headers of your CUDA installation
#
# The source goes to <prefix>/src, the build to <prefix>/build, the installation to
# <prefix>/install (pass that directory as GINKGO_DIR to build.sh and the Makefiles).
# No GPU is used: with CUDA_ARCH given, Ginkgo does not probe the installed GPUs.
set -euo pipefail
: "${CUDA_HOME:?set CUDA_HOME to the CUDA installation}"
P=${1:-$HOME/ginkgo-1.11.0}
mkdir -p "$P"
P=$(cd "$P" && pwd)
if [ ! -d "$P/src/.git" ]; then
    git clone --depth 1 --branch v1.11.0 https://github.com/ginkgo-project/ginkgo.git "$P/src"
fi
echo "Ginkgo source commit: $(git -C "$P/src" rev-parse HEAD)  (tag v1.11.0 is 4c77a5d826bd1597fd093f39c47688f8cc735690)"
EXTRA=()
if [ -n "${NVTX3_INCLUDE_DIR:-}" ]; then EXTRA+=("-DNVTX3_INCLUDE_DIR=$NVTX3_INCLUDE_DIR"); fi
cmake -S "$P/src" -B "$P/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P/install" \
    -DGINKGO_BUILD_CUDA=ON -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-89}" \
    -DGINKGO_BUILD_OMP=OFF -DGINKGO_BUILD_MPI=OFF -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF \
    -DGINKGO_BUILD_REFERENCE=ON -DGINKGO_BUILD_TESTS=OFF -DGINKGO_BUILD_EXAMPLES=OFF \
    -DGINKGO_BUILD_BENCHMARKS=OFF -DGINKGO_BUILD_HWLOC=OFF ${EXTRA[@]+"${EXTRA[@]}"}
cmake --build "$P/build" -j "${JOBS:-8}"
cmake --install "$P/build"
ls "$P"/install/lib*/libginkgo*.so
echo "GINKGO OK: installed in $P/install"
