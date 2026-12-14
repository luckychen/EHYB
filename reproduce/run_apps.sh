#!/usr/bin/env bash
# run_apps.sh: rerun the application measurements of the paper, one process at a time.
#
# Usage:  bash reproduce/run_apps.sh <out_dir> <heat|cfd|cfdka|ginkgo>
#
#   heat     heat transfer table: EHYB and cuSPARSE CSR (default, ALG1 and ALG2 with preprocessing)
#   cfd      CFD table, matrix update every 5 steps: the same configurations
#   cfdka    CFD with the matrix updated every 2 and every 1 steps: EHYB and cuSPARSE CSR ALG1
#   ginkgo   comparison with Ginkgo's solvers (needs heat3d_ginkgo and navier_helmet_ginkgo):
#            EHYB and cuSPARSE with convergence tested in every iteration, Ginkgo CG (CSR, SELL-P)
#            and Ginkgo BiCGSTAB (CSR default and classical strategies)
#
# Environment: see common.sh (CUDA_HOME required; EHYB_GPU_UUID recommended).
#   RUNS  runs per configuration (default: 5 for heat, 3 otherwise, as in the paper)
#
# Writes <out_dir>/logs/<config>_r<k>.log (one per run), <out_dir>/dumps/ (heat: final temperature),
# <out_dir>/runs.txt (exit status of every run), <out_dir>/gpu_state.txt, <out_dir>/env_<group>.txt.
# Then:   python3 reproduce/summarize.py <out_dir>
set -uo pipefail
OUT=${1:?usage: run_apps.sh <out_dir> <heat|cfd|cfdka|ginkgo>}
WHAT=${2:?usage: run_apps.sh <out_dir> <heat|cfd|cfdka|ginkgo>}
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
H=$REPO/heat_transfer
C=$REPO/CFD
mkdir -p "$OUT/logs" "$OUT/dumps"
OUT=$(cd "$OUT" && pwd)

HEAT_ARGS="-d 0 -s 200 -m gear_casing.mesh -p physics.yaml"
CFD_ARGS="-m helmet.mesh -n 4000 -dt 5e-4 -kA 5"

need() { for b in "$@"; do [ -x "$b" ] || { echo "missing program $b (run reproduce/build.sh)"; exit 2; }; done; }

# run_one <tag> <work dir> <R3_CUSPARSE_ALG value> <command ...>
NRUN=0
NFAIL=0
run_one() {
    local tag=$1 dir=$2 alg=$3
    shift 3
    wait_idle
    gpu_state "$tag" before
    local t0
    t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    ( cd "$dir" && echo "\$ R3_CUSPARSE_ALG=$alg $*" && env R3_CUSPARSE_ALG="$alg" "$@" ) > "$OUT/logs/$tag.log" 2>&1
    local rc=$?
    gpu_state "$tag" after
    echo "$t0 $tag rc=$rc" | tee -a "$OUT/runs.txt"
    NRUN=$((NRUN + 1))
    [ "$rc" -eq 0 ] || NFAIL=$((NFAIL + 1))
}

record_env "$OUT/env_$WHAT.txt"
case "$WHAT" in
heat)
    need "$H/heat3d_gpu"
    for r in $(seq 1 "${RUNS:-5}"); do
        run_one heat_ehyb_r$r        "$H" default  ./heat3d_gpu $HEAT_ARGS    -o "$OUT/dumps/heat_ehyb_r$r.bin"
        run_one heat_ehyb_auxpre_r$r "$H" alg1_pre ./heat3d_gpu $HEAT_ARGS    -o "$OUT/dumps/heat_ehyb_auxpre_r$r.bin"
        run_one heat_csr_default_r$r "$H" default  ./heat3d_gpu $HEAT_ARGS -c -o "$OUT/dumps/heat_csr_default_r$r.bin"
        run_one heat_csr_alg1pre_r$r "$H" alg1_pre ./heat3d_gpu $HEAT_ARGS -c -o "$OUT/dumps/heat_csr_alg1pre_r$r.bin"
        run_one heat_csr_alg2pre_r$r "$H" alg2_pre ./heat3d_gpu $HEAT_ARGS -c -o "$OUT/dumps/heat_csr_alg2pre_r$r.bin"
    done ;;
cfd)
    need "$C/navier_helmet_gpu" "$C/navier_helmet_cusparse"
    for r in $(seq 1 "${RUNS:-3}"); do
        run_one cfd_ehyb_r$r        "$C" default  ./navier_helmet_gpu      $CFD_ARGS
        run_one cfd_ehyb_auxpre_r$r "$C" alg1_pre ./navier_helmet_gpu      $CFD_ARGS
        run_one cfd_csr_default_r$r "$C" default  ./navier_helmet_cusparse $CFD_ARGS
        run_one cfd_csr_alg1pre_r$r "$C" alg1_pre ./navier_helmet_cusparse $CFD_ARGS
        run_one cfd_csr_alg2pre_r$r "$C" alg2_pre ./navier_helmet_cusparse $CFD_ARGS
    done ;;
cfdka)
    need "$C/navier_helmet_gpu" "$C/navier_helmet_cusparse"
    for r in $(seq 1 "${RUNS:-3}"); do
        for ka in 2 1; do
            run_one cfd_ka${ka}_ehyb_r$r        "$C" default  ./navier_helmet_gpu      -m helmet.mesh -n 4000 -dt 5e-4 -kA $ka
            run_one cfd_ka${ka}_csr_alg1pre_r$r "$C" alg1_pre ./navier_helmet_cusparse -m helmet.mesh -n 4000 -dt 5e-4 -kA $ka
        done
    done ;;
ginkgo)
    need "$H/heat3d_gpu" "$H/heat3d_ginkgo" "$C/navier_helmet_gpu" "$C/navier_helmet_cusparse" "$C/navier_helmet_ginkgo"
    for r in $(seq 1 "${RUNS:-3}"); do
        run_one gko_ehyb_f1_r$r        "$H" default  ./heat3d_gpu    $HEAT_ARGS    -f 1 -o "$OUT/dumps/gko_ehyb_f1_r$r.bin"
        run_one gko_csr_alg1pre_f1_r$r "$H" alg1_pre ./heat3d_gpu    $HEAT_ARGS -c -f 1 -o "$OUT/dumps/gko_csr_alg1pre_f1_r$r.bin"
        run_one gko_ginkgo_csr_r$r     "$H" default  ./heat3d_ginkgo $HEAT_ARGS -g csr   -o "$OUT/dumps/gko_ginkgo_csr_r$r.bin"
        run_one gko_ginkgo_sellp_r$r   "$H" default  ./heat3d_ginkgo $HEAT_ARGS -g sellp -o "$OUT/dumps/gko_ginkgo_sellp_r$r.bin"
    done
    for r in $(seq 1 "${RUNS:-3}"); do
        run_one cfd_ehyb_cf1_r$r          "$C" alg1_pre ./navier_helmet_gpu      $CFD_ARGS -cf 1
        run_one cfd_csr_alg1pre_cf1_r$r   "$C" alg1_pre ./navier_helmet_cusparse $CFD_ARGS -cf 1
        run_one cfd_gko_csr_r$r           "$C" alg1_pre ./navier_helmet_ginkgo   $CFD_ARGS -g csr
        run_one cfd_gko_csr_classical_r$r "$C" alg1_pre ./navier_helmet_ginkgo   $CFD_ARGS -g csr_classical
    done ;;
*)
    echo "unknown group $WHAT (use heat, cfd, cfdka or ginkgo)"; exit 2 ;;
esac
echo "DONE group=$WHAT runs=$NRUN nonzero_exit=$NFAIL" | tee -a "$OUT/runs.txt"
[ "$NFAIL" -eq 0 ]
