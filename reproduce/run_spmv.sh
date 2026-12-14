#!/usr/bin/env bash
# run_spmv.sh: standalone SpMV of one matrix, one variant per process (the paper's protocol).
#
# Usage:  bash reproduce/run_spmv.sh <file.mtx> <name> <out_dir> [variant ...]
#   Without a variant list: EHYB, cuSPARSE CSR and SELL (with and without preprocessing) and,
#   if benchmarks/ginkgo/gko_spmv is built, Ginkgo's formats.
#   EHYB_GPU_UUID  UUID of the GPU to use (required: the drivers verify it)
#   REPS           processes per variant (default 3)
# Environment: see common.sh.  Writes <out_dir>/<name>.<variant>.p<k>.json and .log; prints the
# median time per call of every process.
set -uo pipefail
M=${1:?usage: run_spmv.sh <file.mtx> <name> <out_dir> [variant ...]}
NAME=${2:?usage: run_spmv.sh <file.mtx> <name> <out_dir> [variant ...]}
OUT=${3:?usage: run_spmv.sh <file.mtx> <name> <out_dir> [variant ...]}
shift 3
: "${EHYB_GPU_UUID:?set EHYB_GPU_UUID to the UUID of the GPU to use (nvidia-smi -L)}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
R2B=$REPO/benchmarks/spmv_legacy/r2_bench
GKO=$REPO/benchmarks/ginkgo/gko_spmv
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
M=$(cd "$(dirname "$M")" && pwd)/$(basename "$M")

if [ $# -gt 0 ]; then
    VARS="$*"
else
    VARS="EHYB CSR_ALG1 CSR_ALG2 CSR_ALG1_pre CSR_ALG2_pre SELL_32 SELL_64 SELL_128 SELL_256 SELL_32_pre SELL_64_pre SELL_128_pre SELL_256_pre"
    if [ -x "$GKO" ]; then
        VARS="$VARS GKO_CSR_default GKO_CSR_classical GKO_CSR_load_balance GKO_CSR_merge_path GKO_CSR_sparselib GKO_CSR_automatical GKO_ELL GKO_SELLP GKO_HYBRID GKO_COO"
    fi
fi

record_env "$OUT/env_$NAME.txt"
sha256sum "$M" >> "$OUT/matrices.sha256"
NFAIL=0
for k in $(seq 0 $(( ${REPS:-3} - 1 ))); do
    for v in $VARS; do
        wait_idle
        tag=$NAME.$v.p$k
        gpu_state "$tag" before
        case "$v" in
            GKO_*) "$GKO" --matrix "$M" --name "$NAME" --expect-uuid "$EHYB_GPU_UUID" --variants "$v" \
                          --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1 ;;
            *)     "$R2B" --matrix "$M" --name "$NAME" --mode measure --expect-uuid "$EHYB_GPU_UUID" \
                          --variants "$v" --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1 ;;
        esac
        rc=$?
        gpu_state "$tag" after
        [ "$rc" -eq 0 ] || NFAIL=$((NFAIL + 1))
        t=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
v = d['variants'][0]
ms = v.get('median_ms', v.get('ms_median', -1))
print('%s %.3f us' % (v.get('status', '?'), ms * 1e3))" "$OUT/$tag.json" 2> /dev/null || echo "no result")
        echo "$tag rc=$rc $t" | tee -a "$OUT/runs.txt"
    done
done
echo "DONE matrix=$NAME nonzero_exit=$NFAIL" | tee -a "$OUT/runs.txt"
[ "$NFAIL" -eq 0 ]
