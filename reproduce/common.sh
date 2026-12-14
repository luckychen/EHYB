# common.sh: settings and helpers shared by run_apps.sh and run_spmv.sh (sourced, not run).
#
#   CUDA_HOME        CUDA installation (required; used for the run-time library path)
#   EHYB_GPU_UUID    optional: bind every process to this GPU (CUDA_VISIBLE_DEVICES), let each
#                    program verify the UUID (R3_EXPECT_UUID; a mismatch ends it with status 3),
#                    record the GPU state around each run and wait until no other process
#                    computes on that GPU before starting a run
#   OMP_NUM_THREADS  threads for mt-METIS (default 16, as in the paper)

: "${CUDA_HOME:?set CUDA_HOME to the CUDA installation}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
if [ -n "${EHYB_GPU_UUID:-}" ]; then
    export CUDA_VISIBLE_DEVICES=$EHYB_GPU_UUID
    export R3_EXPECT_UUID=$EHYB_GPU_UUID
fi

# wait_idle: with EHYB_GPU_UUID set, wait until no compute process runs on that GPU
# (at most 10 minutes, then stop with status 86).
wait_idle() {
    [ -n "${EHYB_GPU_UUID:-}" ] || return 0
    command -v nvidia-smi > /dev/null || return 0
    local i
    for i in $(seq 1 20); do
        if ! nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -q "$EHYB_GPU_UUID"; then
            return 0
        fi
        sleep 30
    done
    echo "GPU $EHYB_GPU_UUID has been busy for 10 minutes; stopping." | tee -a "$OUT/runs.txt"
    exit 86
}

# gpu_state <tag> <before|after>: one line in $OUT/gpu_state.txt (time, temperature in C, power
# in W, SM clock in MHz, throttle reasons, utilisation in %, memory used in MiB).
gpu_state() {
    [ -n "${EHYB_GPU_UUID:-}" ] || return 0
    command -v nvidia-smi > /dev/null || return 0
    local s
    s=$(nvidia-smi -i "$EHYB_GPU_UUID" \
        --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active,utilization.gpu,memory.used \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1)
    echo "$1 $2 ${s:-QUERY_FAILED}" >> "$OUT/gpu_state.txt"
}

# record_env <file>: what was used (repository commit, compiler, GPU).
record_env() {
    {
        echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "repository_commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "nvcc: $("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | tail -n 1)"
        echo "OMP_NUM_THREADS: $OMP_NUM_THREADS"
        echo "EHYB_GPU_UUID: ${EHYB_GPU_UUID:-not set}"
        if [ -n "${EHYB_GPU_UUID:-}" ] && command -v nvidia-smi > /dev/null; then
            nvidia-smi -i "$EHYB_GPU_UUID" --query-gpu=name,uuid,driver_version,power.limit --format=csv,noheader
        fi
    } > "$1"
}
