#!/bin/bash
case "${1:-}" in
    1|2) ranks="$1" ;;
    *) printf 'Usage: %s <1|2>\n' "$0" >&2; exit 2 ;;
esac

source /polusfs/setenv/setup.SMPI || exit 1
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
binary="$root/solver_mpi_cuda"
run_dir="$root/load_${ranks}gpu_${LSB_JOBID}"
mkdir "$run_dir"
cd "$run_dir"

printf 'Run directory: %s\n' "$run_dir"
hostname
nvidia-smi -L

(
    echo 'timestamp,index,uuid,gpu_util_percent,memory_used_mib,memory_total_mib'
    while true; do
        nvidia-smi \
            --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total \
            --format=csv,noheader,nounits || exit 1
        {
            date '+%F %T'
            nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
                --format=csv,noheader
        } >> gpu_processes.log
        sleep 1
    done
) > gpu_usage.csv &
monitor_pid=$!

cleanup() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
}
trap cleanup EXIT

mpiexec -n "$ranks" "$binary"
