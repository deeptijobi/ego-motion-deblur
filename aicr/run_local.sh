#!/usr/bin/env bash
# Local counterpart of parallel.sbatch: every line of a plan runs as its own process on this
# machine's GPU, all at once. Logs: outputs/logs/local_<plan>_<n>.log
#   aicr/run_local.sh aicr/plans/03_ablation_local.txt
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLAN=$(readlink -f "$1"); tag=$(basename "$PLAN" .txt)
mkdir -p "$ROOT/outputs/logs"; cd "$ROOT/deblur"
n=0; pids=()
while IFS= read -r line || [ -n "$line" ]; do
    [[ -z "${line// }" || "$line" == \#* ]] && continue
    n=$((n + 1)); log="$ROOT/outputs/logs/local_${tag}_${n}.log"
    cmd=$(echo "$line" | sed "s#\(^\|&& *\)\([a-z_]*\.py\)#\1python3 \2#g")
    echo "[$n] $cmd -> $log"
    bash -c "$cmd" > "$log" 2>&1 & pids+=($!)
done < "$PLAN"
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" && echo "[$((i + 1))] ok" || { echo "[$((i + 1))] FAILED"; fail=1; }; done
echo "PLAN_DONE fail=$fail"; exit $fail
