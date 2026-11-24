#!/usr/bin/env bash
# Run every line of a plan file as its own process, all at the same time, then wait.
# With --gres=gpu:N the lines go to the N GPUs round-robin (line 1 -> GPU 0, line 2 -> GPU 1, ...),
# so put the heaviest runs first to spread them.
# A line is the arguments of a python script in deblur/ (e.g. "train.py --model ours --seed 1 --bf16").
# Lines starting with # are skipped. Each line logs to job_logs/<jobid>_<n>.log.
# "&&" chains inside a line run in order (e.g. train, then predict).
#   aicr/submit_limited.sh --partition=rtx-batch --time=12:00:00 aicr/parallel.sbatch aicr/plans/<plan>.txt
#SBATCH --partition=rtx-devel,rtx-batch,b200-devel,b200-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/jiabenchen_umass/yz/ee5561/job_logs/parallel_%j.log
set -uo pipefail
source /scratch/jiabenchen_umass/yz/ee5561/code/aicr/env.sh
PLAN=$(readlink -f "$1")
cd "$CODE/deblur"
echo "node $(hostname)  job $SLURM_JOB_ID  partition $SLURM_JOB_PARTITION  plan $PLAN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NGPU=$(nvidia-smi -L | wc -l)
n=0; pids=()
while IFS= read -r line || [ -n "$line" ]; do
    [[ -z "${line// }" || "$line" == \#* ]] && continue
    n=$((n + 1))
    log="$R/job_logs/${SLURM_JOB_ID}_${n}.log"
    cmd=$(echo "$line" | sed "s#\(^\|&& *\)\([a-z_]*\.py\)#\1$PY \2#g")
    gpu=$(( (n - 1) % NGPU ))
    echo "[$n] gpu $gpu: $cmd  -> $log"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$log" 2>&1 &
    pids+=($!)
done < "$PLAN"
fail=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then echo "[$((i + 1))] ok"; else echo "[$((i + 1))] FAILED"; fail=1; fi
done
echo "PLAN_DONE fail=$fail"
exit $fail
