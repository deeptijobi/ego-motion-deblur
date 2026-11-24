#!/usr/bin/env bash
# Submit an EE5561 job without exceeding the project limit (2 jobs named ee5561, pending or running).
# Waits for a free slot, then runs sbatch with the given args and prints the job id.
#   aicr/submit_limited.sh [--no-wait] <sbatch args...>
set -uo pipefail
source "$(dirname "$0")/env.sh"
WAIT=1; if [ "${1:-}" = "--no-wait" ]; then WAIT=0; shift; fi
while :; do
    n=$(squeue -u "$USER" --name="$JOB_NAME" -h -o %i | wc -l)
    [ "$n" -lt "$JOB_LIMIT" ] && break
    [ "$WAIT" = 0 ] && { echo "ee5561 already has $n jobs (limit $JOB_LIMIT); not submitting" >&2; exit 1; }
    sleep 60
done
sbatch --parsable --job-name="$JOB_NAME" "$@"
