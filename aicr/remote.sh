#!/usr/bin/env bash
# Run from THIS machine. AICR rule: the login node only requests and manages nodes
# (sbatch / salloc / squeue / scancel). File transfers, ls, du, python ... all go through a
# short interactive CPU job named ee5561 (it counts toward the project's 2-job limit).
#
#   aicr/remote.sh open [minutes]      request the shell node (default 60 min, 2 CPUs)
#   aicr/remote.sh run '<command>'     run a command on it, in the project root
#   aicr/remote.sh push                copy this repo to $R/code (fresh mtimes: scratch purges by mtime)
#   aicr/remote.sh pull <path> <dest>  copy $R/<path> into the local folder <dest>
#   aicr/remote.sh push|run|pull --job <id> ...   use another running ee5561 job's node instead
#   aicr/remote.sh close               release the shell node
#   aicr/remote.sh jobs                list this project's jobs
set -euo pipefail
HOST=aicr
R=/scratch/jiabenchen_umass/yz/ee5561
NAME=ee5561
TAG=ee5561-shell                       # Slurm comment that marks the interactive job
REPO=$(cd "$(dirname "$0")/.." && pwd)

login() {   # ssh's exit status is kept; the shared account's banner line is dropped
    ssh -o BatchMode=yes "$HOST" "$@" 2>&1 | { grep -v '^\[留言' || true; }
    return "${PIPESTATUS[0]}"
}
shell_id() { login "squeue -u \$USER -n $NAME -h -o '%i %k'" | awk -v t="$TAG" '$2 == t {print $1; exit}'; }
need_id() {
    id=${JOB:-$(shell_id)}
    [ -n "$id" ] || { echo "no shell node; run: aicr/remote.sh open" >&2; exit 1; }
    echo "$id"
}

JOB=
if [ "${2:-}" = "--job" ]; then JOB=$3; set -- "$1" "${@:4}"; fi
case "${1:-}" in
open)
    [ -n "$(shell_id)" ] && { echo "shell node already open: $(shell_id)"; exit 0; }
    n=$(login "squeue -u \$USER -n $NAME -h" | wc -l)
    [ "$n" -lt 2 ] || { echo "ee5561 already has $n jobs (limit 2)" >&2; exit 1; }
    login "salloc --no-shell --job-name=$NAME --comment=$TAG --partition=cpu --cpus-per-task=2 \
           --mem=8G --time=${2:-60}"
    for _ in $(seq 60); do
        st=$(login "squeue -u \$USER -n $NAME -h -o '%k %T'" | awk -v t="$TAG" '$1 == t {print $2}')
        [ "$st" = RUNNING ] && { echo "shell node $(shell_id) running"; exit 0; }
        sleep 5
    done
    echo "shell node still pending: $(shell_id)" ;;
run)
    id=$(need_id); shift
    login "srun --jobid=$id --overlap bash -c 'cd $R && $*'" ;;
push)
    # tar through srun (rsync's protocol hangs over srun's stdio); x -m: files get the current
    # mtime, which keeps them safe from the scratch purge (same as rsync --no-t)
    id=$(need_id)
    tar czf - -C "$REPO" --exclude=./data --exclude=./data_zips --exclude=./synth --exclude=./runs \
        --exclude=./preds --exclude=./outputs --exclude=__pycache__ . \
        | login "srun --jobid=$id --overlap bash -c 'mkdir -p $R/code && tar xzmf - -C $R/code'" \
        && echo "pushed $REPO -> $R/code" || { echo "push FAILED" >&2; exit 1; } ;;
pull)
    id=$(need_id); mkdir -p "$3"
    ssh -o BatchMode=yes "$HOST" "srun --jobid=$id --overlap tar czf - -C $R $2" 2>/dev/null \
        | tar xzf - -C "$3" ;;
close)
    id=$(shell_id); [ -n "$id" ] && login "scancel $id" && echo "released $id" || echo "no shell node" ;;
jobs)
    login "squeue -u \$USER -n $NAME -o '%.10i %.14P %.9T %.10M %.10l %.14k %R'" ;;
*)
    sed -n 2,13p "$0"; exit 1 ;;
esac
