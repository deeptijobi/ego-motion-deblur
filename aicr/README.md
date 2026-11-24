# Running EE5561 on AICR

Everything lives in `/scratch/jiabenchen_umass/yz/ee5561/` (code, env, data, synth, runs, preds,
outputs, job_logs, .cache). The account is shared with other projects: never touch jobs or files
outside this folder.

## Rules

- **The login node only requests and manages nodes** (`sbatch`, `salloc`, `squeue`, `scancel`).
  Everything else — rsync, ls, du, mkdir, pip, downloads, python — runs on a CPU or GPU node.
  From this machine, `aicr/remote.sh` does that through a short interactive CPU job.
- **At most 2 jobs for this project at a time** (pending or running, interactive included).
  Every job is named `ee5561`; `aicr/submit_limited.sh` waits for a free slot.
- Scratch is purged by mtime: uploads must land with fresh mtimes (remote.sh uses `tar x -m`; with rsync use `--no-t`).

## Steps

```bash
aicr/remote.sh open && aicr/remote.sh push && aicr/remote.sh close   # upload code (or: push --job <running job>)
ssh aicr 'cd /scratch/jiabenchen_umass/yz/ee5561/code && aicr/submit_limited.sh --no-wait aicr/setup.sbatch'
#   venv (torch cu128), TartanAir download + unzip, check_data.py
ssh aicr '... aicr/submit_limited.sh aicr/parallel.sbatch aicr/plans/01_synth.txt'      # synth/ + model.py checks
ssh aicr '... aicr/submit_limited.sh --partition=rtx-batch,b200-batch --time=24:00:00 aicr/parallel.sbatch aicr/plans/02_main.txt'
ssh aicr '... aicr/submit_limited.sh --partition=rtx-batch,b200-batch --time=24:00:00 aicr/parallel.sbatch aicr/plans/03_ablation.txt'
ssh aicr '... aicr/submit_limited.sh aicr/parallel.sbatch aicr/plans/04_eval.txt'       # after 02 + 03
aicr/remote.sh jobs
```

`parallel.sbatch` runs every line of a plan as its own process on one GPU, so one job slot
holds several experiments. Logs: `job_logs/parallel_<job>.log` and `job_logs/<job>_<line>.log`.
