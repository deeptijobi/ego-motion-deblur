# Shared settings for every EE5561 AICR job. Source it; do not run it.
export R=/scratch/jiabenchen_umass/yz/ee5561          # project root on AICR
export CODE=$R/code                                    # this repo (PROJECT_ROOT of the scripts)
export PY=$R/env/bin/python                            # project venv (aicr/setup.sbatch)
export JOB_NAME=ee5561                                 # every job uses this name
export JOB_LIMIT=2                                     # at most 2 jobs (pending or running) for this project
export PYTHONUNBUFFERED=1
export PIP_CACHE_DIR=$R/.cache/pip
export XDG_CACHE_HOME=$R/.cache                        # keep every cache inside the project folder
export MPLCONFIGDIR=$R/.cache/matplotlib
export TORCH_HOME=$R/.cache/torch
