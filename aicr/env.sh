# shared settings for all ee5561 AICR jobs, source it
export R=/scratch/jiabenchen_umass/yz/ee5561  # project root on AICR
export CODE=$R/code  # this repo (PROJECT_ROOT of the scripts)
export PY=$R/env/bin/python  # venv from aicr/setup.sbatch
export JOB_NAME=ee5561
export JOB_LIMIT=2  # max jobs (pending or running) for this project
export PYTHONUNBUFFERED=1
export PIP_CACHE_DIR=$R/.cache/pip
export XDG_CACHE_HOME=$R/.cache  # keep caches inside the project folder
export MPLCONFIGDIR=$R/.cache/matplotlib
export TORCH_HOME=$R/.cache/torch
