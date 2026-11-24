#!/usr/bin/env bash
# One-time setup on a CPU node: project venv (torch cu128 for B200 / RTX PRO 6000),
# TartanAir download + unzip into $R/data, and the data/synth/runs/... links inside $CODE.
#   aicr/submit_limited.sh --no-wait aicr/setup.sbatch
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/jiabenchen_umass/yz/ee5561/job_logs/setup_%j.log
set -euo pipefail
source /scratch/jiabenchen_umass/yz/ee5561/code/aicr/env.sh
cd "$R"

if [ ! -x "$PY" ]; then
    /apps/aicr/packages/miniforge3/25.3.0-3/3fiwftn/bin/python3 -m venv "$R/env"
    "$PY" -m pip install -q --upgrade pip
    "$PY" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
    "$PY" -m pip install -q numpy scipy pillow scikit-image matplotlib pyyaml boto3
fi
"$PY" -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda build', torch.version.cuda)"

# Folders live next to code/; the scripts expect them inside the project root (= code/).
for d in data synth runs preds outputs; do
    mkdir -p "$R/$d"
    [ -e "$CODE/$d" ] || ln -s "$R/$d" "$CODE/$d"
done

"$PY" "$CODE/aicr/download_tartanair.py" "$R"
"$PY" "$CODE/deblur/check_data.py"
echo SETUP_DONE
