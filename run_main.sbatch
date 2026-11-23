#!/bin/bash
#SBATCH --job-name=adv_tgd_main
#SBATCH --partition=nopreempt
#SBATCH --nodelist=GPU2
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --output=run_main_%j.log

# Usage:
#   sbatch run_main.sbatch               # main method only
#   sbatch run_main.sbatch --ablation    # full ablation study

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adv-tgd
unset LD_LIBRARY_PATH                       # system CUDA 11.4 libs clash with torch cu121

# /tmp is noexec here: keep compile caches somewhere executable
export TMPDIR="$HOME/tmp"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

echo "Job:  ${SLURM_JOB_ID:-local}   Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cudnn', torch.backends.cudnn.version())"
echo "Args: $*"

# Fail early if inputs are missing
for d in pretrained_model/assets/models celeba-hq_sample/src celeba-hq_sample/target; do
    [ -d "$d" ] || { echo "ERROR: missing directory $d" >&2; exit 1; }
done

date
python -u main.py "$@"
status=$?
date

echo "main.py exit status: $status"
echo "Skipped pairs: $(grep -c -i 'skipping pair' "run_main_${SLURM_JOB_ID:-x}.log" 2>/dev/null || true)"
exit $status
