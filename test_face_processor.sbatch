#!/bin/bash
#SBATCH --job-name=test_faceproc
#SBATCH --partition=nopreempt
#SBATCH --nodelist=GPU2
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --output=test_faceproc_%j.log

# Usage: sbatch test_face_processor.sbatch [img1 img2 img3]
# Default images are the first three in celeba-hq_sample/src/.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Environment (conda env name taken from your cluster prompt)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adv-tgd
unset LD_LIBRARY_PATH                       # system CUDA 11.4 libs clash with torch cu121

# /tmp is noexec here: keep compile caches somewhere executable
export TMPDIR="$HOME/tmp"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

if [ "$#" -ge 3 ]; then
    IMGS=("$1" "$2" "$3")
else
    mapfile -t IMGS < <(ls celeba-hq_sample/src/*.jpg 2>/dev/null | sort -V | head -3)
fi
if [ "${#IMGS[@]}" -lt 3 ]; then
    echo "ERROR: need 3 images, found ${#IMGS[@]}" >&2
    exit 1
fi

echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Images: ${IMGS[*]}"

# echo; echo "===== TEST 1: single image ====="
# python face_processor.py --image "${IMGS[0]}" --out fp_test_single

echo; echo "===== TEST 2: batch of three images (one process, model loaded once) ====="
python face_processor.py --image "${IMGS[@]}" --out fp_test_batch
