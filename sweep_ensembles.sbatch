#!/bin/bash
#SBATCH --job-name=ens_sweep
#SBATCH --partition=nopreempt
#SBATCH --array=0-6
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:A100:1
#SBATCH --output=sweep_%A_%a.log
#SBATCH --mail-user=longdang@usf.edu
#SBATCH --mail-type=END,FAIL

# One array task per ensemble subset. Victim: FaceNet. Surrogate pool: IRSE50, MobileFace, IR152.
#
# Usage:
#   sbatch sweep_ensembles.sbatch                                  # default manifest, victim-based step selection
#   MANIFEST=pairs_val.json sbatch sweep_ensembles.sbatch
#   SELECT_BY=surrogate MANIFEST=pairs_val.json sbatch sweep_ensembles.sbatch
#   MAX_PAIRS=5 sbatch sweep_ensembles.sbatch                      # quick smoke test

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

MANIFEST="${MANIFEST:-pairs_manifest_updated.json}"
SELECT_BY="${SELECT_BY:-victim}"
VICTIM="${VICTIM:-FaceNet}"

SUBSETS=(
  "IRSE50"
  "MobileFace"
  "IR152"
  "IRSE50 MobileFace"
  "IRSE50 IR152"
  "MobileFace IR152"
  "IRSE50 MobileFace IR152"
)
SUBSET="${SUBSETS[$SLURM_ARRAY_TASK_ID]}"
TAG="$(echo "$SUBSET" | tr ' ' '+')__${SELECT_BY}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adv-tgd
unset LD_LIBRARY_PATH                       # system CUDA 11.4 libs clash with torch cu121

# /tmp is noexec here. Separate cache dirs per task so parallel tasks do not collide.
export TMPDIR="$HOME/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

echo "Task ${SLURM_ARRAY_TASK_ID}  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Subset: $SUBSET | victim: $VICTIM | select-by: $SELECT_BY | manifest: $MANIFEST | tag: $TAG"

for d in pretrained_model/assets/models; do
    [ -d "$d" ] || { echo "ERROR: missing directory $d" >&2; exit 1; }
done
[ -f "$MANIFEST" ] || [ "$MANIFEST" = "pairs_manifest_updated.json" ] || { echo "ERROR: missing $MANIFEST" >&2; exit 1; }

EXTRA=()
[ -n "${MAX_PAIRS:-}" ] && EXTRA+=(--max-pairs "$MAX_PAIRS")

date
# $SUBSET is intentionally unquoted so each model name becomes its own argument.
python -u main.py --train-frs $SUBSET --victim "$VICTIM" --manifest "$MANIFEST" \
    --select-by "$SELECT_BY" --tag "$TAG" ${EXTRA[@]+"${EXTRA[@]}"}
status=$?
date
echo "exit status: $status"
exit $status
