#!/bin/bash
#SBATCH --job-name=check_manifests
#SBATCH --partition=general
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=check_manifests_%j.log

# CPU-only; only reads JSON files (no conda environment needed beyond a Python 3).
# Usage:
#   sbatch run_check_manifests.sbatch                                  # pairs_val.json pairs_test.json
#   MANIFESTS="pairs_val.json pairs_test.json" LIST=1 sbatch run_check_manifests.sbatch

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

MANIFESTS="${MANIFESTS:-pairs_val.json pairs_test.json}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adv-tgd

[ -f check_manifests.py ] || { echo "ERROR: missing check_manifests.py" >&2; exit 1; }

EXTRA=()
[ -n "${LIST:-}" ] && EXTRA+=(--list)

echo "Node: $(hostname)  manifests: $MANIFESTS"
# $MANIFESTS is intentionally unquoted so each file becomes its own argument.
python check_manifests.py $MANIFESTS ${EXTRA[@]+"${EXTRA[@]}"}
status=$?
echo "exit status: $status"
exit $status
