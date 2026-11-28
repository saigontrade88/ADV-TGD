#!/bin/bash
#SBATCH --job-name=make_manifests
#SBATCH --partition=general
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=make_manifests_%j.log

# CPU-only job: with identity labels the script only lists files, samples and writes JSON.
# Usage:
#   sbatch run_make_manifests.sbatch                         # smoke test: 30 val, 20 test
#   N_VAL=30 N_TEST=100 sbatch run_make_manifests.sbatch     # full split

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

N_VAL="${N_VAL:-30}"
N_TEST="${N_TEST:-20}"
N_TARGETS="${N_TARGETS:-5}"     # round-robin over this many fixed target identities per split (0 = off)
DATA=data/CelebAMask-HQ
IMG_DIR="$DATA/CelebA-HQ-img"
IDENTITY="$DATA/identity_CelebA.txt"
MAPPING="$DATA/CelebA-HQ-to-CelebA-mapping.txt"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adv-tgd
unset LD_LIBRARY_PATH

[ -d "$IMG_DIR" ] || { echo "ERROR: missing $IMG_DIR" >&2; exit 1; }
[ -f "$MAPPING" ] || { echo "ERROR: missing $MAPPING" >&2; exit 1; }
[ -f "$IDENTITY" ] || { echo "ERROR: missing $IDENTITY (copy identity_CelebA.txt there)" >&2; exit 1; }

echo "Node: $(hostname)  n_val=$N_VAL n_test=$N_TEST"
date
python make_manifests.py --img-dir "$IMG_DIR" \
    --identity-file "$IDENTITY" --mapping-file "$MAPPING" \
    --n-val "$N_VAL" --n-test "$N_TEST" --round-robin-targets "$N_TARGETS" --seed 0
status=$?
date
echo "exit status: $status"

if [ "$status" -eq 0 ]; then
    for f in pairs_val.json pairs_test.json; do
        echo "$f: $(grep -c '"pair_id"' "$f") pairs"
    done
fi
exit $status
