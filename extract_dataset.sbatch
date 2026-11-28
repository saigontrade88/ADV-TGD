#!/bin/bash
#SBATCH --job-name=extract_celebamask
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=extract_%j.log

# Usage:
#   sbatch extract_dataset.sbatch /path/to/CelebAMask-HQ.zip /path/to/output_dir
# Defaults are used if no arguments are given.

ZIP_PATH="${1:-$PWD/CelebAMask-HQ.zip}"
OUT_DIR="${2:-$PWD/data}"
NPROC="${SLURM_CPUS_PER_TASK:-4}"

set -euo pipefail

if [ ! -f "$ZIP_PATH" ]; then
    echo "ERROR: zip not found: $ZIP_PATH" >&2
    exit 1
fi
mkdir -p "$OUT_DIR"

echo "Zip:     $ZIP_PATH"
echo "Output:  $OUT_DIR"
echo "Workers: $NPROC"
date

# Each worker opens the archive itself and extracts its own slice of the file list.
python - "$ZIP_PATH" "$OUT_DIR" "$NPROC" <<'EOF'
import sys, zipfile
from multiprocessing import Pool

zip_path, out_dir, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3])

def work(names):
    with zipfile.ZipFile(zip_path) as zf:
        for n in names:
            zf.extract(n, out_dir)
    return len(names)

with zipfile.ZipFile(zip_path) as zf:
    files = [i.filename for i in zf.infolist() if not i.is_dir()]

chunks = [files[i::nproc] for i in range(nproc)]   # interleaved: balances big/small files
print(f"{len(files)} files, {nproc} workers", flush=True)

with Pool(nproc) as p:
    done = sum(p.map(work, chunks))
print(f"Extracted {done} files", flush=True)
EOF

date
echo "Done. Contents of $OUT_DIR:"
ls "$OUT_DIR"
