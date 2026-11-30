#!/bin/bash
# Runs the whole pipeline, each stage waiting for the one before it:  bash batch/master-batch.sh
#   1 getcds  2 combinecds  3 getstructure  4 mergestructure  5 analyze
set -euo pipefail

# ---- settings: set here or export beforehand; do not commit real values ----
export NCBI_EMAIL="${NCBI_EMAIL:-}"              # contact email sent with NCBI requests (optional)
export NCBI_API_KEY="${NCBI_API_KEY:-}"          # optional; raises the NCBI rate limit from 3 to 10 requests/s
export CONDA_ENV="${CONDA_ENV:-../../calmenv}"   # conda environment: path relative to dataset-generation/, or absolute
S4PRED_WEIGHTS_URL=http://bioinfadmin.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz
S4PRED_WEIGHTS_MD5=e04ad7d10b61551f7e07a86b65bb88dc
# -----------------------------------------------------------------------------

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
mkdir -p cds-logs sslogs logs analysis

# S4PRED does not ship its trained weights, so download them once
[ -d s4pred ] || { echo "s4pred/ not found: git clone https://github.com/psipred/s4pred s4pred and keep s4batch.py in it" >&2; exit 1; }
if ! ls s4pred/weights/weights_{1..5}.pt >/dev/null 2>&1; then
    wget -O s4pred/weights.tar.gz "$S4PRED_WEIGHTS_URL"
    echo "$S4PRED_WEIGHTS_MD5  s4pred/weights.tar.gz" | md5sum -c -
    tar -xzf s4pred/weights.tar.gz -C s4pred
    rm s4pred/weights.tar.gz
fi

submit() { sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1; }

cds=$(submit batch/getcds.sh)
combine=$(submit --dependency=afterok:$cds batch/combinecds.sh)
structure=$(submit --dependency=afterok:$combine batch/getstructure.sh)
merge=$(submit --dependency=afterok:$structure batch/mergestructure.sh)
analyze=$(submit --dependency=afterok:$merge batch/analyze.sh)

echo "getcds $cds -> combinecds $combine -> getstructure $structure -> mergestructure $merge -> analyze $analyze"