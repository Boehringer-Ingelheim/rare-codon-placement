#!/bin/bash
# Runs the whole pipeline, each stage waiting for the one before it:  bash master-batch.sh
#   1 getcds  2 combinecds  3 checkstructure  4 getstructure  5 mergestructure  6 analyze  (scripts in batch/)
set -euo pipefail

# ---- settings: set here or export beforehand; do not commit real values ----
export CONDA_ENV="${CONDA_ENV:-}"                # REQUIRED: conda environment name or path used by every job
export NCBI_EMAIL="${NCBI_EMAIL:-}"              # contact email sent with NCBI requests (optional)
export NCBI_API_KEY="${NCBI_API_KEY:-}"          # optional; raises the NCBI rate limit from 3 to 10 requests/s
S4PRED_REPO=https://github.com/psipred/s4pred.git
S4PRED_COMMIT=7f309dfc9a8155efdf30113fb4cb0affb40aeb7e   # the S4PRED version the analysis used
S4PRED_WEIGHTS_URL=http://bioinfadmin.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz
S4PRED_WEIGHTS_MD5=e04ad7d10b61551f7e07a86b65bb88dc
# -----------------------------------------------------------------------------

[ -n "$CONDA_ENV" ] || { echo "Set CONDA_ENV at the top of master-batch.sh (conda environment name or path)" >&2; exit 1; }

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
mkdir -p cds-logs sslogs logs analysis

# S4PRED is not stored in this repo: fetch it into s4pred/, next to the custom files already there (s4batch.py etc.)
if [ ! -f s4pred/network.py ]; then
    tmp=$(mktemp -d)
    git clone -q "$S4PRED_REPO" "$tmp/s4pred"
    mkdir -p s4pred
    git -C "$tmp/s4pred" archive "$S4PRED_COMMIT" | tar -x -C s4pred
    rm -rf "$tmp"
fi
[ -f s4pred/s4batch.py ] || { echo "s4pred/s4batch.py is missing (custom batched engine used by annotate_ss.py)" >&2; exit 1; }

# S4PRED does not ship its trained weights, so download them once
if ! ls s4pred/weights/weights_{1..5}.pt >/dev/null 2>&1; then
    wget -O s4pred/weights.tar.gz "$S4PRED_WEIGHTS_URL"
    echo "$S4PRED_WEIGHTS_MD5  s4pred/weights.tar.gz" | md5sum -c -
    tar -xzf s4pred/weights.tar.gz -C s4pred
    rm s4pred/weights.tar.gz
fi

submit() { sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1; }

cds=$(submit batch/getcds.sh)
combine=$(submit --dependency=afterok:$cds batch/combinecds.sh)
check=$(submit --dependency=afterok:$combine batch/checkstructure.sh)
structure=$(submit --dependency=afterok:$check batch/getstructure.sh)
merge=$(submit --dependency=afterok:$structure batch/mergestructure.sh)
analyze=$(submit --dependency=afterok:$merge batch/analyze.sh)

echo "getcds $cds -> combinecds $combine -> checkstructure $check -> getstructure $structure -> mergestructure $merge -> analyze $analyze"