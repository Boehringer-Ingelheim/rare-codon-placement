#!/bin/bash
#SBATCH --job-name=cds
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=1400G
#SBATCH --time=10-00:00:00
#SBATCH --output=./analysis/output_%j.txt
#SBATCH --error=./analysis/error_%j.txt

echo "Activating virtual environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

echo "Running Python script with srun..."
srun stdbuf -oL python $(pwd)/python/codon_structure_paper.py \
  --input rare-codon-placement.parquet \
  --output codon_structure_results.csv \
  --workdir codon_structure_work \
  --workers ${SLURM_CPUS_PER_TASK} \
  --conf-high 204 \
  --conf-low 153 \
  --boundary-width 3 \
  --rare-rscu 1.0 \
  --min-family-count 100 \
  --min-context-count 50 \
  --min-stratum-count 20 \
  --min-species 5 \
  --ramp-window 50 \
  --resume