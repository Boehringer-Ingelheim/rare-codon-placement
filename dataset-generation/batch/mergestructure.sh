#!/bin/bash
#SBATCH --job-name=cds
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=1000G
#SBATCH --time=10-00:00:00
#SBATCH --output=./logs/merge_output_%j.txt
#SBATCH --error=./logs/merge_error_%j.txt


echo "Activating virtual environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

echo "Running Python script with srun..."
srun stdbuf -oL python $(pwd)/python/merge_ss_into_dataset.py     --main full-cds-dataset.parquet     --shards-dir ss_shards     --out rare-codon-placement.parquet
