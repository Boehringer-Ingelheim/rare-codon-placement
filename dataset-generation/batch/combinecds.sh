#!/bin/bash
#SBATCH --job-name=combine
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=./logs/combine_output_%j.txt
#SBATCH --error=./logs/combine_error_%j.txt

# <group>/<group>.csv x 9  ->  full-cds-dataset.parquet

echo "Activating virtual environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

echo "Running Python script with srun..."
srun stdbuf -oL python $(pwd)/python/combine-datasets.py
