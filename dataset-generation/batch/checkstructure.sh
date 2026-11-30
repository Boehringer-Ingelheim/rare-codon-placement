#!/bin/bash
#SBATCH --job-name=check-ss
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=sslogs/check_%j.out
#SBATCH --error=sslogs/check_%j.err

# Compares annotate_ss.py's predictions with upstream S4PRED; a failure stops the later stages.

echo "Activating virtual environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export ARROW_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Running structure check..."
stdbuf -oL python $(pwd)/python/check_structure.py --device gpu
