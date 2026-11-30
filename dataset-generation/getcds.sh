#!/bin/bash
#SBATCH --job-name=cds
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1000G
#SBATCH --time=10-00:00:00
#SBATCH --array=0-8
#SBATCH --output=./cds-logs/output_%A_%a.txt
#SBATCH --error=./cds-logs/error_%A_%a.txt

# One array task per organism group; run `mkdir -p cds-logs` before sbatch (master-batch.sh does).
GROUPS_LIST=(archaea bacteria fungi invertebrate plant protozoa vertebrate_mammalian vertebrate_other viral)
export ORGANISM_GROUPS=${GROUPS_LIST[$SLURM_ARRAY_TASK_ID]}

echo "Activating virtual environment..."
conda activate ./calmenv

echo "Running Python script with srun for $ORGANISM_GROUPS..."
srun stdbuf -oL python $(pwd)/download_refseq_cds.py
