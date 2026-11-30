#!/bin/bash
#SBATCH --job-name=s4pred-ss
#SBATCH --partition=gpu
#SBATCH --nodes=6
#SBATCH --gpus-per-node=4
##SBATCH --nodelist=<your nodes>   # optional: remove one # and list the nodes to restrict the job to
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=1000G
#SBATCH --output=sslogs/ss_%j.out
#SBATCH --error=sslogs/ss_%j.err
#SBATCH --time=48:00:00

# ---------------------------------------------------------------------------
# S4PRED secondary-structure annotation over full-cds-dataset.parquet.
#
# This is NOT distributed training. It is 12 independent single-GPU processes,
# one per task, each taking every 12th parquet row group and writing its own
# ss_shards/ss_shard_NN.parquet. There is no communication between them, so
# there is deliberately no NCCL setup, no MASTER_ADDR/PORT, and no torchrun.
#
# Each task derives its shard from SLURM_PROCID (0..11 across all nodes).
# A task that dies leaves a missing output file; rerun and it picks up only
# the incomplete shards, because completed shards skip themselves.
#
#   sbatch run_ss.sh
# ---------------------------------------------------------------------------

set -euo pipefail

mkdir -p logs ss_shards

# Total shards must equal total tasks, or row-group coverage breaks.
NUM_SHARDS=$SLURM_NTASKS

echo "==================================================="
echo "Job ID       : $SLURM_JOBID"
echo "Nodes        : $SLURM_NNODES"
echo "Total tasks  : $SLURM_NTASKS  (= shards)"
echo "Started      : $(date)"
echo "Allocated    :"
scontrol show hostname "$SLURM_NODELIST" | sed 's/^/               /'
echo "==================================================="

echo "Activating virtual environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

# Only setting worth keeping from the training template: reduces fragmentation
# as batch shapes change with every length bucket.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Arrow and torch each try to grab every core on the node. With 4 tasks per
# node that is 4x oversubscription and they fight. Pin both to the allocation.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export ARROW_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun --kill-on-bad-exit=0 bash -c '
    # --gpus-per-task=1 already gives each task a private GPU, so the script
    # just uses cuda:0 within its own view. This guards the case where the
    # site config hands every task all four devices instead.
    if [ "$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr -cd , | wc -c)" -gt 0 ]; then
        export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
    fi

    SHARD=$SLURM_PROCID
    LOG="logs/shard_${SLURM_JOBID}_${SHARD}.log"

    echo "rank $SHARD on $(hostname) -> GPU ${CUDA_VISIBLE_DEVICES:-default}, log $LOG"

    # Per-rank log. Twelve tqdm bars interleaved into one stderr is unreadable,
    # so each rank gets its own file; tail any one of them to watch progress.
    stdbuf -oL python -u python/annotate_ss.py \
        --device gpu \
        --fp16 \
        --shard "$SHARD" \
        --num-shards '"$NUM_SHARDS"' \
        > "$LOG" 2>&1

    echo "rank $SHARD finished with status $?"
'

echo "==================================================="
echo "Finished     : $(date)"
echo "Shards written:"
ls -la ss_shards/ | sed 's/^/               /'
echo "==================================================="