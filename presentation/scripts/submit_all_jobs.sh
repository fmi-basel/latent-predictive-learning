#!/bin/bash
# =============================================================================
# Submit All Jobs Script
# =============================================================================
# Submits training jobs for all conditions and seeds.
#
# Usage:
#   ./submit_all_jobs.sh [num_seeds] [dataset]
#
# Example:
#   ./submit_all_jobs.sh 4 cifar10
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUM_SEEDS=${1:-4}
DATASET=${2:-cifar10}

echo "============================================="
echo "Submitting LPL Training Jobs"
echo "============================================="
echo "Number of seeds: $NUM_SEEDS"
echo "Dataset: $DATASET"
echo "============================================="

CONDITIONS=("lpl" "pred_off" "hebb_off" "decorr_off" "shuffled")

for condition in "${CONDITIONS[@]}"; do
    for seed in $(seq 1 $NUM_SEEDS); do
        echo "Submitting: $condition, seed $seed"
        sbatch "${SCRIPT_DIR}/run_deepnet_repro.sh" "$condition" "$seed" "$DATASET"
    done
done

echo "============================================="
echo "All jobs submitted!"
echo "Use 'squeue -u \$USER' to monitor progress"
echo "============================================="
