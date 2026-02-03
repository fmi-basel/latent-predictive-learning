#!/bin/bash
#SBATCH --account=3306906
#SBATCH --job-name=lpl_eval
#SBATCH --partition=medium_gpunew
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=64000MB
#SBATCH --cpus-per-task=12
#SBATCH --output=out_new/%x_%j.out
#SBATCH --error=err_new/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3306906@studbocconi.it

# =============================================================================
# LPL Deep Network Evaluation Script for Reproduction II
# =============================================================================
# This script evaluates trained models and generates results.yaml files.
#
# Usage:
#   sbatch eval_deepnet_repro.sh <condition> <seed>
#   sbatch eval_deepnet_repro.sh all <num_seeds>  # Run all conditions
#
# Example:
#   sbatch eval_deepnet_repro.sh lpl 1
#   sbatch eval_deepnet_repro.sh all 4
# =============================================================================

module load sw/miniconda3
eval "$(conda shell.bash hook)"
conda activate latent_env

cd /home/3306906/repo/latent-predictive-learning

# Parse arguments
CONDITION=${1:-lpl}
SEED=${2:-1}
DATASET=${3:-cifar10}

echo "============================================="
echo "LPL Evaluation - Reproduction II"
echo "============================================="
echo "Condition: $CONDITION"
echo "Seed: $SEED"
echo "Dataset: $DATASET"
echo "============================================="

evaluate_experiment() {
    local exp_name=$1
    local exp_dir="$HOME/data/lpl/${DATASET}/${exp_name}"
    
    if [ ! -d "$exp_dir" ]; then
        echo "[WARNING] Experiment directory not found: $exp_dir"
        return 1
    fi
    
    echo "Evaluating: $exp_name"
    python eval.py \
        --dataset $DATASET \
        --experiment_dir "$exp_dir" \
        --model_type lpl \
        --batch_size 256 \
        --num_workers 12 \
        --gpus 1
}

if [ "$CONDITION" == "all" ]; then
    NUM_SEEDS=${SEED:-4}
    echo "Running all conditions with $NUM_SEEDS seeds"
    
    for s in $(seq 1 $NUM_SEEDS); do
        evaluate_experiment "run_${s}"
        evaluate_experiment "pred_off_${s}"
        evaluate_experiment "hebb_off_${s}"
        evaluate_experiment "decorr_off_${s}"
        evaluate_experiment "shuffled_${s}"
    done
else
    case $CONDITION in
        lpl)
            EXP_NAME="run_${SEED}"
            ;;
        pred_off)
            EXP_NAME="pred_off_${SEED}"
            ;;
        hebb_off)
            EXP_NAME="hebb_off_${SEED}"
            ;;
        decorr_off)
            EXP_NAME="decorr_off_${SEED}"
            ;;
        shuffled)
            EXP_NAME="shuffled_${SEED}"
            ;;
        *)
            echo "Unknown condition: $CONDITION"
            exit 1
            ;;
    esac
    
    evaluate_experiment "$EXP_NAME"
fi

echo "============================================="
echo "Evaluation completed!"
echo "============================================="
