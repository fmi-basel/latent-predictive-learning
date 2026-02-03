#!/bin/bash
#SBATCH --account=3306906
#SBATCH --job-name=lpl_train
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=64000MB
#SBATCH --cpus-per-task=12
#SBATCH --output=out_new/%x_%j.out
#SBATCH --error=err_new/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3306906@studbocconi.it

# =============================================================================
# LPL Deep Network Training Script for Reproduction II
# =============================================================================
# This script trains VGG-11 networks with LPL and ablation conditions.
#
# Usage:
#   sbatch run_deepnet_repro.sh <condition> <seed>
#
# Conditions:
#   lpl        - Full LPL (baseline)
#   pred_off   - Predictive term off (--pull_coeff 0)
#   hebb_off   - Hebbian term off (--push_coeff 0)
#   decorr_off - Decorrelation off (--decorr_coeff 0)
#   shuffled   - Shuffled positives (--shuffle_positives)
#
# Example:
#   sbatch run_deepnet_repro.sh lpl 1
#   sbatch run_deepnet_repro.sh pred_off 1
# =============================================================================

module load sw/miniconda3
eval "$(conda shell.bash hook)"
conda activate latent_env

cd /home/3306906/repo/latent-predictive-learning

# Parse arguments
CONDITION=${1:-lpl}
SEED=${2:-1}
DATASET=${3:-cifar10}
MAX_EPOCHS=${4:-800}

echo "============================================="
echo "LPL Training - Reproduction II"
echo "============================================="
echo "Condition: $CONDITION"
echo "Seed: $SEED"
echo "Dataset: $DATASET"
echo "Max epochs: $MAX_EPOCHS"
echo "============================================="

# Set experiment name based on condition
case $CONDITION in
    lpl)
        EXP_NAME="run_${SEED}"
        EXTRA_ARGS=""
        ;;
    pred_off)
        EXP_NAME="pred_off_${SEED}"
        EXTRA_ARGS="--pull_coeff 0.0"
        ;;
    hebb_off)
        EXP_NAME="hebb_off_${SEED}"
        EXTRA_ARGS="--push_coeff 0.0"
        ;;
    decorr_off)
        EXP_NAME="decorr_off_${SEED}"
        EXTRA_ARGS="--decorr_coeff 0.0"
        ;;
    shuffled)
        EXP_NAME="shuffled_${SEED}"
        EXTRA_ARGS="--shuffle_positives"
        ;;
    *)
        echo "Unknown condition: $CONDITION"
        echo "Valid conditions: lpl, pred_off, hebb_off, decorr_off, shuffled"
        exit 1
        ;;
esac

echo "Experiment name: $EXP_NAME"
echo "Extra args: $EXTRA_ARGS"
echo "============================================="

# Run training
python lpl_main.py \
    --dataset $DATASET \
    --random_seed $SEED \
    --experiment_name $EXP_NAME \
    --max_epochs $MAX_EPOCHS \
    --batch_size 1024 \
    --learning_rate 1e-3 \
    --weight_decay 1.5e-6 \
    --warmup_epochs 10 \
    --gpus 1 \
    --num_workers 12 \
    --fast_dev_run 0 \
    $EXTRA_ARGS

echo "============================================="
echo "Training completed for: $EXP_NAME"
echo "============================================="
