#!/bin/bash
#SBATCH --account=3306906
#SBATCH --job-name=lpl_arch_exp
#SBATCH --partition=gpunew
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=64000MB
#SBATCH --cpus-per-task=12
#SBATCH --output=out_new/arch_%x_%j.out
#SBATCH --error=err_new/arch_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3306906@studbocconi.it

# =============================================================================
# Architecture Experiments: AlexNet & Greedy ResNet-18
# =============================================================================
# This script trains alternative architectures with layer-local LPL.
#
# Usage:
#   sbatch run_architecture_experiments.sh <encoder> <seed> [epochs]
#
# Encoders:
#   alexnet        - AlexNet with layer-local learning (Easy Win)
#   greedy_resnet18 - ResNet-18 with stage-wise greedy learning (Hacker Win)
#
# Example:
#   sbatch run_architecture_experiments.sh alexnet 1 200
#   sbatch run_architecture_experiments.sh greedy_resnet18 1 200
# =============================================================================

module load sw/miniconda3
eval "$(conda shell.bash hook)"
conda activate latent_env

cd /home/3306906/repo/latent-predictive-learning

# Parse arguments
ENCODER=${1:-alexnet}
SEED=${2:-1}
MAX_EPOCHS=${3:-200}
DATASET="cifar10"

# Experiment name based on encoder
EXP_NAME="${ENCODER}_local_${SEED}"

echo "============================================="
echo "LPL Architecture Experiment"
echo "============================================="
echo "Encoder: $ENCODER"
echo "Seed: $SEED"
echo "Dataset: $DATASET"
echo "Max epochs: $MAX_EPOCHS"
echo "Experiment name: $EXP_NAME"
echo "============================================="

# Set extra args based on encoder
EXTRA_ARGS=""
if [ "$ENCODER" == "greedy_resnet18" ]; then
    # CRUCIAL: Enable projector MLP for ResNet to buffer greedy loss from backbone
    # This gives ResNet blocks more freedom to organize latent space without collapse
    EXTRA_ARGS="--use_projector_mlp"
    echo "Note: Using projector MLP for greedy ResNet (prevents identity/collapse)"
fi

# Run training with layer-local learning (NOT end-to-end)
python lpl_main.py \
    --dataset $DATASET \
    --encoder $ENCODER \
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
