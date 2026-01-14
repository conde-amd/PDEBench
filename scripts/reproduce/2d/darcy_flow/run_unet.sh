#!/bin/bash
# Train U-Net on 2D Darcy Flow

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR/../../../.."
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench/pdebench/models"

# Configuration
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-50}"
GPU_ID="${GPU_ID:-0}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results/2d/darcy_flow/unet}"

mkdir -p "$RESULTS_DIR"

echo "========================================"
echo "Training U-Net on 2D Darcy Flow"
echo "========================================"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "GPU: $GPU_ID"
echo "Results: $RESULTS_DIR"
echo "========================================"

cd "$PDEBENCH_DIR"

# Set GPU device
if command -v rocm-smi &> /dev/null; then
    export HIP_VISIBLE_DEVICES=$GPU_ID
else
    export CUDA_VISIBLE_DEVICES=$GPU_ID
fi

DATASETS=(
    "2D_DarcyFlow_beta0.01_Train.hdf5"
    "2D_DarcyFlow_beta0.1_Train.hdf5"
    "2D_DarcyFlow_beta1.0_Train.hdf5"
)

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo ">>> Training on: $dataset"
    echo "---"

    python3 train_models_forward.py \
        +args=config_Darcy.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.if_training=True \
        ++args.epochs=$EPOCHS \
        ++args.batch_size=$BATCH_SIZE \
        ++args.base_path="$DATA_DIR/" \
        ++args.saved_folder="$RESULTS_DIR/" \
        || echo "Warning: Training failed for $dataset"
done

echo ""
echo "========================================"
echo "U-Net 2D Darcy Flow Training Complete!"
echo "========================================"
