#!/bin/bash
# Train U-Net on 1D CFD (Compressible Navier-Stokes)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR/../../../.."
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench/pdebench/models"

# Configuration
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-20}"
GPU_ID="${GPU_ID:-0}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results/1d/cfd/unet}"

mkdir -p "$RESULTS_DIR"

echo "========================================"
echo "Training U-Net on 1D CFD"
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

# Train on CFD Random dataset
DATASETS=(
    "1D_CFD_Rand_Eta0.1_Zeta0.1_periodic_Train.hdf5"
)

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo ">>> Training on: $dataset"
    echo "---"

    python3 train_models_forward.py \
        +args=config_CFD1d.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.if_training=True \
        ++args.epochs=$EPOCHS \
        ++args.batch_size=$BATCH_SIZE \
        ++args.base_path="$DATA_DIR/" \
        ++args.saved_folder="$RESULTS_DIR/" \
        ++args.in_channels=3 \
        ++args.out_channels=3 \
        || echo "Warning: Training failed for $dataset"
done

echo ""
echo "========================================"
echo "U-Net 1D CFD Training Complete!"
echo "========================================"
