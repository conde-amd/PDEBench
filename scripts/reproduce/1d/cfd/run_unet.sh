#!/bin/bash
# Train U-Net on 1D CFD (Compressible Navier-Stokes)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"
MODELS_DIR="$PDEBENCH_DIR/pdebench/models"

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-20}"

if command -v rocm-smi &> /dev/null; then GPU_ENV="HIP_VISIBLE_DEVICES"; PLATFORM="ROCm"
elif command -v nvidia-smi &> /dev/null; then GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CUDA"
else GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CPU"; fi

echo "========================================"
echo "Training U-Net on 1D CFD"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID | Epochs: $EPOCHS"
echo ""

export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1
cd "$MODELS_DIR"

# Train on CFD Random dataset
DATASETS=(
    "1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5"
)

for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Training on: $dataset"
    echo "----------------------------------------"

    output_dir="$RESULTS_DIR/1D/CFD/Unet"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_1DCFD.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.data_path="$DATA_DIR/1D/CFD/" \
        ++args.if_training=True \
        ++args.epochs=$EPOCHS \
        ++args.batch_size=$BATCH_SIZE \
        ++args.in_channels=3 \
        ++args.out_channels=3 \
        2>&1 | tee "$output_dir/training.log"
    echo ""
done

echo "========================================"
echo "U-Net training on CFD complete!"
echo "========================================"
