#!/bin/bash
# Train U-Net on 1D Advection datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"
MODELS_DIR="$PDEBENCH_DIR/pdebench/models"

# Configuration
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
EPOCHS="${EPOCHS:-500}"

# Detect GPU platform (ROCm or CUDA)
if command -v rocm-smi &> /dev/null; then
    GPU_ENV="HIP_VISIBLE_DEVICES"
    PLATFORM="ROCm"
elif command -v nvidia-smi &> /dev/null; then
    GPU_ENV="CUDA_VISIBLE_DEVICES"
    PLATFORM="CUDA"
else
    GPU_ENV="CUDA_VISIBLE_DEVICES"
    PLATFORM="CPU"
fi

echo "========================================"
echo "Training U-Net on 1D Advection"
echo "========================================"
echo "Platform: $PLATFORM"
echo "GPU: $GPU_ENV=$GPU_ID"
echo "Epochs: $EPOCHS"
echo "Data dir: $DATA_DIR"
echo "Results dir: $RESULTS_DIR"
echo "========================================"
echo ""

# Dataset files
DATASETS=(
    "1D_Advection_Sols_beta0.1.hdf5"
    "1D_Advection_Sols_beta0.4.hdf5"
    "1D_Advection_Sols_beta1.0.hdf5"
    "1D_Advection_Sols_beta4.0.hdf5"
)

# Set up environment
export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1

cd "$MODELS_DIR"

# Train on each dataset
for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Training on: $dataset"
    echo "----------------------------------------"

    # Create results directory
    param=$(echo "$dataset" | sed 's/1D_Advection_Sols_//' | sed 's/.hdf5//')
    output_dir="$RESULTS_DIR/1D/Advection/Unet/$param"
    mkdir -p "$output_dir"

    # Run training
    python3 -u train_models_forward.py \
        +args=config_Adv.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.data_path="$DATA_DIR/1D/Advection/Train/" \
        ++args.if_training=True \
        ++args.epochs=$EPOCHS \
        ++args.batch_size=50 \
        ++args.learning_rate=1e-3 \
        ++args.in_channels=1 \
        ++args.out_channels=1 \
        ++args.ar_mode=True \
        ++args.pushforward=True \
        ++args.unroll_step=20 \
        2>&1 | tee "$output_dir/training.log"

    echo ""
    echo "Results saved to: $output_dir"
    echo ""
done

echo "========================================"
echo "U-Net training on Advection complete!"
echo "========================================"
