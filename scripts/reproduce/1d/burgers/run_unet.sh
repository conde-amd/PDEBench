#!/bin/bash
# Train U-Net on 1D Burgers datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"
MODELS_DIR="$PDEBENCH_DIR/pdebench/models"

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
EPOCHS="${EPOCHS:-500}"

if command -v rocm-smi &> /dev/null; then GPU_ENV="HIP_VISIBLE_DEVICES"; PLATFORM="ROCm"
elif command -v nvidia-smi &> /dev/null; then GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CUDA"
else GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CPU"; fi

echo "========================================"
echo "Training U-Net on 1D Burgers"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID | Epochs: $EPOCHS"
echo ""

DATASETS=("1D_Burgers_Sols_Nu0.001.hdf5" "1D_Burgers_Sols_Nu0.01.hdf5" "1D_Burgers_Sols_Nu0.1.hdf5" "1D_Burgers_Sols_Nu1.0.hdf5")

export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1
cd "$MODELS_DIR"

for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Training on: $dataset"
    echo "----------------------------------------"

    param=$(echo "$dataset" | sed 's/1D_Burgers_Sols_//' | sed 's/.hdf5//')
    output_dir="$RESULTS_DIR/1D/Burgers/Unet/$param"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_Bgs.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.data_path="$DATA_DIR/1D/Burgers/Train/" \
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
done

echo "========================================"
echo "U-Net training on Burgers complete!"
echo "========================================"
