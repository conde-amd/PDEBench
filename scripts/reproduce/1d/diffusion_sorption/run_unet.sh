#!/bin/bash
# Train U-Net on 1D Diffusion-Sorption

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"
MODELS_DIR="$PDEBENCH_DIR/pdebench/models"

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-50}"

if command -v rocm-smi &> /dev/null; then GPU_ENV="HIP_VISIBLE_DEVICES"; PLATFORM="ROCm"
elif command -v nvidia-smi &> /dev/null; then GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CUDA"
else GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CPU"; fi

echo "========================================"
echo "Training U-Net on 1D Diffusion-Sorption"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID | Epochs: $EPOCHS"
echo ""

export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1
cd "$MODELS_DIR"

# Train on Diffusion-Sorption dataset
DATASETS=(
    "1D_diff-sorp_NA_NA.hdf5"
)

for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Training on: $dataset"
    echo "----------------------------------------"

    output_dir="$RESULTS_DIR/1D/DiffSorp/Unet"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_diff-sorp.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.single_file=True \
        ++args.data_path="$DATA_DIR/1D/Diff-Sorp/" \
        ++args.if_training=True \
        ++args.epochs=$EPOCHS \
        ++args.batch_size=$BATCH_SIZE \
        ++args.num_workers=0 \
        2>&1 | tee "$output_dir/training.log"
    echo ""
done

echo "========================================"
echo "U-Net training on Diffusion-Sorption complete!"
echo "========================================"
