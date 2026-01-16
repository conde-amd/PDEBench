#!/bin/bash
# Train U-Net on 1D Reaction-Diffusion datasets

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
echo "Training U-Net on 1D Reaction-Diffusion"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID | Epochs: $EPOCHS"
echo ""

DATASETS=("ReacDiff_Nu0.5_Rho1.0.hdf5" "ReacDiff_Nu0.5_Rho10.0.hdf5" "ReacDiff_Nu2.0_Rho1.0.hdf5" "ReacDiff_Nu2.0_Rho10.0.hdf5")

export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1
cd "$MODELS_DIR"

for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Training on: $dataset"
    echo "----------------------------------------"

    param=$(echo "$dataset" | sed 's/ReacDiff_//' | sed 's/.hdf5//')
    output_dir="$RESULTS_DIR/1D/ReacDiff/Unet/$param"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_ReacDiff.yaml \
        ++args.filename="$dataset" \
        ++args.model_name='Unet' \
        ++args.data_path="$DATA_DIR/1D/ReactionDiffusion/Train/" \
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
echo "U-Net training on Reaction-Diffusion complete!"
echo "========================================"
