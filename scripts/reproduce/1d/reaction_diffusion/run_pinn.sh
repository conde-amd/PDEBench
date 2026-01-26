#!/bin/bash
# Train PINN on 1D Reaction-Diffusion datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"
MODELS_DIR="$PDEBENCH_DIR/pdebench/models"

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"

if command -v rocm-smi &> /dev/null; then GPU_ENV="HIP_VISIBLE_DEVICES"; PLATFORM="ROCm"
elif command -v nvidia-smi &> /dev/null; then GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CUDA"
else GPU_ENV="CUDA_VISIBLE_DEVICES"; PLATFORM="CPU"; fi

echo "========================================"
echo "Training PINN on 1D Reaction-Diffusion"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID"
echo ""

# Datasets with aux_params [nu, rho]
declare -A DATASETS=(
    ["ReacDiff_Nu0.5_Rho1.0.hdf5"]="[0.5,1.]"
    ["ReacDiff_Nu0.5_Rho10.0.hdf5"]="[0.5,10.]"
    ["ReacDiff_Nu2.0_Rho1.0.hdf5"]="[2.,1.]"
    ["ReacDiff_Nu2.0_Rho10.0.hdf5"]="[2.,10.]"
)

export PYTHONPATH="$PDEBENCH_DIR:$PYTHONPATH"
export $GPU_ENV=$GPU_ID
export PYTHONUNBUFFERED=1
cd "$MODELS_DIR"

for dataset in "${!DATASETS[@]}"; do
    aux_params="${DATASETS[$dataset]}"
    echo "----------------------------------------"
    echo "Training on: $dataset (aux_params: $aux_params)"
    echo "----------------------------------------"

    param=$(echo "$dataset" | sed 's/ReacDiff_//' | sed 's/.hdf5//')
    output_dir="$RESULTS_DIR/1D/ReacDiff/PINN/$param"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_pinn_pde1d.yaml \
        ++args.filename="$dataset" \
        ++args.root_path="$DATA_DIR/1D/ReactionDiffusion/Train" \
        ++args.aux_params="$aux_params" \
        ++args.val_time=0.5 \
        2>&1 | tee "$output_dir/training.log"
    echo ""
done

echo "========================================"
echo "PINN training on Reaction-Diffusion complete!"
echo "========================================"
