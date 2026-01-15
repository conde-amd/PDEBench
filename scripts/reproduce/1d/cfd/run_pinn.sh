#!/bin/bash
# Train PINN on 1D CFD dataset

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
echo "Training PINN on 1D CFD"
echo "========================================"
echo "Platform: $PLATFORM | GPU: $GPU_ENV=$GPU_ID"
echo ""

declare -A DATASETS=(
    ["1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5"]="[0.01, 0.01]"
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

    output_dir="$RESULTS_DIR/1D/CFD/PINN"
    mkdir -p "$output_dir"

    python3 -u train_models_forward.py \
        +args=config_pinn_pde1d.yaml \
        ++args.filename="$dataset" \
        ++args.root_path="$DATA_DIR/1D/CFD" \
        ++args.aux_params="$aux_params" \
        ++args.output_ch=3 \
        2>&1 | tee "$output_dir/training.log"
    echo ""
done

echo "========================================"
echo "PINN training on CFD complete!"
echo "========================================"
