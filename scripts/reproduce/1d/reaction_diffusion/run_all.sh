#!/bin/bash
# Run all models (FNO, U-Net, PINN) on 1D Reaction-Diffusion

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL Models on 1D Reaction-Diffusion"
echo "========================================"

echo "Step 1: Checking/downloading data..."
bash "$SCRIPT_DIR/download_data.sh"

echo "Step 2: Training FNO..."
bash "$SCRIPT_DIR/run_fno.sh"

echo "Step 3: Training U-Net..."
bash "$SCRIPT_DIR/run_unet.sh"

echo "Step 4: Training PINN..."
bash "$SCRIPT_DIR/run_pinn.sh"

echo "========================================"
echo "All models trained on 1D Reaction-Diffusion!"
echo "========================================"
