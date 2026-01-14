#!/bin/bash
# Run all models on 1D Diffusion-Sorption

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 1D Diffusion-Sorption Experiments"
echo "========================================"
echo "Models: FNO, U-Net"
echo "========================================"

echo ""
echo ">>> Running FNO..."
bash "$SCRIPT_DIR/run_fno.sh"

echo ""
echo ">>> Running U-Net..."
bash "$SCRIPT_DIR/run_unet.sh"

echo ""
echo "========================================"
echo "All 1D Diffusion-Sorption experiments complete!"
echo "========================================"
