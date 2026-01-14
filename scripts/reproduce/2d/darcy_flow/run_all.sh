#!/bin/bash
# Run all models on 2D Darcy Flow

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 2D Darcy Flow Experiments"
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
echo "All 2D Darcy Flow experiments complete!"
echo "========================================"
