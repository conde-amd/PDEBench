#!/bin/bash
# Run all models on 2D Shallow Water

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 2D Shallow Water Experiments"
echo "========================================"
echo "Models: FNO, U-Net, PINN"
echo "========================================"

echo ""
echo ">>> Running FNO..."
bash "$SCRIPT_DIR/run_fno.sh"

echo ""
echo ">>> Running U-Net..."
bash "$SCRIPT_DIR/run_unet.sh"

echo ""
echo ">>> Running PINN..."
bash "$SCRIPT_DIR/run_pinn.sh"

echo ""
echo "========================================"
echo "All 2D Shallow Water experiments complete!"
echo "========================================"
