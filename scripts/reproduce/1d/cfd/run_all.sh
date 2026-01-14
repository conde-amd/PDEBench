#!/bin/bash
# Run all models on 1D CFD

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 1D CFD Experiments"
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
echo "All 1D CFD experiments complete!"
echo "========================================"
