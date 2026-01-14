#!/bin/bash
# Run all models on 3D CFD

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 3D CFD Experiments"
echo "========================================"
echo "Models: FNO, U-Net"
echo "NOTE: 3D training requires significant GPU memory!"
echo "========================================"

echo ""
echo ">>> Running FNO..."
bash "$SCRIPT_DIR/run_fno.sh"

echo ""
echo ">>> Running U-Net..."
bash "$SCRIPT_DIR/run_unet.sh"

echo ""
echo "========================================"
echo "All 3D CFD experiments complete!"
echo "========================================"
