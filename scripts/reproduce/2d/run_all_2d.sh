#!/bin/bash
# Run ALL 2D experiments (all models on all problems)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 2D Experiments"
echo "========================================"
echo "This will train FNO, U-Net on:"
echo "  - Darcy Flow"
echo "  - Shallow Water"
echo "========================================"
echo ""

echo ">>> Running Darcy Flow experiments..."
bash "$SCRIPT_DIR/darcy_flow/run_all.sh"
echo ""

echo ">>> Running Shallow Water experiments..."
bash "$SCRIPT_DIR/shallow_water/run_all.sh"
echo ""

echo "========================================"
echo "All 2D experiments complete!"
echo "========================================"
