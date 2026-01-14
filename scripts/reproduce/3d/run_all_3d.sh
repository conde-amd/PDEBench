#!/bin/bash
# Run ALL 3D experiments

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 3D Experiments"
echo "========================================"
echo "NOTE: 3D training requires significant GPU memory!"
echo "========================================"
echo ""

echo ">>> Running 3D CFD experiments..."
bash "$SCRIPT_DIR/cfd/run_all.sh"
echo ""

echo "========================================"
echo "All 3D experiments complete!"
echo "========================================"
