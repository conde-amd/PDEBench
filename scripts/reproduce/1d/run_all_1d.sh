#!/bin/bash
# Run ALL 1D experiments (all models on all problems)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Running ALL 1D Experiments"
echo "========================================"
echo "This will train FNO, U-Net, and PINN on:"
echo "  - Advection"
echo "  - Burgers"
echo "  - Reaction-Diffusion"
echo "========================================"
echo ""

# Run each problem
echo ">>> Running Advection experiments..."
bash "$SCRIPT_DIR/advection/run_all.sh"
echo ""

echo ">>> Running Burgers experiments..."
bash "$SCRIPT_DIR/burgers/run_all.sh"
echo ""

echo ">>> Running Reaction-Diffusion experiments..."
bash "$SCRIPT_DIR/reaction_diffusion/run_all.sh"
echo ""

# CFD and Diffusion-Sorption (if scripts exist)
if [ -f "$SCRIPT_DIR/cfd/run_all.sh" ]; then
    echo ">>> Running CFD experiments..."
    bash "$SCRIPT_DIR/cfd/run_all.sh"
    echo ""
fi

if [ -f "$SCRIPT_DIR/diffusion_sorption/run_all.sh" ]; then
    echo ">>> Running Diffusion-Sorption experiments..."
    bash "$SCRIPT_DIR/diffusion_sorption/run_all.sh"
    echo ""
fi

echo "========================================"
echo "All 1D experiments complete!"
echo "========================================"
