#!/bin/bash
# Download ALL 1D datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Downloading ALL 1D Datasets"
echo "========================================"
echo ""

# Download each problem's data
echo ">>> Downloading Advection datasets..."
bash "$SCRIPT_DIR/advection/download_data.sh"
echo ""

echo ">>> Downloading Burgers datasets..."
bash "$SCRIPT_DIR/burgers/download_data.sh"
echo ""

echo ">>> Downloading Reaction-Diffusion datasets..."
bash "$SCRIPT_DIR/reaction_diffusion/download_data.sh"
echo ""

# CFD and Diffusion-Sorption (if scripts exist)
if [ -f "$SCRIPT_DIR/cfd/download_data.sh" ]; then
    echo ">>> Downloading CFD datasets..."
    bash "$SCRIPT_DIR/cfd/download_data.sh"
    echo ""
fi

if [ -f "$SCRIPT_DIR/diffusion_sorption/download_data.sh" ]; then
    echo ">>> Downloading Diffusion-Sorption datasets..."
    bash "$SCRIPT_DIR/diffusion_sorption/download_data.sh"
    echo ""
fi

echo "========================================"
echo "All 1D datasets downloaded!"
echo "========================================"
