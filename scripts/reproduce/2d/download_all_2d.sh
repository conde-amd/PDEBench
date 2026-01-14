#!/bin/bash
# Download ALL 2D datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Downloading ALL 2D Datasets"
echo "========================================"
echo "This will download data for:"
echo "  - Darcy Flow"
echo "  - Shallow Water"
echo "========================================"
echo ""

echo ">>> Downloading Darcy Flow data..."
bash "$SCRIPT_DIR/darcy_flow/download_data.sh"
echo ""

echo ">>> Downloading Shallow Water data..."
bash "$SCRIPT_DIR/shallow_water/download_data.sh"
echo ""

echo "========================================"
echo "All 2D datasets downloaded!"
echo "========================================"
