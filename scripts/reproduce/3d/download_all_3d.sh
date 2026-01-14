#!/bin/bash
# Download ALL 3D datasets

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Downloading ALL 3D Datasets"
echo "========================================"
echo "WARNING: 3D datasets are large (~GB)!"
echo "========================================"
echo ""

echo ">>> Downloading 3D CFD data..."
bash "$SCRIPT_DIR/cfd/download_data.sh"
echo ""

echo "========================================"
echo "All 3D datasets downloaded!"
echo "========================================"
