#!/bin/bash
# Download 3D CFD datasets from DaRUS repository

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/../../../../data/3D/CFD}"

mkdir -p "$DATA_DIR"

echo "========================================"
echo "Downloading 3D CFD Datasets"
echo "========================================"
echo "Target directory: $DATA_DIR"
echo "WARNING: 3D datasets are large (~GB)!"
echo ""

# Base URL for DaRUS repository
BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2986"

# Dataset files
declare -A DATASETS=(
    ["3D_CFD_Rand_M0.1_Eta0.1_Zeta0.1_periodic_Train.hdf5"]="/51"
)

download_file() {
    local filename=$1
    local suffix=$2
    local url="${BASE_URL}${suffix}"
    local filepath="$DATA_DIR/$filename"

    if [ -f "$filepath" ]; then
        echo "  [SKIP] $filename already exists"
        return 0
    fi

    echo "  [DOWNLOAD] $filename (this may take a while...)"
    if curl -L -o "$filepath" "$url" --progress-bar; then
        echo "  [OK] Downloaded $filename"
    else
        echo "  [ERROR] Failed to download $filename"
        rm -f "$filepath"
        return 1
    fi
}

echo "Downloading 3D CFD datasets..."
for filename in "${!DATASETS[@]}"; do
    download_file "$filename" "${DATASETS[$filename]}"
done

echo ""
echo "========================================"
echo "3D CFD Download Complete!"
echo "========================================"
echo ""
echo "Files downloaded to: $DATA_DIR"
ls -lh "$DATA_DIR"/*.hdf5 2>/dev/null || echo "No files downloaded yet"
