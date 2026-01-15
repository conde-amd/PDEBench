#!/bin/bash
# Download 1D CFD datasets from DaRUS repository
# Compressible Navier-Stokes equations

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/../../../../data/1D/CFD}"

mkdir -p "$DATA_DIR"

echo "========================================"
echo "Downloading 1D CFD Datasets"
echo "========================================"
echo "Target directory: $DATA_DIR"
echo ""

# Base URL for DaRUS repository
BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile"

# Dataset files and their file IDs
# File IDs from DaRUS repository doi:10.18419/darus-2986
# You can find file IDs by inspecting the download links on the DaRUS page
# Format: ["filename"]="file_id"
declare -A DATASETS=(
    ["1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5"]="UNKNOWN_ID"
    ["1D_CFD_Rand_Eta0.1_Zeta0.1_periodic_Train.hdf5"]="UNKNOWN_ID"
    ["1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5"]="UNKNOWN_ID"
    ["1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5"]="UNKNOWN_ID"
    ["1D_CFD_Shock_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5"]="UNKNOWN_ID"
)

download_file() {
    local filename=$1
    local file_id=$2
    local url="${BASE_URL}/${file_id}"
    local filepath="$DATA_DIR/$filename"

    if [ "$file_id" = "UNKNOWN_ID" ]; then
        echo "  [ERROR] $filename - File ID not configured"
        echo "          Visit https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986"
        echo "          to find the correct file ID"
        return 1
    fi

    if [ -f "$filepath" ]; then
        echo "  [SKIP] $filename already exists"
        return 0
    fi

    echo "  [DOWNLOAD] $filename"
    if curl -L -o "$filepath" "$url" --progress-bar; then
        echo "  [OK] Downloaded $filename"
    else
        echo "  [ERROR] Failed to download $filename"
        rm -f "$filepath"
        return 1
    fi
}

echo "Downloading CFD datasets..."
for filename in "${!DATASETS[@]}"; do
    download_file "$filename" "${DATASETS[$filename]}"
done

echo ""
echo "========================================"
echo "1D CFD Download Complete!"
echo "========================================"
echo ""
echo "Files downloaded to: $DATA_DIR"
ls -lh "$DATA_DIR"/*.hdf5 2>/dev/null || echo "No files downloaded yet"
