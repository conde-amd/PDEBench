#!/bin/bash
# Download 2D Shallow Water datasets from DaRUS repository

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/../../../../data/2D/SWE}"

mkdir -p "$DATA_DIR"

echo "========================================"
echo "Downloading 2D Shallow Water Datasets"
echo "========================================"
echo "Target directory: $DATA_DIR"
echo ""

# Base URL for DaRUS repository
BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2986"

# Dataset files
declare -A DATASETS=(
    ["2D_rdb_NA_NA.h5"]="/41"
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

    echo "  [DOWNLOAD] $filename"
    if curl -L -o "$filepath" "$url" --progress-bar; then
        echo "  [OK] Downloaded $filename"
    else
        echo "  [ERROR] Failed to download $filename"
        rm -f "$filepath"
        return 1
    fi
}

echo "Downloading Shallow Water datasets..."
for filename in "${!DATASETS[@]}"; do
    download_file "$filename" "${DATASETS[$filename]}"
done

echo ""
echo "========================================"
echo "2D Shallow Water Download Complete!"
echo "========================================"
echo ""
echo "Files downloaded to: $DATA_DIR"
ls -lh "$DATA_DIR"/*.h5 2>/dev/null || echo "No files downloaded yet"
