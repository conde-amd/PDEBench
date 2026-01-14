#!/bin/bash
# Download 1D Reaction-Diffusion datasets from DaRUS

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"

BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile"
mkdir -p "$DATA_DIR/1D/ReactionDiffusion/Train"

echo "========================================"
echo "Downloading 1D Reaction-Diffusion Datasets"
echo "========================================"
echo "Data directory: $DATA_DIR/1D/ReactionDiffusion/Train"
echo ""

declare -A DATASETS=(
    ["ReacDiff_Nu0.5_Rho1.0.hdf5"]="133177"
    ["ReacDiff_Nu0.5_Rho10.0.hdf5"]="133178"
    ["ReacDiff_Nu2.0_Rho1.0.hdf5"]="133185"
    ["ReacDiff_Nu2.0_Rho10.0.hdf5"]="133186"
)

declare -A MD5SUMS=(
    ["ReacDiff_Nu0.5_Rho1.0.hdf5"]="69a429239778d529cd419ed5888ea835"
    ["ReacDiff_Nu0.5_Rho10.0.hdf5"]="ff7c724b18e7ebe02e19c179852f48ee"
    ["ReacDiff_Nu2.0_Rho1.0.hdf5"]="925a7e2c9b9e40ad2dd44b7002ec882b"
    ["ReacDiff_Nu2.0_Rho10.0.hdf5"]="a3e25a9fb8a99f010352ad3dd1afd596"
)

download_file() {
    local filename=$1
    local file_id=$2
    local expected_md5=$3
    local dest="$DATA_DIR/1D/ReactionDiffusion/Train/$filename"

    if [ -f "$dest" ]; then
        echo "Checking existing file: $filename"
        if [ -n "$expected_md5" ]; then
            actual_md5=$(md5sum "$dest" | cut -d' ' -f1)
            if [ "$actual_md5" = "$expected_md5" ]; then
                echo "  File already exists and verified: $filename"
                return 0
            else
                echo "  MD5 mismatch, re-downloading..."
            fi
        else
            echo "  File exists: $filename"
            return 0
        fi
    fi

    echo "Downloading: $filename"
    wget -c -O "$dest" "$BASE_URL/$file_id" || { echo "  Failed to download $filename"; return 1; }

    if [ -n "$expected_md5" ]; then
        echo "  Verifying MD5..."
        actual_md5=$(md5sum "$dest" | cut -d' ' -f1)
        if [ "$actual_md5" = "$expected_md5" ]; then
            echo "  MD5 verified: $filename"
        else
            echo "  MD5 verification failed for $filename"
            return 1
        fi
    fi
    return 0
}

failed=0
for filename in "${!DATASETS[@]}"; do
    if ! download_file "$filename" "${DATASETS[$filename]}" "${MD5SUMS[$filename]:-}"; then
        failed=$((failed + 1))
    fi
    echo ""
done

echo "========================================"
if [ $failed -eq 0 ]; then
    echo "All Reaction-Diffusion datasets downloaded successfully!"
else
    echo "Warning: $failed download(s) failed"
    exit 1
fi
echo "========================================"
