#!/bin/bash
# Download 1D Advection datasets from DaRUS

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"

# DaRUS base URL
BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile"

# Create data directory
mkdir -p "$DATA_DIR/1D/Advection/Train"

echo "========================================"
echo "Downloading 1D Advection Datasets"
echo "========================================"
echo "Data directory: $DATA_DIR/1D/Advection/Train"
echo ""

# Dataset files with their DaRUS IDs
declare -A DATASETS=(
    ["1D_Advection_Sols_beta0.1.hdf5"]="255672"
    ["1D_Advection_Sols_beta0.4.hdf5"]="255674"
    ["1D_Advection_Sols_beta1.0.hdf5"]="255675"
    ["1D_Advection_Sols_beta4.0.hdf5"]="255676"
)

# MD5 checksums for verification
declare -A MD5SUMS=(
    ["1D_Advection_Sols_beta0.1.hdf5"]="b4be2fc3383f737c76033073e6d2ccfb"
    ["1D_Advection_Sols_beta0.4.hdf5"]="d595bbfd2c659df995a93cd40d6ea568"
    ["1D_Advection_Sols_beta1.0.hdf5"]="1fe41923a4123db55bf4e89bea32e142"
    ["1D_Advection_Sols_beta4.0.hdf5"]="a87b03ff425496360e2732921805f47d"
)

download_file() {
    local filename=$1
    local file_id=$2
    local expected_md5=$3
    local dest="$DATA_DIR/1D/Advection/Train/$filename"

    # Check if file already exists and is valid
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
            echo "  File exists (no MD5 to verify): $filename"
            return 0
        fi
    fi

    echo "Downloading: $filename"
    local url="$BASE_URL/$file_id"

    # Download with wget (supports resume with -c)
    wget -c -O "$dest" "$url" || {
        echo "  Failed to download $filename"
        return 1
    }

    # Verify MD5 if provided
    if [ -n "$expected_md5" ]; then
        echo "  Verifying MD5..."
        actual_md5=$(md5sum "$dest" | cut -d' ' -f1)
        if [ "$actual_md5" = "$expected_md5" ]; then
            echo "  MD5 verified: $filename"
        else
            echo "  MD5 verification failed for $filename"
            echo "    Expected: $expected_md5"
            echo "    Got:      $actual_md5"
            return 1
        fi
    fi

    return 0
}

# Download all datasets
failed=0
for filename in "${!DATASETS[@]}"; do
    file_id="${DATASETS[$filename]}"
    md5="${MD5SUMS[$filename]:-}"

    if ! download_file "$filename" "$file_id" "$md5"; then
        failed=$((failed + 1))
    fi
    echo ""
done

echo "========================================"
if [ $failed -eq 0 ]; then
    echo "All Advection datasets downloaded successfully!"
else
    echo "Warning: $failed download(s) failed"
    exit 1
fi
echo "========================================"
