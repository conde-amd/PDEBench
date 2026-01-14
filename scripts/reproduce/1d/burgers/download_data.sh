#!/bin/bash
# Download 1D Burgers datasets from DaRUS

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"

BASE_URL="https://darus.uni-stuttgart.de/api/access/datafile"
mkdir -p "$DATA_DIR/1D/Burgers/Train"

echo "========================================"
echo "Downloading 1D Burgers Datasets"
echo "========================================"
echo "Data directory: $DATA_DIR/1D/Burgers/Train"
echo ""

declare -A DATASETS=(
    ["1D_Burgers_Sols_Nu0.001.hdf5"]="268190"
    ["1D_Burgers_Sols_Nu0.01.hdf5"]="281363"
    ["1D_Burgers_Sols_Nu0.1.hdf5"]="268185"
    ["1D_Burgers_Sols_Nu1.0.hdf5"]="281365"
)

declare -A MD5SUMS=(
    ["1D_Burgers_Sols_Nu0.001.hdf5"]="44cb784d5a07aa2b1c864cabdcf625f9"
    ["1D_Burgers_Sols_Nu0.01.hdf5"]="e6d9a4f62baf9a29121a816b919e2770"
    ["1D_Burgers_Sols_Nu0.1.hdf5"]="660ba1008d3843bf4e28d2895eb607ce"
    ["1D_Burgers_Sols_Nu1.0.hdf5"]="9021eba35332d127306f11ef84c1a60f"
)

download_file() {
    local filename=$1
    local file_id=$2
    local expected_md5=$3
    local dest="$DATA_DIR/1D/Burgers/Train/$filename"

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
    echo "All Burgers datasets downloaded successfully!"
else
    echo "Warning: $failed download(s) failed"
    exit 1
fi
echo "========================================"
