#!/usr/bin/env bash
set -euo pipefail

# ─── Configuration ─────────────────────────────────────────────────────────────
# Number of threads for pigz compression.
PIGZ_THREADS=${PIGZ_THREADS:-$(nproc)}

# ─── Argument Parsing ──────────────────────────────────────────────────────────
SAVE_IMAGE=false
OVERRIDE_BUILD=false
for arg in "$@"; do
  case $arg in
    --save)
      SAVE_IMAGE=true
      shift
      ;;
    --override)
      OVERRIDE_BUILD=true
      shift
      ;;
    *)
      ;;
  esac
done

# ─── Paths & Names ─────────────────────────────────────────────────────────────
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
# Build context is the project root (two levels up from .devcontainer/amd-rocm/)
BUILD_CONTEXT=$(cd "${SCRIPT_DIR}/../.." && pwd)

DOCKERFILE=.devcontainer/amd-rocm/Dockerfile
IMAGE_NAME="pdebench:rocm-amd"
DATE_TAG=$(date +%Y%m%d)
TAR_NAME="containers/pdebench_rocm_amd_${DATE_TAG}.tar"
GZ_NAME="${TAR_NAME}.gz"
LATEST_TAR="containers/pdebench_rocm_amd_latest.tar"
LATEST_GZ="${LATEST_TAR}.gz"

# ─── Check for existing tar file ──────────────────────────────────────────────
cd "${BUILD_CONTEXT}"

if [[ -f "${TAR_NAME}" ]] && [[ "${OVERRIDE_BUILD}" == "false" ]]; then
  echo "Found existing tar file: ${TAR_NAME}"
  echo "Loading image from tar file..."
  docker load -i "${TAR_NAME}"
  echo "Image loaded successfully: ${IMAGE_NAME}"
  exit 0
fi

if [[ -f "${TAR_NAME}" ]] && [[ "${OVERRIDE_BUILD}" == "true" ]]; then
  echo "Override flag detected. Rebuilding image despite existing tar file."
fi

# ─── Build the Docker image ───────────────────────────────────────────────────
echo "Building Docker image: ${IMAGE_NAME}"
echo "Using Dockerfile: ${DOCKERFILE}"
echo ""

docker build \
  --progress=plain \
  --file "${DOCKERFILE}" \
  --tag "${IMAGE_NAME}" \
  "${BUILD_CONTEXT}"

echo ""
echo "Built ${IMAGE_NAME}"

# ─── Save Image ───────────────────────────────────────────────────────────────
echo "Saving image to ${TAR_NAME}..."
mkdir -p "$(dirname "${TAR_NAME}")"

docker save "${IMAGE_NAME}" -o "${TAR_NAME}"
echo "Uncompressed image saved to ${TAR_NAME}"

if command -v pigz &> /dev/null; then
  echo "Compressing with pigz..."
  pigz -k -f -p "${PIGZ_THREADS}" "${TAR_NAME}"
else
  echo "Compressing with gzip (pigz not found)..."
  gzip -k -f "${TAR_NAME}"
fi
echo "Compressed image saved to ${GZ_NAME}"

# Create symlinks to latest versions
echo "Creating 'latest' symlinks..."
cd "$(dirname "${TAR_NAME}")" || exit 1
ln -sf "$(basename "${TAR_NAME}")" "$(basename "${LATEST_TAR}")"
ln -sf "$(basename "${GZ_NAME}")" "$(basename "${LATEST_GZ}")"
cd - > /dev/null
echo "Created symlinks: ${LATEST_TAR} and ${LATEST_GZ}"

echo ""
echo "Build complete! You can now run .devcontainer/amd-rocm/spinup.sh to start the container."
echo "Container saved as: ${TAR_NAME}"
echo "Latest symlink: ${LATEST_TAR}"
