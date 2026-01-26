#!/bin/bash
set -euo pipefail

# This script spins up the PDEBench development container for interactive use,
# ensuring any old instances are cleaned up first.

# ─── Configuration ─────────────────────────────────────────────────────────────

CONTAINER_NAME="pdebench-rocm-amd"
IMAGE_NAME="pdebench:rocm-amd"

# Container tar file locations
TAR_NAME="containers/pdebench_rocm_amd_latest.tar"
GZ_NAME="${TAR_NAME}.gz"

# Resolve project root (two levels up from .devcontainer/amd-rocm/)
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
cd "${PROJECT_ROOT}"

# Workspace mount: project root -> /workspace inside container
LOCAL_WORKSPACE_FOLDER="${PROJECT_ROOT}"
CONTAINER_WORKSPACE_FOLDER="/workspace"

# ─── Find container image ─────────────────────────────────────────────────────

# If latest symlinks don't exist, find the most recent dated file
if [[ ! -f "${TAR_NAME}" ]] && [[ ! -f "${GZ_NAME}" ]]; then
    echo "Latest symlinks not found, searching for most recent container..."
    LATEST_TAR=$(ls -t containers/pdebench_rocm_amd_*_*.tar 2>/dev/null | head -1) || true
    LATEST_GZ=$(ls -t containers/pdebench_rocm_amd_*_*.tar.gz 2>/dev/null | head -1) || true

    if [[ -n "${LATEST_TAR:-}" ]]; then
        TAR_NAME="${LATEST_TAR}"
        echo "Found tar file: ${TAR_NAME}"
    fi
    if [[ -n "${LATEST_GZ:-}" ]]; then
        GZ_NAME="${LATEST_GZ}"
        echo "Found compressed tar: ${GZ_NAME}"
    fi
fi

# ─── Check if Docker image exists ─────────────────────────────────────────────

echo "Checking for Docker image: ${IMAGE_NAME}"
if ! docker image inspect "${IMAGE_NAME}" &>/dev/null; then
    echo "Image not found locally. Attempting to load from tar file..."

    if [[ -f "${TAR_NAME}" ]]; then
        echo "Found tar file: ${TAR_NAME}"
        echo "Loading image from tar file..."
        docker load -i "${TAR_NAME}"
        echo "Image loaded successfully!"
    elif [[ -f "${GZ_NAME}" ]]; then
        echo "Found compressed tar file: ${GZ_NAME}"
        echo "Decompressing and loading image..."
        gunzip -c "${GZ_NAME}" | docker load
        echo "Image loaded successfully!"
    else
        echo ""
        echo "ERROR: Docker image '${IMAGE_NAME}' not found!"
        echo "No tar file found at '${TAR_NAME}' or '${GZ_NAME}'"
        echo ""
        echo "Please run the build script first:"
        echo "   .devcontainer/amd-rocm/build.sh"
        echo ""
        exit 1
    fi
else
    echo "Image found locally"
fi

# ─── Pre-run Cleanup ──────────────────────────────────────────────────────────

if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "An old container '${CONTAINER_NAME}' was found. Stopping and removing it."
    docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

# ─── Docker Run ────────────────────────────────────────────────────────────────

echo ""
echo "Starting container: ${CONTAINER_NAME}"
echo "Mounting workspace: ${LOCAL_WORKSPACE_FOLDER} -> ${CONTAINER_WORKSPACE_FOLDER}"
echo ""
echo "To exit the container and stop it, simply type 'exit'."
echo ""

docker run -it --rm \
    --name "${CONTAINER_NAME}" \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --shm-size 16G \
    --security-opt seccomp=unconfined \
    --security-opt apparmor=unconfined \
    --cap-add=SYS_PTRACE \
    --mount type=bind,source="${LOCAL_WORKSPACE_FOLDER}",target="${CONTAINER_WORKSPACE_FOLDER}" \
    -w "${CONTAINER_WORKSPACE_FOLDER}" \
    "${IMAGE_NAME}" \
    /bin/bash

echo ""
echo "Container has exited."
