#!/bin/bash

# PDEBench Docker Benchmark Runner
# Adapted from MLCommons training_results_v5.0
# Supports both AMD ROCm and NVIDIA CUDA platforms

set -euxo pipefail

# Default configuration
: ${PDEBENCH_DATADIR:="/data/pdebench"}
: ${PDEBENCH_LOGDIR:="/data/pdebench/results"}
: ${PDEBENCH_CONT:="pdebench-rocm"}
: ${PDEBENCH_MODEL:="fno"}
: ${PDEBENCH_PROBLEM:="darcy"}
: ${NEXP:=1}
: ${CLEAR_CACHES:=1}
: ${GPU_PLATFORM:="rocm"}  # "rocm" or "cuda"

# Derived paths
CONT_VOLUMES="-v ${PDEBENCH_DATADIR}:/data -v ${PDEBENCH_LOGDIR}:/results -v ${PWD}:/workspace"
CONT_NAME=pdebench_${PDEBENCH_MODEL}_$$

# Platform-specific Docker run arguments
if [ "${GPU_PLATFORM}" = "rocm" ]; then
    CONT_MOUNTS="${CONT_VOLUMES} --device=/dev/kfd --device=/dev/dri --group-add=video"
    CONT_IMAGE="${PDEBENCH_CONT:-pdebench-rocm}"
elif [ "${GPU_PLATFORM}" = "cuda" ]; then
    CONT_MOUNTS="${CONT_VOLUMES} --gpus=all"
    CONT_IMAGE="${PDEBENCH_CONT:-pdebench-cuda}"
else
    echo "ERROR: Unknown GPU_PLATFORM: ${GPU_PLATFORM}. Use 'rocm' or 'cuda'"
    exit 1
fi

# Cleanup function
cleanup_docker() {
    docker container rm -f "${CONT_NAME}" || true
}
trap cleanup_docker EXIT

# Create necessary directories
mkdir -p "${PDEBENCH_LOGDIR}"
mkdir -p "${PDEBENCH_DATADIR}"

# Log configuration
echo "=== PDEBench Docker Benchmark Configuration ==="
echo "Data Directory: ${PDEBENCH_DATADIR}"
echo "Log Directory:  ${PDEBENCH_LOGDIR}"
echo "Container:      ${CONT_IMAGE}"
echo "Model:          ${PDEBENCH_MODEL}"
echo "Problem:        ${PDEBENCH_PROBLEM}"
echo "GPU Platform:   ${GPU_PLATFORM}"
echo "Experiments:    ${NEXP}"
echo "Clear Caches:   ${CLEAR_CACHES}"
echo "=============================================="

# Check if Docker image exists
if ! docker image inspect "${CONT_IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: Docker image '${CONT_IMAGE}' not found."
    echo "Please build the appropriate devcontainer image first:"
    if [ "${GPU_PLATFORM}" = "rocm" ]; then
        echo "  docker build -t ${CONT_IMAGE} .devcontainer/amd-rocm/"
    else
        echo "  docker build -t ${CONT_IMAGE} .devcontainer/nvidia-cuda/"
    fi
    exit 1
fi

# Run experiments
for EXP_ID in $(seq 1 "${NEXP}"); do
    echo ""
    echo "=== Running Experiment ${EXP_ID}/${NEXP} ==="
    
    # Generate random seed for reproducibility
    SEED=$((RANDOM + EXP_ID * 1000))
    
    # Create experiment-specific log directory
    EXP_LOGDIR="${PDEBENCH_LOGDIR}/exp_${EXP_ID}"
    mkdir -p "${EXP_LOGDIR}"
    
    # Clear caches if requested
    if [ "${CLEAR_CACHES}" -eq 1 ] && [ "${EXP_ID}" -gt 1 ]; then
        echo "Clearing system caches..."
        sync
        sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || echo "Warning: Could not clear system caches (requires sudo)"
    fi
    
    # Remove any existing container
    cleanup_docker
    
    # Launch Docker container for this experiment
    docker run --rm -i \
        --name="${CONT_NAME}" \
        --net=host \
        --uts=host \
        --ipc=host \
        --security-opt seccomp=unconfined \
        --ulimit stack=67108864 \
        --ulimit memlock=-1 \
        ${CONT_MOUNTS} \
        --workdir /workspace \
        -e "PDEBENCH_MODEL=${PDEBENCH_MODEL}" \
        -e "PDEBENCH_PROBLEM=${PDEBENCH_PROBLEM}" \
        -e "PDEBENCH_SEED=${SEED}" \
        -e "PDEBENCH_EXP_ID=${EXP_ID}" \
        -e "PDEBENCH_LOGDIR=/results/exp_${EXP_ID}" \
        -e "PDEBENCH_DATADIR=/data" \
        "${CONT_IMAGE}" \
        /workspace/run_and_time.sh
    
    # Check if experiment succeeded
    if [ $? -eq 0 ]; then
        echo "Experiment ${EXP_ID} completed successfully"
    else
        echo "ERROR: Experiment ${EXP_ID} failed"
        exit 1
    fi
done

echo ""
echo "=== All Experiments Completed ==="
echo "Results saved to: ${PDEBENCH_LOGDIR}"
echo "View results with: ls -la ${PDEBENCH_LOGDIR}/"