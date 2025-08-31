#!/bin/bash

# PDEBench Configuration Script
# Source this file or call specific functions to configure benchmarks

# Function to set basic AMD ROCm configuration
config_amd_rocm() {
    export PDEBENCH_DATADIR=/data/pdebench
    export PDEBENCH_LOGDIR=/data/pdebench/results
    export PDEBENCH_CONT=pdebench-rocm
    export GPU_PLATFORM=rocm
    export NEXP=1
    echo "✓ AMD ROCm configuration loaded"
}

# Function to set NVIDIA CUDA configuration
config_nvidia_cuda() {
    export PDEBENCH_DATADIR=/data/pdebench
    export PDEBENCH_LOGDIR=/data/pdebench/results
    export PDEBENCH_CONT=pdebench-cuda
    export GPU_PLATFORM=cuda
    export NEXP=1
    echo "✓ NVIDIA CUDA configuration loaded"
}

# Function to set FNO model configuration
config_fno_darcy() {
    export PDEBENCH_MODEL=fno
    export PDEBENCH_PROBLEM=darcy
    echo "✓ FNO + Darcy Flow configuration loaded"
}

# Function to set U-Net model configuration
config_unet_shallow_water() {
    export PDEBENCH_MODEL=unet
    export PDEBENCH_PROBLEM=shallow_water
    echo "✓ U-Net + Shallow Water configuration loaded"
}

# Function to set PINN model configuration
config_pinn_burgers() {
    export PDEBENCH_MODEL=pinn
    export PDEBENCH_PROBLEM=burgers
    echo "✓ PINN + Burgers Equation configuration loaded"
}

# Function to set multiple experiments configuration
config_multi_experiments() {
    export NEXP=5
    export CLEAR_CACHES=1
    echo "✓ Multiple experiments (5) with cache clearing enabled"
}

# Function to show current configuration
show_config() {
    echo "=== Current PDEBench Configuration ==="
    echo "PDEBENCH_DATADIR: ${PDEBENCH_DATADIR:-[not set]}"
    echo "PDEBENCH_LOGDIR:  ${PDEBENCH_LOGDIR:-[not set]}"
    echo "PDEBENCH_CONT:    ${PDEBENCH_CONT:-[not set]}"
    echo "PDEBENCH_MODEL:   ${PDEBENCH_MODEL:-[not set]}"
    echo "PDEBENCH_PROBLEM: ${PDEBENCH_PROBLEM:-[not set]}"
    echo "GPU_PLATFORM:     ${GPU_PLATFORM:-[not set]}"
    echo "NEXP:             ${NEXP:-[not set]}"
    echo "CLEAR_CACHES:     ${CLEAR_CACHES:-[not set]}"
    echo "========================================"
}

# Function to build Docker images
build_docker_images() {
    echo "Building Docker images..."
    echo "Building AMD ROCm image..."
    docker build -t pdebench-rocm .devcontainer/amd-rocm/
    echo "Building NVIDIA CUDA image..."
    docker build -t pdebench-cuda .devcontainer/nvidia-cuda/
    echo "✓ Docker images built successfully"
}

# Help function
show_help() {
    echo "=== PDEBench Configuration Script ==="
    echo ""
    echo "Usage:"
    echo "  source ./scripts/config_examples.sh    # Load all functions"
    echo "  ./scripts/config_examples.sh           # Show this help"
    echo ""
    echo "Available configuration functions:"
    echo "  config_amd_rocm                # Set AMD ROCm platform"
    echo "  config_nvidia_cuda             # Set NVIDIA CUDA platform"
    echo "  config_fno_darcy              # Set FNO + Darcy Flow"
    echo "  config_unet_shallow_water     # Set U-Net + Shallow Water"
    echo "  config_pinn_burgers           # Set PINN + Burgers Equation"
    echo "  config_multi_experiments      # Set multiple experiments (5)"
    echo "  show_config                   # Show current configuration"
    echo "  build_docker_images           # Build both Docker images"
    echo ""
    echo "Example usage:"
    echo "  source ./scripts/config_examples.sh"
    echo "  config_amd_rocm               # Configure for AMD"
    echo "  config_fno_darcy             # Configure FNO + Darcy"
    echo "  show_config                  # Verify settings"
    echo "  ./run_with_docker.sh         # Run benchmark"
    echo ""
    echo "=== Available Models ==="
    echo "  fno         - Fourier Neural Operator"
    echo "  unet        - U-Net"
    echo "  pinn        - Physics-Informed Neural Networks"
    echo "  forward     - General forward problem solver"
    echo "  inverse     - General inverse problem solver"
    echo ""
    echo "=== Available Problems ==="
    echo "  darcy         - Darcy Flow"
    echo "  navier_stokes - Navier-Stokes"
    echo "  burgers       - Burgers Equation"
    echo "  shallow_water - Shallow Water"
    echo "  wave          - Wave Equation"
    echo "  heat          - Heat Transfer"
    echo "  advection     - Advection"
    echo ""
}

# If script is executed (not sourced), show help
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    show_help
fi