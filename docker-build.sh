#!/bin/bash

# PDEBench Docker Image Builder
# Builds Docker images for AMD ROCm or NVIDIA CUDA platforms

set -euo pipefail

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default configuration
: ${GPU_PLATFORM:="rocm"}  # "rocm" or "cuda"
: ${IMAGE_TAG:="latest"}
: ${NO_CACHE:=0}

# Function to print colored messages
print_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
print_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Function to display usage
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Build Docker images for PDEBench project.

Options:
    -p, --platform PLATFORM   GPU platform: 'rocm' or 'cuda' (default: rocm)
    -t, --tag TAG            Docker image tag (default: latest)
    -n, --no-cache           Build without using cache
    -h, --help               Show this help message

Environment Variables:
    GPU_PLATFORM    GPU platform to use (rocm/cuda)
    IMAGE_TAG       Docker image tag
    NO_CACHE        Set to 1 to build without cache

Examples:
    # Build ROCm image (default)
    ./docker-build.sh

    # Build CUDA image
    ./docker-build.sh -p cuda

    # Build with custom tag
    ./docker-build.sh -p rocm -t v1.0

    # Build without cache
    ./docker-build.sh -n
EOF
    exit 0
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--platform)
            GPU_PLATFORM="$2"
            shift 2
            ;;
        -t|--tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        -n|--no-cache)
            NO_CACHE=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            ;;
    esac
done

# Validate GPU platform
if [[ "${GPU_PLATFORM}" != "rocm" && "${GPU_PLATFORM}" != "cuda" ]]; then
    print_error "Invalid GPU_PLATFORM: ${GPU_PLATFORM}. Must be 'rocm' or 'cuda'"
    exit 1
fi

# Set platform-specific variables
if [ "${GPU_PLATFORM}" = "rocm" ]; then
    DOCKERFILE_PATH=".devcontainer/amd-rocm/Dockerfile"
    IMAGE_NAME="pdebench-rocm"
    PLATFORM_DESC="AMD ROCm"
elif [ "${GPU_PLATFORM}" = "cuda" ]; then
    DOCKERFILE_PATH=".devcontainer/nvidia-cuda/Dockerfile"
    IMAGE_NAME="pdebench-cuda"
    PLATFORM_DESC="NVIDIA CUDA"
fi

# Full image name with tag
FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

# Check if Dockerfile exists
if [ ! -f "${DOCKERFILE_PATH}" ]; then
    print_error "Dockerfile not found: ${DOCKERFILE_PATH}"
    exit 1
fi

# Build arguments
BUILD_ARGS=""
if [ "${NO_CACHE}" -eq 1 ]; then
    BUILD_ARGS="--no-cache"
fi

# Display build configuration
echo "=============================================="
echo "PDEBench Docker Image Build Configuration"
echo "=============================================="
echo "Platform:       ${PLATFORM_DESC}"
echo "Dockerfile:     ${DOCKERFILE_PATH}"
echo "Image Name:     ${FULL_IMAGE_NAME}"
echo "No Cache:       ${NO_CACHE}"
echo "=============================================="
echo ""

# Confirm build
read -p "Proceed with build? (y/N): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    print_info "Build cancelled"
    exit 0
fi

# Start build timer
START_TIME=$(date +%s)

# Build the Docker image
print_info "Building Docker image..."
print_info "This may take several minutes, especially for the first build..."

if docker build ${BUILD_ARGS} \
    -t "${FULL_IMAGE_NAME}" \
    -f "${DOCKERFILE_PATH}" \
    . ; then
    
    # Calculate build time
    END_TIME=$(date +%s)
    BUILD_TIME=$((END_TIME - START_TIME))
    BUILD_MINS=$((BUILD_TIME / 60))
    BUILD_SECS=$((BUILD_TIME % 60))
    
    print_info "Build completed successfully!"
    print_info "Build time: ${BUILD_MINS}m ${BUILD_SECS}s"
    echo ""
    
    # Show image info
    echo "=============================================="
    echo "Docker Image Built Successfully"
    echo "=============================================="
    echo "Image: ${FULL_IMAGE_NAME}"
    echo ""
    echo "Image Details:"
    docker images "${IMAGE_NAME}" --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedAt}}"
    echo ""
    
    # Provide next steps
    echo "Next Steps:"
    echo "  1. Launch container:  ./docker-launch.sh -p ${GPU_PLATFORM}"
    echo "  2. Run experiments:   ./run_with_docker.sh"
    echo ""
    
    # Tag as latest if not already
    if [ "${IMAGE_TAG}" != "latest" ]; then
        print_info "Also tagging as ${IMAGE_NAME}:latest for convenience"
        docker tag "${FULL_IMAGE_NAME}" "${IMAGE_NAME}:latest"
    fi
    
else
    print_error "Docker build failed!"
    print_error "Check the error messages above for details"
    exit 1
fi

print_info "Build script completed"