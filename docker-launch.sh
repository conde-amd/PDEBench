#!/bin/bash

# PDEBench Docker Container Launcher
# Launches Docker containers for AMD ROCm or NVIDIA CUDA platforms

set -euo pipefail

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default configuration
: ${GPU_PLATFORM:="rocm"}  # "rocm" or "cuda"
: ${IMAGE_TAG:="latest"}
: ${CONTAINER_NAME:="pdebench-dev"}
: ${PDEBENCH_DATADIR:="/data/pdebench"}
: ${PDEBENCH_LOGDIR:="/data/pdebench/results"}
: ${INTERACTIVE:=1}
: ${COMMAND:="/bin/bash"}

# Function to print colored messages
print_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
print_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Function to display usage
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Launch Docker container for PDEBench development.

Options:
    -p, --platform PLATFORM   GPU platform: 'rocm' or 'cuda' (default: rocm)
    -t, --tag TAG            Docker image tag (default: latest)
    -n, --name NAME          Container name (default: pdebench-dev)
    -d, --data-dir DIR       Data directory to mount (default: /data/pdebench)
    -l, --log-dir DIR        Log directory to mount (default: /data/pdebench/results)
    -c, --command CMD        Command to run (default: /bin/bash)
    --detach                 Run container in background
    -h, --help               Show this help message

Environment Variables:
    GPU_PLATFORM        GPU platform to use (rocm/cuda)
    IMAGE_TAG          Docker image tag
    CONTAINER_NAME     Container name
    PDEBENCH_DATADIR   Data directory path
    PDEBENCH_LOGDIR    Log directory path

Examples:
    # Launch interactive ROCm container
    ./docker-launch.sh

    # Launch CUDA container
    ./docker-launch.sh -p cuda

    # Launch with custom data directory
    ./docker-launch.sh -d /my/data/path

    # Run a specific command
    ./docker-launch.sh -c "python train.py"

    # Launch in detached mode
    ./docker-launch.sh --detach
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
        -n|--name)
            CONTAINER_NAME="$2"
            shift 2
            ;;
        -d|--data-dir)
            PDEBENCH_DATADIR="$2"
            shift 2
            ;;
        -l|--log-dir)
            PDEBENCH_LOGDIR="$2"
            shift 2
            ;;
        -c|--command)
            COMMAND="$2"
            shift 2
            ;;
        --detach)
            INTERACTIVE=0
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
    IMAGE_NAME="pdebench-rocm"
    PLATFORM_DESC="AMD ROCm"
    GPU_ARGS="--device=/dev/kfd --device=/dev/dri --group-add=video"
elif [ "${GPU_PLATFORM}" = "cuda" ]; then
    IMAGE_NAME="pdebench-cuda"
    PLATFORM_DESC="NVIDIA CUDA"
    GPU_ARGS="--gpus=all"
fi

# Full image name with tag
FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

# Check if Docker image exists
if ! docker image inspect "${FULL_IMAGE_NAME}" >/dev/null 2>&1; then
    print_error "Docker image '${FULL_IMAGE_NAME}' not found."
    print_info "Please build the image first with: ./docker-build.sh -p ${GPU_PLATFORM}"
    exit 1
fi

# Create directories if they don't exist
mkdir -p "${PDEBENCH_DATADIR}" 2>/dev/null || {
    print_warn "Could not create data directory: ${PDEBENCH_DATADIR}"
    print_warn "Container will start but data persistence may not work"
}
mkdir -p "${PDEBENCH_LOGDIR}" 2>/dev/null || {
    print_warn "Could not create log directory: ${PDEBENCH_LOGDIR}"
    print_warn "Container will start but logging may not work"
}

# Check if container with same name already exists
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    print_warn "Container '${CONTAINER_NAME}' already exists"
    read -p "Remove existing container? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Removing existing container..."
        docker rm -f "${CONTAINER_NAME}"
    else
        print_error "Cannot proceed with existing container"
        exit 1
    fi
fi

# Volume mounts
VOLUMES="-v ${PWD}:/workspace"
VOLUMES="${VOLUMES} -v ${PDEBENCH_DATADIR}:/data"
VOLUMES="${VOLUMES} -v ${PDEBENCH_LOGDIR}:/results"

# Interactive flags
if [ "${INTERACTIVE}" -eq 1 ]; then
    DOCKER_FLAGS="-it"
    ATTACH_MSG="interactive"
else
    DOCKER_FLAGS="-d"
    ATTACH_MSG="detached"
fi

# Display launch configuration
echo "=============================================="
echo "PDEBench Docker Container Launch Configuration"
echo "=============================================="
echo "Platform:       ${PLATFORM_DESC}"
echo "Image:          ${FULL_IMAGE_NAME}"
echo "Container:      ${CONTAINER_NAME}"
echo "Mode:           ${ATTACH_MSG}"
echo "Data Dir:       ${PDEBENCH_DATADIR} -> /data"
echo "Log Dir:        ${PDEBENCH_LOGDIR} -> /results"
echo "Workspace:      ${PWD} -> /workspace"
echo "Command:        ${COMMAND}"
echo "=============================================="
echo ""

# Launch the container
print_info "Launching Docker container..."

docker run --rm ${DOCKER_FLAGS} \
    --name="${CONTAINER_NAME}" \
    --hostname="${CONTAINER_NAME}" \
    --net=host \
    --uts=host \
    --ipc=host \
    --security-opt seccomp=unconfined \
    --ulimit stack=67108864 \
    --ulimit memlock=-1 \
    ${GPU_ARGS} \
    ${VOLUMES} \
    --workdir /workspace \
    -e "PDEBENCH_DATADIR=/data" \
    -e "PDEBENCH_LOGDIR=/results" \
    -e "GPU_PLATFORM=${GPU_PLATFORM}" \
    -e "USER=${USER}" \
    "${FULL_IMAGE_NAME}" \
    ${COMMAND}

# Show status based on mode
if [ "${INTERACTIVE}" -eq 0 ]; then
    print_info "Container '${CONTAINER_NAME}' launched in detached mode"
    echo ""
    echo "Useful commands:"
    echo "  View logs:        docker logs -f ${CONTAINER_NAME}"
    echo "  Attach to shell:  docker exec -it ${CONTAINER_NAME} /bin/bash"
    echo "  Stop container:   docker stop ${CONTAINER_NAME}"
    echo "  Container status: docker ps -f name=${CONTAINER_NAME}"
else
    print_info "Container session ended"
fi