#!/bin/bash

# PDEBench GPU Platform Testing Script
# Test models across different GPU platforms (AMD ROCm vs NVIDIA CUDA)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Configuration
MODELS=("fno" "unet")
PROBLEMS=("darcy" "navier_stokes")
BATCH_SIZES=(1 4 8)
RESOLUTIONS=(64 128)
DOCKER_TIMEOUT=300

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

show_help() {
    cat << EOF
PDEBench GPU Platform Testing

Usage: $0 [OPTIONS]

Options:
  --rocm              Test AMD ROCm platform
  --cuda              Test NVIDIA CUDA platform  
  --both              Test both platforms (default)
  --models MODEL1,MODEL2    Models to test (default: fno,unet)
  --problems PROB1,PROB2    Problems to test (default: darcy,navier_stokes)
  --docker            Use Docker containers for testing
  --native            Use native environment (default)
  --quick             Quick test with minimal configurations
  --full              Full test matrix
  --compare           Generate platform comparison report
  --output-dir DIR    Directory for test results (default: ./test_results)

Examples:
  $0                         # Test both platforms natively
  $0 --rocm --docker        # Test AMD ROCm in Docker
  $0 --both --compare       # Compare both platforms
  $0 --quick --models fno   # Quick test with FNO only

EOF
}

# Parse arguments
PLATFORMS=()
USE_DOCKER=false
QUICK_TEST=false
GENERATE_COMPARISON=false
OUTPUT_DIR="$PROJECT_ROOT/test_results"
TEST_MODELS="fno,unet"
TEST_PROBLEMS="darcy,navier_stokes"

while [[ $# -gt 0 ]]; do
    case $1 in
        --rocm)
            PLATFORMS+=(rocm)
            shift
            ;;
        --cuda)
            PLATFORMS+=(cuda)
            shift
            ;;
        --both)
            PLATFORMS=(rocm cuda)
            shift
            ;;
        --docker)
            USE_DOCKER=true
            shift
            ;;
        --native)
            USE_DOCKER=false
            shift
            ;;
        --quick)
            QUICK_TEST=true
            shift
            ;;
        --full)
            QUICK_TEST=false
            shift
            ;;
        --compare)
            GENERATE_COMPARISON=true
            shift
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --models)
            TEST_MODELS="$2"
            shift 2
            ;;
        --problems)
            TEST_PROBLEMS="$2"
            shift 2
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Default to both platforms if none specified
if [ ${#PLATFORMS[@]} -eq 0 ]; then
    PLATFORMS=(rocm cuda)
fi

# Parse model and problem lists
IFS=',' read -ra MODELS <<< "$TEST_MODELS"
IFS=',' read -ra PROBLEMS <<< "$TEST_PROBLEMS"

# Adjust test matrix for quick test
if [ "$QUICK_TEST" = true ]; then
    BATCH_SIZES=(4)
    RESOLUTIONS=(64)
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Check platform availability
check_platform_availability() {
    local platform=$1
    
    case $platform in
        rocm)
            if [ "$USE_DOCKER" = true ]; then
                if ! docker image inspect pdebench-rocm >/dev/null 2>&1; then
                    log_error "PDEBench ROCm Docker image not found. Build with:"
                    log_error "  docker build -t pdebench-rocm .devcontainer/amd-rocm/"
                    return 1
                fi
            else
                if ! python -c "import torch; print(hasattr(torch.version, 'hip'))" 2>/dev/null | grep -q "True"; then
                    log_warning "ROCm not detected in native environment"
                    return 1
                fi
            fi
            ;;
        cuda)
            if [ "$USE_DOCKER" = true ]; then
                if ! docker image inspect pdebench-cuda >/dev/null 2>&1; then
                    log_error "PDEBench CUDA Docker image not found. Build with:"
                    log_error "  docker build -t pdebench-cuda .devcontainer/nvidia-cuda/"
                    return 1
                fi
            else
                if ! python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
                    log_warning "CUDA not detected in native environment"
                    return 1
                fi
            fi
            ;;
    esac
    
    return 0
}

# Run test configuration
run_test_config() {
    local platform=$1
    local model=$2
    local problem=$3
    local batch_size=$4
    local resolution=$5
    
    local test_name="${platform}_${model}_${problem}_b${batch_size}_r${resolution}"
    local result_file="$OUTPUT_DIR/${test_name}.json"
    
    log_info "Running test: $test_name"
    
    if [ "$USE_DOCKER" = true ]; then
        run_docker_test "$platform" "$model" "$problem" "$batch_size" "$resolution" "$result_file"
    else
        run_native_test "$platform" "$model" "$problem" "$batch_size" "$resolution" "$result_file"
    fi
    
    return $?
}

# Run Docker-based test
run_docker_test() {
    local platform=$1
    local model=$2
    local problem=$3
    local batch_size=$4
    local resolution=$5
    local result_file=$6
    
    local image_name="pdebench-${platform}"
    local container_name="pdebench_test_$$"
    
    # Prepare test data directory
    local test_data_dir="/tmp/pdebench_test_data"
    local test_log_dir="/tmp/pdebench_test_logs"
    mkdir -p "$test_data_dir" "$test_log_dir"
    
    # Docker run command
    local docker_cmd="docker run --rm"
    
    # Add GPU access
    if [ "$platform" = "rocm" ]; then
        docker_cmd="$docker_cmd --device=/dev/kfd --device=/dev/dri --group-add=video"
    elif [ "$platform" = "cuda" ]; then
        docker_cmd="$docker_cmd --gpus=all"
    fi
    
    # Add volumes and environment
    docker_cmd="$docker_cmd -v $PROJECT_ROOT:/workspace"
    docker_cmd="$docker_cmd -v $test_data_dir:/data"
    docker_cmd="$docker_cmd -v $test_log_dir:/logs"
    docker_cmd="$docker_cmd -e PDEBENCH_MODEL=$model"
    docker_cmd="$docker_cmd -e PDEBENCH_PROBLEM=$problem"
    docker_cmd="$docker_cmd -e PDEBENCH_BATCH_SIZE=$batch_size"
    docker_cmd="$docker_cmd -e PDEBENCH_RESOLUTION=$resolution"
    docker_cmd="$docker_cmd --name=$container_name"
    docker_cmd="$docker_cmd $image_name"
    
    # Test command
    docker_cmd="$docker_cmd timeout $DOCKER_TIMEOUT python -m pytest /workspace/tests/benchmark/test_performance/ -v --gpu-platform=$platform"
    
    local start_time=$(date +%s.%N)
    local exit_code=0
    
    if eval "$docker_cmd"; then
        local end_time=$(date +%s.%N)
        local duration=$(echo "$end_time - $start_time" | bc -l)
        
        # Save results
        cat > "$result_file" << EOF
{
  "platform": "$platform",
  "model": "$model", 
  "problem": "$problem",
  "batch_size": $batch_size,
  "resolution": $resolution,
  "execution_time": $duration,
  "status": "success",
  "environment": "docker",
  "timestamp": "$(date -Iseconds)"
}
EOF
        log_success "Test completed successfully (${duration}s)"
    else
        exit_code=1
        cat > "$result_file" << EOF
{
  "platform": "$platform",
  "model": "$model",
  "problem": "$problem", 
  "batch_size": $batch_size,
  "resolution": $resolution,
  "status": "failed",
  "environment": "docker",
  "timestamp": "$(date -Iseconds)"
}
EOF
        log_error "Test failed"
    fi
    
    # Cleanup
    docker container rm -f "$container_name" 2>/dev/null || true
    
    return $exit_code
}

# Run native test
run_native_test() {
    local platform=$1
    local model=$2
    local problem=$3
    local batch_size=$4
    local resolution=$5
    local result_file=$6
    
    local start_time=$(date +%s.%N)
    local exit_code=0
    
    # Set environment variables for the test
    export PDEBENCH_MODEL="$model"
    export PDEBENCH_PROBLEM="$problem" 
    export PDEBENCH_BATCH_SIZE="$batch_size"
    export PDEBENCH_RESOLUTION="$resolution"
    
    if python -m pytest "$PROJECT_ROOT/tests/benchmark/test_performance/" \
        -v --gpu-platform="$platform" \
        -k "test_${model}" 2>&1 | tee "$result_file.log"; then
        
        local end_time=$(date +%s.%N)
        local duration=$(echo "$end_time - $start_time" | bc -l)
        
        cat > "$result_file" << EOF
{
  "platform": "$platform",
  "model": "$model",
  "problem": "$problem",
  "batch_size": $batch_size,
  "resolution": $resolution,
  "execution_time": $duration,
  "status": "success",
  "environment": "native",
  "timestamp": "$(date -Iseconds)"
}
EOF
        log_success "Test completed successfully (${duration}s)"
    else
        exit_code=1
        cat > "$result_file" << EOF
{
  "platform": "$platform",
  "model": "$model",
  "problem": "$problem",
  "batch_size": $batch_size,
  "resolution": $resolution,
  "status": "failed",
  "environment": "native", 
  "timestamp": "$(date -Iseconds)"
}
EOF
        log_error "Test failed"
    fi
    
    return $exit_code
}

# Generate comparison report
generate_comparison_report() {
    local report_file="$OUTPUT_DIR/platform_comparison.html"
    
    log_info "Generating comparison report: $report_file"
    
    cat > "$report_file" << 'EOF'
<!DOCTYPE html>
<html>
<head>
    <title>PDEBench Platform Comparison</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        table { border-collapse: collapse; width: 100%; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        .success { color: green; }
        .failed { color: red; }
        .rocm { background-color: #ffe6e6; }
        .cuda { background-color: #e6f3ff; }
    </style>
</head>
<body>
    <h1>PDEBench Platform Comparison Report</h1>
    <p>Generated: <span id="timestamp"></span></p>
    
    <h2>Test Results Summary</h2>
    <table>
        <tr>
            <th>Platform</th>
            <th>Model</th>
            <th>Problem</th>
            <th>Batch Size</th>
            <th>Resolution</th>
            <th>Status</th>
            <th>Execution Time (s)</th>
        </tr>
EOF

    # Add results from JSON files
    for result_file in "$OUTPUT_DIR"/*.json; do
        if [ -f "$result_file" ]; then
            local platform=$(python -c "import json; print(json.load(open('$result_file'))['platform'])")
            local model=$(python -c "import json; print(json.load(open('$result_file'))['model'])")
            local problem=$(python -c "import json; print(json.load(open('$result_file'))['problem'])")
            local batch_size=$(python -c "import json; print(json.load(open('$result_file'))['batch_size'])")
            local resolution=$(python -c "import json; print(json.load(open('$result_file'))['resolution'])")
            local status=$(python -c "import json; print(json.load(open('$result_file'))['status'])")
            local exec_time=$(python -c "import json; data=json.load(open('$result_file')); print(f\"{data.get('execution_time', 'N/A'):.3f}\" if data.get('execution_time') else 'N/A')")
            
            cat >> "$report_file" << EOF
        <tr class="$platform">
            <td>$platform</td>
            <td>$model</td>
            <td>$problem</td>
            <td>$batch_size</td>
            <td>$resolution</td>
            <td class="$status">$status</td>
            <td>$exec_time</td>
        </tr>
EOF
        fi
    done
    
    cat >> "$report_file" << EOF
    </table>
    
    <script>
        document.getElementById('timestamp').textContent = new Date().toLocaleString();
    </script>
</body>
</html>
EOF

    log_success "Comparison report generated: $report_file"
}

# Main execution
main() {
    log_info "Starting PDEBench GPU platform testing..."
    
    if [ "$USE_DOCKER" = true ]; then
        log_info "Using Docker containers"
    else
        log_info "Using native environment"
    fi
    
    local total_tests=0
    local successful_tests=0
    local failed_platforms=()
    
    # Check platform availability
    for platform in "${PLATFORMS[@]}"; do
        if ! check_platform_availability "$platform"; then
            log_error "Platform $platform not available"
            failed_platforms+=("$platform")
            continue
        fi
        
        log_success "Platform $platform is available"
        
        # Run test matrix for this platform
        for model in "${MODELS[@]}"; do
            for problem in "${PROBLEMS[@]}"; do
                for batch_size in "${BATCH_SIZES[@]}"; do
                    for resolution in "${RESOLUTIONS[@]}"; do
                        total_tests=$((total_tests + 1))
                        
                        if run_test_config "$platform" "$model" "$problem" "$batch_size" "$resolution"; then
                            successful_tests=$((successful_tests + 1))
                        fi
                    done
                done
            done
        done
    done
    
    # Generate comparison report if requested
    if [ "$GENERATE_COMPARISON" = true ]; then
        generate_comparison_report
    fi
    
    # Summary
    echo
    echo "=== PDEBench GPU Platform Test Summary ==="
    echo "Total tests: $total_tests"
    echo "Successful: $successful_tests"
    echo "Failed: $((total_tests - successful_tests))"
    
    if [ ${#failed_platforms[@]} -gt 0 ]; then
        echo "Unavailable platforms: ${failed_platforms[*]}"
    fi
    
    echo "Results saved to: $OUTPUT_DIR"
    
    # Exit with error if any tests failed
    if [ $successful_tests -lt $total_tests ]; then
        exit 1
    fi
}

main "$@"