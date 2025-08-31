#!/bin/bash

# PDEBench Test Runner
# Comprehensive test execution script for all test types

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
TESTS_DIR="$PROJECT_ROOT/tests"

# Default values
RUN_UNIT=true
RUN_INTEGRATION=false
RUN_BENCHMARK=false
RUN_REGRESSION=false
RUN_DOCKER=false
GPU_PLATFORM="auto"
PYTEST_ARGS=""
VERBOSE=false
PARALLEL_WORKERS=1

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

show_help() {
    cat << EOF
PDEBench Test Runner

Usage: $0 [OPTIONS]

Test Types:
  --unit              Run unit tests (default: enabled)
  --integration       Run integration tests
  --benchmark         Run benchmark tests  
  --regression        Run regression tests
  --all               Run all test types
  --docker            Enable Docker-based tests

Configuration:
  --gpu-platform PLATFORM    GPU platform: auto, rocm, cuda, cpu (default: auto)
  --workers N                Number of parallel test workers (default: 1)
  --verbose                  Enable verbose output
  
Pytest Options:
  --pytest-args "ARGS"       Additional arguments to pass to pytest
  --no-unit                  Disable unit tests
  
Environment:
  --setup-env                Set up test environment (install dependencies)
  --clean                    Clean test artifacts and cache

Examples:
  $0                         # Run unit tests only
  $0 --all                   # Run all test types
  $0 --unit --integration    # Run unit and integration tests
  $0 --benchmark --gpu-platform rocm  # Run benchmarks on AMD ROCm
  $0 --regression --verbose  # Run regression tests with verbose output
  $0 --docker --workers 4    # Run Docker tests with 4 workers

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --unit)
            RUN_UNIT=true
            shift
            ;;
        --no-unit)
            RUN_UNIT=false
            shift
            ;;
        --integration)
            RUN_INTEGRATION=true
            shift
            ;;
        --benchmark)
            RUN_BENCHMARK=true
            shift
            ;;
        --regression)
            RUN_REGRESSION=true
            shift
            ;;
        --all)
            RUN_UNIT=true
            RUN_INTEGRATION=true
            RUN_BENCHMARK=true
            RUN_REGRESSION=true
            shift
            ;;
        --docker)
            RUN_DOCKER=true
            shift
            ;;
        --gpu-platform)
            GPU_PLATFORM="$2"
            shift 2
            ;;
        --workers)
            PARALLEL_WORKERS="$2"
            shift 2
            ;;
        --pytest-args)
            PYTEST_ARGS="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        --setup-env)
            log_info "Setting up test environment..."
            pip install -e ".[test]" pytest-xdist pytest-benchmark pytest-cov
            log_success "Test environment setup complete"
            exit 0
            ;;
        --clean)
            log_info "Cleaning test artifacts..."
            find "$PROJECT_ROOT" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
            find "$PROJECT_ROOT" -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
            find "$PROJECT_ROOT" -type f -name "*.pyc" -delete 2>/dev/null || true
            rm -rf "$PROJECT_ROOT/.coverage" "$PROJECT_ROOT/htmlcov" 2>/dev/null || true
            log_success "Cleanup complete"
            exit 0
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

# Validate arguments
if [[ ! "$GPU_PLATFORM" =~ ^(auto|rocm|cuda|cpu)$ ]]; then
    log_error "Invalid GPU platform: $GPU_PLATFORM"
    exit 1
fi

if ! [[ "$PARALLEL_WORKERS" =~ ^[0-9]+$ ]] || [ "$PARALLEL_WORKERS" -lt 1 ]; then
    log_error "Invalid number of workers: $PARALLEL_WORKERS"
    exit 1
fi

# Check dependencies
check_dependencies() {
    log_info "Checking dependencies..."
    
    if ! command -v python &> /dev/null; then
        log_error "Python not found"
        exit 1
    fi
    
    if ! python -c "import pytest" 2>/dev/null; then
        log_error "pytest not found. Run: pip install pytest"
        exit 1
    fi
    
    if [ "$RUN_DOCKER" = true ] && ! command -v docker &> /dev/null; then
        log_error "Docker not found but --docker flag specified"
        exit 1
    fi
    
    log_success "Dependencies check passed"
}

# Detect GPU platform
detect_gpu_platform() {
    if [ "$GPU_PLATFORM" = "auto" ]; then
        if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
            if python -c "import torch; print(hasattr(torch.version, 'hip'))" 2>/dev/null | grep -q "True"; then
                GPU_PLATFORM="rocm"
            else
                GPU_PLATFORM="cuda"
            fi
        else
            GPU_PLATFORM="cpu"
        fi
    fi
    
    log_info "Using GPU platform: $GPU_PLATFORM"
}

# Build pytest command
build_pytest_command() {
    local test_paths=""
    local markers=""
    local extra_args=""
    
    # Add test paths based on selected test types
    if [ "$RUN_UNIT" = true ]; then
        test_paths="$test_paths $TESTS_DIR/unit"
    fi
    
    if [ "$RUN_INTEGRATION" = true ]; then
        test_paths="$test_paths $TESTS_DIR/integration"
        markers="$markers and not docker"
        if [ "$RUN_DOCKER" = true ]; then
            markers="${markers/and not docker/}"
        fi
    fi
    
    if [ "$RUN_BENCHMARK" = true ]; then
        test_paths="$test_paths $TESTS_DIR/benchmark"
        extra_args="$extra_args --run-slow"
    fi
    
    if [ "$RUN_REGRESSION" = true ]; then
        test_paths="$test_paths $TESTS_DIR/regression"
    fi
    
    # Build command
    local cmd="python -m pytest"
    
    # Add test paths
    if [ -n "$test_paths" ]; then
        cmd="$cmd $test_paths"
    else
        log_error "No test types selected"
        exit 1
    fi
    
    # Add GPU platform
    cmd="$cmd --gpu-platform=$GPU_PLATFORM"
    
    # Add Docker flag if needed
    if [ "$RUN_DOCKER" = true ]; then
        cmd="$cmd --docker-tests"
    fi
    
    # Add slow tests flag if needed
    if [ "$RUN_BENCHMARK" = true ] || [ "$RUN_INTEGRATION" = true ]; then
        cmd="$cmd --run-slow"
    fi
    
    # Add parallel workers
    if [ "$PARALLEL_WORKERS" -gt 1 ]; then
        cmd="$cmd -n $PARALLEL_WORKERS"
    fi
    
    # Add verbose flag
    if [ "$VERBOSE" = true ]; then
        cmd="$cmd -v"
    fi
    
    # Add markers
    if [ -n "$markers" ]; then
        cmd="$cmd -m \"${markers#and }\""
    fi
    
    # Add coverage for unit tests
    if [ "$RUN_UNIT" = true ]; then
        cmd="$cmd --cov=external.pdebench --cov-report=term-missing --cov-report=html"
    fi
    
    # Add additional pytest args
    if [ -n "$PYTEST_ARGS" ]; then
        cmd="$cmd $PYTEST_ARGS"
    fi
    
    echo "$cmd"
}

# Run tests with timing
run_tests() {
    local pytest_cmd="$1"
    
    log_info "Running tests with command:"
    echo "  $pytest_cmd"
    echo
    
    local start_time=$(date +%s)
    
    # Execute tests
    if eval "$pytest_cmd"; then
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        log_success "All tests passed in ${duration}s"
        return 0
    else
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        log_error "Tests failed after ${duration}s"
        return 1
    fi
}

# Generate test report
generate_report() {
    local exit_code=$1
    
    echo
    echo "=== PDEBench Test Report ==="
    echo "Timestamp: $(date)"
    echo "Platform: $GPU_PLATFORM"
    echo "Tests run:"
    
    if [ "$RUN_UNIT" = true ]; then
        echo "  ✓ Unit tests"
    fi
    
    if [ "$RUN_INTEGRATION" = true ]; then
        echo "  ✓ Integration tests"
        if [ "$RUN_DOCKER" = true ]; then
            echo "    ✓ Docker integration"
        fi
    fi
    
    if [ "$RUN_BENCHMARK" = true ]; then
        echo "  ✓ Benchmark tests"
    fi
    
    if [ "$RUN_REGRESSION" = true ]; then
        echo "  ✓ Regression tests"
    fi
    
    echo
    if [ $exit_code -eq 0 ]; then
        echo -e "${GREEN}Overall result: PASSED${NC}"
    else
        echo -e "${RED}Overall result: FAILED${NC}"
    fi
    
    # Coverage report location
    if [ "$RUN_UNIT" = true ] && [ -f "$PROJECT_ROOT/htmlcov/index.html" ]; then
        echo "Coverage report: file://$PROJECT_ROOT/htmlcov/index.html"
    fi
}

# Main execution
main() {
    log_info "Starting PDEBench test suite..."
    
    # Change to project root
    cd "$PROJECT_ROOT"
    
    # Run checks
    check_dependencies
    detect_gpu_platform
    
    # Build and run pytest command
    local pytest_cmd
    pytest_cmd=$(build_pytest_command)
    
    local exit_code=0
    if ! run_tests "$pytest_cmd"; then
        exit_code=1
    fi
    
    # Generate report
    generate_report $exit_code
    
    exit $exit_code
}

# Trap to ensure cleanup on exit
trap 'log_info "Test execution interrupted"' INT TERM

# Run main function
main "$@"