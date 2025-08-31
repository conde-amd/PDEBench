#!/bin/bash

# PDEBench Model Benchmarking Script
# Comprehensive performance benchmarking for all PDEBench models

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Configuration
DEFAULT_MODELS="fno,unet,pinn"
DEFAULT_PROBLEMS="darcy,navier_stokes,burgers"
DEFAULT_BATCH_SIZES="1,4,8,16"
DEFAULT_RESOLUTIONS="64,128,256"
DEFAULT_ITERATIONS=10
DEFAULT_WARMUP=3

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
PDEBench Model Benchmarking

Usage: $0 [OPTIONS]

Options:
  --models MODEL1,MODEL2        Models to benchmark (default: fno,unet,pinn)
  --problems PROB1,PROB2        Problems to test (default: darcy,navier_stokes,burgers)
  --batch-sizes SIZE1,SIZE2     Batch sizes to test (default: 1,4,8,16)
  --resolutions RES1,RES2       Resolutions to test (default: 64,128,256)
  --iterations N                Number of benchmark iterations (default: 10)
  --warmup N                    Number of warmup iterations (default: 3)
  --gpu-platform PLATFORM       GPU platform: auto,rocm,cuda,cpu (default: auto)
  --output-dir DIR              Output directory (default: ./benchmark_results)
  --profile                     Enable detailed profiling
  --memory-benchmark            Include memory usage benchmarks
  --accuracy-benchmark          Include accuracy benchmarks
  --quick                       Quick benchmark with reduced configurations
  --compare-baseline            Compare against baseline results
  --save-baseline               Save current results as baseline
  --format FORMAT               Output format: json,csv,html (default: json)

Examples:
  $0                                    # Standard benchmark
  $0 --models fno --quick              # Quick FNO benchmark
  $0 --memory-benchmark --profile      # Detailed memory and profiling
  $0 --compare-baseline --format html  # Compare with baseline, HTML output

EOF
}

# Default values
MODELS="$DEFAULT_MODELS"
PROBLEMS="$DEFAULT_PROBLEMS"
BATCH_SIZES="$DEFAULT_BATCH_SIZES"
RESOLUTIONS="$DEFAULT_RESOLUTIONS"
ITERATIONS="$DEFAULT_ITERATIONS"
WARMUP="$DEFAULT_WARMUP"
GPU_PLATFORM="auto"
OUTPUT_DIR="$PROJECT_ROOT/benchmark_results"
ENABLE_PROFILING=false
MEMORY_BENCHMARK=false
ACCURACY_BENCHMARK=false
QUICK_BENCHMARK=false
COMPARE_BASELINE=false
SAVE_BASELINE=false
OUTPUT_FORMAT="json"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --models)
            MODELS="$2"
            shift 2
            ;;
        --problems)
            PROBLEMS="$2"
            shift 2
            ;;
        --batch-sizes)
            BATCH_SIZES="$2"
            shift 2
            ;;
        --resolutions)
            RESOLUTIONS="$2"
            shift 2
            ;;
        --iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        --gpu-platform)
            GPU_PLATFORM="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --profile)
            ENABLE_PROFILING=true
            shift
            ;;
        --memory-benchmark)
            MEMORY_BENCHMARK=true
            shift
            ;;
        --accuracy-benchmark)
            ACCURACY_BENCHMARK=true
            shift
            ;;
        --quick)
            QUICK_BENCHMARK=true
            shift
            ;;
        --compare-baseline)
            COMPARE_BASELINE=true
            shift
            ;;
        --save-baseline)
            SAVE_BASELINE=true
            shift
            ;;
        --format)
            OUTPUT_FORMAT="$2"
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

# Adjust for quick benchmark
if [ "$QUICK_BENCHMARK" = true ]; then
    MODELS="fno,unet"
    PROBLEMS="darcy"
    BATCH_SIZES="4,8"
    RESOLUTIONS="64,128"
    ITERATIONS=5
    WARMUP=2
fi

# Parse comma-separated lists
IFS=',' read -ra MODEL_LIST <<< "$MODELS"
IFS=',' read -ra PROBLEM_LIST <<< "$PROBLEMS"
IFS=',' read -ra BATCH_SIZE_LIST <<< "$BATCH_SIZES"
IFS=',' read -ra RESOLUTION_LIST <<< "$RESOLUTIONS"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Benchmark result structure
declare -A BENCHMARK_RESULTS

# Initialize Python benchmark runner
create_benchmark_runner() {
    cat > "$OUTPUT_DIR/benchmark_runner.py" << 'EOF'
#!/usr/bin/env python3
"""
PDEBench Model Benchmark Runner
"""

import json
import time
import argparse
import numpy as np
import torch
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import traceback

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from external.pdebench.pdebench.models.fno.fno import FNO2d
    FNO_AVAILABLE = True
except ImportError:
    FNO_AVAILABLE = False
    print("Warning: FNO not available")

try:
    from external.pdebench.pdebench.models.unet.unet import UNet
    UNET_AVAILABLE = True
except ImportError:
    UNET_AVAILABLE = False
    print("Warning: U-Net not available")

class ModelBenchmark:
    def __init__(self, device: torch.device):
        self.device = device
        
    def create_model(self, model_name: str, problem: str) -> torch.nn.Module:
        """Create model based on name and problem."""
        if model_name == "fno" and FNO_AVAILABLE:
            return FNO2d(
                modes1=12,
                modes2=12,
                width=64,
                layers=4,
                in_dim=3 if problem == "navier_stokes" else 1,
                out_dim=1
            ).to(self.device)
        elif model_name == "unet" and UNET_AVAILABLE:
            return UNet(
                in_channels=3 if problem == "navier_stokes" else 1,
                out_channels=1,
                init_features=32,
                depth=4
            ).to(self.device)
        elif model_name == "pinn":
            # Simple PINN model for benchmarking
            return torch.nn.Sequential(
                torch.nn.Linear(2, 50),
                torch.nn.ReLU(),
                torch.nn.Linear(50, 50),
                torch.nn.ReLU(),
                torch.nn.Linear(50, 1)
            ).to(self.device)
        else:
            raise ValueError(f"Model {model_name} not available or not implemented")
    
    def create_input(self, problem: str, batch_size: int, resolution: int) -> torch.Tensor:
        """Create input tensor for given problem."""
        if problem == "darcy":
            return torch.randn(batch_size, 1, resolution, resolution, device=self.device)
        elif problem == "navier_stokes":
            return torch.randn(batch_size, 3, resolution, resolution, device=self.device)
        elif problem == "burgers":
            return torch.randn(batch_size, 1, resolution, device=self.device)
        else:
            return torch.randn(batch_size, 1, resolution, resolution, device=self.device)
    
    def benchmark_inference(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        iterations: int = 10,
        warmup: int = 3
    ) -> Dict[str, float]:
        """Benchmark model inference."""
        model.eval()
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(input_tensor)
        
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        
        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(iterations):
                start_time = time.perf_counter()
                output = model(input_tensor)
                
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                times.append(end_time - start_time)
        
        return {
            "mean_time": float(np.mean(times)),
            "std_time": float(np.std(times)),
            "min_time": float(np.min(times)),
            "max_time": float(np.max(times)),
            "throughput": float(input_tensor.shape[0] / np.mean(times)),
            "memory_allocated": float(torch.cuda.memory_allocated() / 1024**2) if self.device.type == "cuda" else 0.0
        }
    
    def benchmark_memory(self, model: torch.nn.Module, input_tensor: torch.Tensor) -> Dict[str, float]:
        """Benchmark memory usage."""
        if self.device.type != "cuda":
            return {"memory_usage_mb": 0.0, "peak_memory_mb": 0.0}
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        initial_memory = torch.cuda.memory_allocated()
        
        with torch.no_grad():
            output = model(input_tensor)
        
        peak_memory = torch.cuda.max_memory_allocated()
        
        return {
            "memory_usage_mb": float((peak_memory - initial_memory) / 1024**2),
            "peak_memory_mb": float(peak_memory / 1024**2)
        }

def main():
    parser = argparse.ArgumentParser(description="PDEBench Model Benchmark")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--problem", required=True, help="Problem name")
    parser.add_argument("--batch-size", type=int, required=True, help="Batch size")
    parser.add_argument("--resolution", type=int, required=True, help="Resolution")
    parser.add_argument("--iterations", type=int, default=10, help="Number of iterations")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--gpu-platform", default="auto", help="GPU platform")
    parser.add_argument("--memory-benchmark", action="store_true", help="Include memory benchmark")
    parser.add_argument("--output", required=True, help="Output file")
    
    args = parser.parse_args()
    
    # Determine device
    if args.gpu_platform == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.gpu_platform == "rocm" and torch.cuda.is_available():
        device = torch.device("cuda")  # ROCm uses CUDA API
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")
    
    try:
        benchmark = ModelBenchmark(device)
        
        # Create model and input
        model = benchmark.create_model(args.model, args.problem)
        input_tensor = benchmark.create_input(args.problem, args.batch_size, args.resolution)
        
        print(f"Model: {args.model}, Problem: {args.problem}")
        print(f"Input shape: {input_tensor.shape}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
        
        # Run inference benchmark
        inference_results = benchmark.benchmark_inference(
            model, input_tensor, args.iterations, args.warmup
        )
        
        results = {
            "model": args.model,
            "problem": args.problem,
            "batch_size": args.batch_size,
            "resolution": args.resolution,
            "device": str(device),
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "inference": inference_results,
            "timestamp": time.time()
        }
        
        # Memory benchmark if requested
        if args.memory_benchmark:
            memory_results = benchmark.benchmark_memory(model, input_tensor)
            results["memory"] = memory_results
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Benchmark completed successfully")
        print(f"Mean inference time: {inference_results['mean_time']:.4f}s")
        print(f"Throughput: {inference_results['throughput']:.2f} samples/sec")
        
    except Exception as e:
        print(f"Benchmark failed: {e}")
        traceback.print_exc()
        
        # Save error result
        error_result = {
            "model": args.model,
            "problem": args.problem,
            "batch_size": args.batch_size,
            "resolution": args.resolution,
            "error": str(e),
            "timestamp": time.time()
        }
        
        with open(args.output, 'w') as f:
            json.dump(error_result, f, indent=2)
        
        sys.exit(1)

if __name__ == "__main__":
    main()
EOF
    
    chmod +x "$OUTPUT_DIR/benchmark_runner.py"
}

# Run single benchmark
run_benchmark() {
    local model=$1
    local problem=$2
    local batch_size=$3
    local resolution=$4
    
    local benchmark_id="${model}_${problem}_b${batch_size}_r${resolution}"
    local output_file="$OUTPUT_DIR/${benchmark_id}.json"
    
    log_info "Benchmarking: $benchmark_id"
    
    local cmd="python $OUTPUT_DIR/benchmark_runner.py"
    cmd="$cmd --model $model"
    cmd="$cmd --problem $problem"
    cmd="$cmd --batch-size $batch_size"
    cmd="$cmd --resolution $resolution"
    cmd="$cmd --iterations $ITERATIONS"
    cmd="$cmd --warmup $WARMUP"
    cmd="$cmd --gpu-platform $GPU_PLATFORM"
    cmd="$cmd --output $output_file"
    
    if [ "$MEMORY_BENCHMARK" = true ]; then
        cmd="$cmd --memory-benchmark"
    fi
    
    if eval "$cmd"; then
        log_success "Completed: $benchmark_id"
        return 0
    else
        log_error "Failed: $benchmark_id"
        return 1
    fi
}

# Generate summary report
generate_summary() {
    local summary_file="$OUTPUT_DIR/benchmark_summary.$OUTPUT_FORMAT"
    
    log_info "Generating summary report: $summary_file"
    
    case $OUTPUT_FORMAT in
        json)
            generate_json_summary "$summary_file"
            ;;
        csv)
            generate_csv_summary "$summary_file"
            ;;
        html)
            generate_html_summary "$summary_file"
            ;;
    esac
}

generate_json_summary() {
    local output_file=$1
    
    echo "{" > "$output_file"
    echo "  \"timestamp\": \"$(date -Iseconds)\"," >> "$output_file"
    echo "  \"configuration\": {" >> "$output_file"
    echo "    \"models\": \"$MODELS\"," >> "$output_file"
    echo "    \"problems\": \"$PROBLEMS\"," >> "$output_file"
    echo "    \"batch_sizes\": \"$BATCH_SIZES\"," >> "$output_file"
    echo "    \"resolutions\": \"$RESOLUTIONS\"," >> "$output_file"
    echo "    \"iterations\": $ITERATIONS," >> "$output_file"
    echo "    \"gpu_platform\": \"$GPU_PLATFORM\"" >> "$output_file"
    echo "  }," >> "$output_file"
    echo "  \"results\": [" >> "$output_file"
    
    local first=true
    for result_file in "$OUTPUT_DIR"/*.json; do
        if [ "$result_file" != "$OUTPUT_DIR/benchmark_summary.json" ] && [ -f "$result_file" ]; then
            if [ "$first" = false ]; then
                echo "    ," >> "$output_file"
            fi
            cat "$result_file" | sed 's/^/    /' >> "$output_file"
            first=false
        fi
    done
    
    echo "  ]" >> "$output_file"
    echo "}" >> "$output_file"
}

generate_html_summary() {
    local output_file=$1
    
    cat > "$output_file" << 'EOF'
<!DOCTYPE html>
<html>
<head>
    <title>PDEBench Model Benchmark Results</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        table { border-collapse: collapse; width: 100%; margin: 20px 0; }
        th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
        th { background-color: #f2f2f2; font-weight: bold; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        .metric { text-align: right; }
        .model-fno { background-color: #e6f3ff; }
        .model-unet { background-color: #fff2e6; }
        .model-pinn { background-color: #f0e6ff; }
        .summary { background-color: #e6ffe6; padding: 15px; border-radius: 5px; margin: 20px 0; }
    </style>
</head>
<body>
    <h1>PDEBench Model Benchmark Results</h1>
    <div class="summary">
        <h2>Configuration</h2>
        <p><strong>Generated:</strong> <span id="timestamp"></span></p>
        <p><strong>Models:</strong> MODELS_PLACEHOLDER</p>
        <p><strong>Problems:</strong> PROBLEMS_PLACEHOLDER</p>
        <p><strong>GPU Platform:</strong> GPU_PLATFORM_PLACEHOLDER</p>
        <p><strong>Iterations:</strong> ITERATIONS_PLACEHOLDER</p>
    </div>
    
    <h2>Benchmark Results</h2>
    <table>
        <tr>
            <th>Model</th>
            <th>Problem</th>
            <th>Batch Size</th>
            <th>Resolution</th>
            <th>Mean Time (s)</th>
            <th>Throughput (samples/s)</th>
            <th>Memory (MB)</th>
            <th>Parameters</th>
        </tr>
EOF

    # Replace placeholders
    sed -i "s/MODELS_PLACEHOLDER/$MODELS/g" "$output_file"
    sed -i "s/PROBLEMS_PLACEHOLDER/$PROBLEMS/g" "$output_file"  
    sed -i "s/GPU_PLATFORM_PLACEHOLDER/$GPU_PLATFORM/g" "$output_file"
    sed -i "s/ITERATIONS_PLACEHOLDER/$ITERATIONS/g" "$output_file"
    
    # Add results from JSON files
    for result_file in "$OUTPUT_DIR"/*.json; do
        if [ "$result_file" != "$OUTPUT_DIR/benchmark_summary.json" ] && [ -f "$result_file" ]; then
            if command -v jq >/dev/null 2>&1; then
                local model=$(jq -r '.model // "N/A"' "$result_file")
                local problem=$(jq -r '.problem // "N/A"' "$result_file")
                local batch_size=$(jq -r '.batch_size // "N/A"' "$result_file")
                local resolution=$(jq -r '.resolution // "N/A"' "$result_file")
                local mean_time=$(jq -r '.inference.mean_time // "N/A"' "$result_file")
                local throughput=$(jq -r '.inference.throughput // "N/A"' "$result_file")
                local memory=$(jq -r '.memory.memory_usage_mb // .inference.memory_allocated // "N/A"' "$result_file")
                local params=$(jq -r '.model_parameters // "N/A"' "$result_file")
                
                cat >> "$output_file" << EOF
        <tr class="model-$model">
            <td>$model</td>
            <td>$problem</td>
            <td class="metric">$batch_size</td>
            <td class="metric">$resolution</td>
            <td class="metric">$mean_time</td>
            <td class="metric">$throughput</td>
            <td class="metric">$memory</td>
            <td class="metric">$params</td>
        </tr>
EOF
            fi
        fi
    done
    
    cat >> "$output_file" << 'EOF'
    </table>
    
    <script>
        document.getElementById('timestamp').textContent = new Date().toLocaleString();
    </script>
</body>
</html>
EOF
}

# Main execution
main() {
    log_info "Starting PDEBench model benchmarking..."
    
    # Create benchmark runner
    create_benchmark_runner
    
    local total_benchmarks=0
    local successful_benchmarks=0
    
    # Run all benchmark combinations
    for model in "${MODEL_LIST[@]}"; do
        for problem in "${PROBLEM_LIST[@]}"; do
            for batch_size in "${BATCH_SIZE_LIST[@]}"; do
                for resolution in "${RESOLUTION_LIST[@]}"; do
                    total_benchmarks=$((total_benchmarks + 1))
                    
                    if run_benchmark "$model" "$problem" "$batch_size" "$resolution"; then
                        successful_benchmarks=$((successful_benchmarks + 1))
                    fi
                done
            done
        done
    done
    
    # Generate summary report
    generate_summary
    
    # Final report
    echo
    echo "=== PDEBench Benchmark Summary ==="
    echo "Total benchmarks: $total_benchmarks"
    echo "Successful: $successful_benchmarks"
    echo "Failed: $((total_benchmarks - successful_benchmarks))"
    echo "Results saved to: $OUTPUT_DIR"
    
    if [ $successful_benchmarks -lt $total_benchmarks ]; then
        log_warning "Some benchmarks failed"
        exit 1
    else
        log_success "All benchmarks completed successfully"
    fi
}

main "$@"