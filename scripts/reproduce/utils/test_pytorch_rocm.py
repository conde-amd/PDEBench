#!/usr/bin/env python3
"""Test PyTorch + ROCm GPU detection and functionality.

This script verifies that PyTorch is correctly configured to use AMD GPUs
via ROCm. It checks for GPU availability, device properties, and basic
tensor operations on GPU.

Usage:
    python test_pytorch_rocm.py [--verbose] [--benchmark]
"""
from __future__ import annotations

import argparse
import sys
import time


def test_pytorch_import() -> bool:
    """Test that PyTorch can be imported."""
    try:
        import torch
        print(f"[OK] PyTorch imported successfully (version: {torch.__version__})")
        return True
    except ImportError as e:
        print(f"[FAIL] Failed to import PyTorch: {e}")
        return False


def test_rocm_availability() -> bool:
    """Test that ROCm/CUDA backend is available."""
    import torch

    available = torch.cuda.is_available()
    if available:
        print("[OK] ROCm/CUDA backend is available")
        # Check if this is actually ROCm
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            print(f"  HIP version: {torch.version.hip}")
        return True
    else:
        print("[FAIL] ROCm/CUDA backend is NOT available")
        print("  This may indicate missing GPU drivers or incorrect ROCm installation")
        return False


def test_gpu_devices(verbose: bool = False) -> bool:
    """Test GPU device detection and properties."""
    import torch

    device_count = torch.cuda.device_count()
    if device_count == 0:
        print("[FAIL] No GPU devices detected")
        return False

    print(f"[OK] Detected {device_count} GPU device(s)")

    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}")
        if verbose:
            print(f"    Total memory: {props.total_memory / 1024**3:.2f} GB")
            print(f"    Multi-processor count: {props.multi_processor_count}")
            print(f"    Major/Minor compute capability: {props.major}.{props.minor}")

    return True


def test_tensor_operations(verbose: bool = False) -> bool:
    """Test basic tensor operations on GPU."""
    import torch

    try:
        # Create tensors on GPU
        device = torch.device("cuda:0")
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)

        # Matrix multiplication
        z = torch.matmul(x, y)

        # Synchronize to ensure operation completed
        torch.cuda.synchronize()

        print("[OK] Basic tensor operations work on GPU")
        if verbose:
            print(f"  Created 1000x1000 tensors and performed matmul")
            print(f"  Result shape: {z.shape}, dtype: {z.dtype}")
        return True
    except Exception as e:
        print(f"[FAIL] Tensor operations failed: {e}")
        return False


def test_memory_allocation(verbose: bool = False) -> bool:
    """Test GPU memory allocation and deallocation."""
    import torch

    try:
        device = torch.device("cuda:0")

        # Get initial memory
        initial_allocated = torch.cuda.memory_allocated(device)

        # Allocate a large tensor
        large_tensor = torch.randn(5000, 5000, device=device)
        allocated_after = torch.cuda.memory_allocated(device)

        # Delete and clear cache
        del large_tensor
        torch.cuda.empty_cache()
        final_allocated = torch.cuda.memory_allocated(device)

        print("[OK] GPU memory allocation works correctly")
        if verbose:
            print(f"  Initial allocated: {initial_allocated / 1024**2:.2f} MB")
            print(f"  After allocation: {allocated_after / 1024**2:.2f} MB")
            print(f"  After cleanup: {final_allocated / 1024**2:.2f} MB")
        return True
    except Exception as e:
        print(f"[FAIL] Memory allocation test failed: {e}")
        return False


def run_benchmark() -> None:
    """Run a simple GPU benchmark."""
    import torch

    print("\n--- GPU Benchmark ---")
    device = torch.device("cuda:0")

    sizes = [1000, 2000, 4000]
    for size in sizes:
        x = torch.randn(size, size, device=device)
        y = torch.randn(size, size, device=device)

        # Warm-up
        torch.matmul(x, y)
        torch.cuda.synchronize()

        # Benchmark
        iterations = 10
        start = time.perf_counter()
        for _ in range(iterations):
            z = torch.matmul(x, y)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        avg_time = elapsed / iterations * 1000  # Convert to ms
        flops = 2 * size**3 / (avg_time / 1000) / 1e12  # TFLOPS
        print(f"  {size}x{size} matmul: {avg_time:.2f} ms ({flops:.2f} TFLOPS)")

        del x, y
        torch.cuda.empty_cache()


def main() -> int:
    """Run all PyTorch + ROCm tests."""
    parser = argparse.ArgumentParser(
        description="Test PyTorch + ROCm GPU functionality",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output",
    )
    parser.add_argument(
        "--benchmark", "-b",
        action="store_true",
        help="Run GPU benchmark after tests",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("PyTorch + ROCm Test Suite")
    print("=" * 50)

    results = []

    # Test 1: Import
    results.append(("PyTorch Import", test_pytorch_import()))
    if not results[-1][1]:
        print("\nCannot continue without PyTorch")
        return 1

    # Test 2: ROCm availability
    results.append(("ROCm Availability", test_rocm_availability()))
    if not results[-1][1]:
        print("\nCannot continue without ROCm")
        return 1

    # Test 3: GPU devices
    results.append(("GPU Detection", test_gpu_devices(args.verbose)))
    if not results[-1][1]:
        print("\nCannot continue without GPU devices")
        return 1

    # Test 4: Tensor operations
    results.append(("Tensor Operations", test_tensor_operations(args.verbose)))

    # Test 5: Memory allocation
    results.append(("Memory Allocation", test_memory_allocation(args.verbose)))

    # Summary
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)
    passed = sum(1 for _, result in results if result)
    total = len(results)
    for name, result in results:
        status = "[OK] PASS" if result else "[FAIL]"
        print(f"  {status}: {name}")
    print(f"\nTotal: {passed}/{total} tests passed")

    # Optional benchmark
    if args.benchmark and passed == total:
        run_benchmark()

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
