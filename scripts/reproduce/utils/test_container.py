#!/usr/bin/env python3
"""Comprehensive container functionality test runner.

This script runs all container verification tests in sequence:
1. PyTorch + ROCm GPU tests
2. Dependency checks
3. PDEBench import tests

Usage:
    python test_container.py [--verbose] [--quick] [--benchmark]

Examples:
    # Run all tests
    python test_container.py

    # Run with verbose output
    python test_container.py --verbose

    # Quick check (skip benchmarks and detailed tests)
    python test_container.py --quick

    # Run with GPU benchmark
    python test_container.py --benchmark
"""
from __future__ import annotations

import os

# Set deepxde backend BEFORE any imports that might trigger deepxde
# Note: deepxde uses DDEBACKEND (no underscore), not DDE_BACKEND
os.environ.setdefault("DDEBACKEND", "pytorch")

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_test_script(
    script_name: str,
    verbose: bool = False,
    extra_args: list[str] | None = None,
) -> tuple[bool, float]:
    """Run a test script and return success status and duration."""
    script_path = Path(__file__).parent / script_name

    if not script_path.exists():
        print(f"  Error: Script not found: {script_path}")
        return False, 0.0

    cmd = [sys.executable, str(script_path)]
    if verbose:
        cmd.append("--verbose")
    if extra_args:
        cmd.extend(extra_args)

    start = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            capture_output=not verbose,
            text=True,
            check=False,
        )
        duration = time.perf_counter() - start

        if result.returncode != 0 and not verbose:
            # Show output on failure even if not verbose
            print(result.stdout)
            print(result.stderr, file=sys.stderr)

        return result.returncode == 0, duration
    except Exception as e:
        duration = time.perf_counter() - start
        print(f"  Error running script: {e}")
        return False, duration


def print_banner(text: str, char: str = "=") -> None:
    """Print a formatted banner."""
    width = 60
    print()
    print(char * width)
    print(f" {text}")
    print(char * width)


def quick_gpu_check() -> bool:
    """Perform a quick GPU availability check."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("[FAIL] No GPU available")
            return False
        device_count = torch.cuda.device_count()
        if device_count == 0:
            print("[FAIL] No GPU devices detected")
            return False
        print(f"[OK] {device_count} GPU(s) available")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
        return True
    except ImportError:
        print("[FAIL] PyTorch not installed")
        return False


def quick_import_check() -> bool:
    """Perform a quick PDEBench import check."""
    try:
        sys.path.insert(0, "/workspace/external/pdebench")
        import pdebench
        print("[OK] PDEBench imports successfully")
        return True
    except ImportError as e:
        print(f"[FAIL] PDEBench import failed: {e}")
        return False


def main() -> int:
    """Run container verification tests."""
    parser = argparse.ArgumentParser(
        description="Run all container functionality tests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_container.py           # Run all tests
    python test_container.py -v        # Verbose mode
    python test_container.py --quick   # Quick sanity check
    python test_container.py -b        # Include GPU benchmark
        """,
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output from all tests",
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Quick check mode (basic sanity tests only)",
    )
    parser.add_argument(
        "--benchmark", "-b",
        action="store_true",
        help="Run GPU benchmark after tests",
    )
    parser.add_argument(
        "--pdebench-path",
        type=str,
        default="/workspace/external/pdebench",
        help="Path to PDEBench source directory",
    )
    args = parser.parse_args()

    print_banner("PDEBench Container Verification", "=")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Mode: {'Quick' if args.quick else 'Full'}")

    total_start = time.perf_counter()
    results: list[tuple[str, bool, float]] = []

    if args.quick:
        # Quick mode: basic checks only
        print_banner("Quick Sanity Checks", "-")

        print("\n[1/2] GPU Check")
        start = time.perf_counter()
        gpu_ok = quick_gpu_check()
        results.append(("GPU Check", gpu_ok, time.perf_counter() - start))

        print("\n[2/2] PDEBench Import")
        start = time.perf_counter()
        import_ok = quick_import_check()
        results.append(("PDEBench Import", import_ok, time.perf_counter() - start))

    else:
        # Full mode: run all test scripts
        print_banner("Running Full Test Suite", "-")

        # Test 1: PyTorch + ROCm
        print("\n[1/3] PyTorch + ROCm Tests")
        extra_args = ["--benchmark"] if args.benchmark else []
        success, duration = run_test_script(
            "test_pytorch_rocm.py",
            verbose=args.verbose,
            extra_args=extra_args,
        )
        results.append(("PyTorch + ROCm", success, duration))
        status = "[OK] PASSED" if success else "[FAIL] FAILED"
        print(f"     {status} ({duration:.1f}s)")

        # Test 2: Dependencies
        print("\n[2/3] Dependency Tests")
        success, duration = run_test_script(
            "test_dependencies.py",
            verbose=args.verbose,
        )
        results.append(("Dependencies", success, duration))
        status = "[OK] PASSED" if success else "[FAIL] FAILED"
        print(f"     {status} ({duration:.1f}s)")

        # Test 3: PDEBench imports
        print("\n[3/3] PDEBench Import Tests")
        success, duration = run_test_script(
            "test_pdebench_imports.py",
            verbose=args.verbose,
            extra_args=["--pdebench-path", args.pdebench_path],
        )
        results.append(("PDEBench Imports", success, duration))
        status = "[OK] PASSED" if success else "[FAIL] FAILED"
        print(f"     {status} ({duration:.1f}s)")

    # Summary
    total_duration = time.perf_counter() - total_start
    print_banner("Test Summary", "=")

    passed = sum(1 for _, success, _ in results if success)
    failed = len(results) - passed

    for name, success, duration in results:
        status = "[OK] PASS" if success else "[FAIL]"
        print(f"  {status}: {name} ({duration:.1f}s)")

    print()
    print(f"Total: {passed}/{len(results)} tests passed")
    print(f"Duration: {total_duration:.1f}s")

    if failed == 0:
        print("\n[OK] Container is ready for PDEBench experiments!")
    else:
        print("\n[FAIL] Some tests failed. Please review the output above.")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
