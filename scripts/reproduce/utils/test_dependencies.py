#!/usr/bin/env python3
"""Test all required dependencies for PDEBench.

This script verifies that all Python packages required by PDEBench
are correctly installed and importable.

Usage:
    python test_dependencies.py [--verbose]
"""
from __future__ import annotations

import os

# Set deepxde backend BEFORE any imports that might trigger deepxde
# Note: deepxde uses DDEBACKEND (no underscore), not DDE_BACKEND
os.environ.setdefault("DDEBACKEND", "pytorch")

import argparse
import sys
from typing import NamedTuple


class DependencyResult(NamedTuple):
    """Result of a dependency check."""
    name: str
    success: bool
    version: str | None
    error: str | None


def check_dependency(
    name: str,
    import_name: str | None = None,
    version_attr: str = "__version__",
) -> DependencyResult:
    """Check if a dependency can be imported and get its version."""
    import_name = import_name or name
    try:
        module = __import__(import_name)
        version = getattr(module, version_attr, None)
        if version is None and hasattr(module, "version"):
            version = getattr(module.version, version_attr, None)
        return DependencyResult(name, True, str(version) if version else "unknown", None)
    except ImportError as e:
        return DependencyResult(name, False, None, str(e))


def check_pytorch_backends(verbose: bool = False) -> list[DependencyResult]:
    """Check PyTorch and its backends."""
    results = []

    # PyTorch
    try:
        import torch
        results.append(DependencyResult("torch", True, torch.__version__, None))

        if verbose:
            print(f"  PyTorch version: {torch.__version__}")
            if hasattr(torch.version, 'hip') and torch.version.hip:
                print(f"  HIP version: {torch.version.hip}")
            print(f"  CUDA available: {torch.cuda.is_available()}")
            print(f"  Device count: {torch.cuda.device_count()}")
    except ImportError as e:
        results.append(DependencyResult("torch", False, None, str(e)))

    # torchvision
    try:
        import torchvision
        results.append(DependencyResult("torchvision", True, torchvision.__version__, None))
    except ImportError as e:
        results.append(DependencyResult("torchvision", False, None, str(e)))

    return results


def check_deepxde(verbose: bool = False) -> DependencyResult:
    """Check deepxde with correct backend configuration."""
    # Backend should already be set at module level
    backend = os.environ.get("DDEBACKEND", "pytorch")
    if verbose:
        print(f"  DDEBACKEND environment variable: {backend}")

    try:
        import deepxde
        return DependencyResult("deepxde", True, deepxde.__version__, None)
    except ImportError as e:
        error_msg = str(e)
        if "tensorflow" in error_msg.lower():
            error_msg += " (Try setting DDE_BACKEND=pytorch)"
        return DependencyResult("deepxde", False, None, error_msg)


def main() -> int:
    """Run all dependency checks."""
    parser = argparse.ArgumentParser(
        description="Test PDEBench dependencies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("PDEBench Dependency Test Suite")
    print("=" * 50)

    results: list[DependencyResult] = []

    # Core scientific computing
    print("\n--- Core Scientific Computing ---")
    core_deps = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("pandas", "pandas"),
    ]
    for name, import_name in core_deps:
        result = check_dependency(name, import_name)
        results.append(result)
        status = "[OK]" if result.success else "[FAIL]"
        version = f" ({result.version})" if result.version else ""
        print(f"{status} {name}{version}")
        if not result.success and args.verbose:
            print(f"  Error: {result.error}")

    # Data handling
    print("\n--- Data Handling ---")
    data_deps = [
        ("h5py", "h5py"),
        ("python-dotenv", "dotenv"),
        ("tqdm", "tqdm"),
    ]
    for name, import_name in data_deps:
        result = check_dependency(name, import_name)
        results.append(result)
        status = "[OK]" if result.success else "[FAIL]"
        version = f" ({result.version})" if result.version else ""
        print(f"{status} {name}{version}")
        if not result.success and args.verbose:
            print(f"  Error: {result.error}")

    # Configuration
    print("\n--- Configuration ---")
    config_deps = [
        ("hydra-core", "hydra"),
        ("omegaconf", "omegaconf"),
    ]
    for name, import_name in config_deps:
        result = check_dependency(name, import_name)
        results.append(result)
        status = "[OK]" if result.success else "[FAIL]"
        version = f" ({result.version})" if result.version else ""
        print(f"{status} {name}{version}")
        if not result.success and args.verbose:
            print(f"  Error: {result.error}")

    # PyTorch and backends
    print("\n--- PyTorch Stack ---")
    pytorch_results = check_pytorch_backends(args.verbose)
    for result in pytorch_results:
        results.append(result)
        status = "[OK]" if result.success else "[FAIL]"
        version = f" ({result.version})" if result.version else ""
        print(f"{status} {result.name}{version}")
        if not result.success and args.verbose:
            print(f"  Error: {result.error}")

    # ML libraries
    print("\n--- ML Libraries ---")

    # deepxde (special handling)
    result = check_deepxde(args.verbose)
    results.append(result)
    status = "[OK]" if result.success else "[FAIL]"
    version = f" ({result.version})" if result.version else ""
    print(f"{status} deepxde{version}")
    if not result.success:
        print(f"  Error: {result.error}")

    # pyro-ppl
    result = check_dependency("pyro-ppl", "pyro")
    results.append(result)
    status = "[OK]" if result.success else "[FAIL]"
    version = f" ({result.version})" if result.version else ""
    print(f"{status} pyro-ppl{version}")
    if not result.success and args.verbose:
        print(f"  Error: {result.error}")

    # einops
    result = check_dependency("einops", "einops")
    results.append(result)
    status = "[OK]" if result.success else "[FAIL]"
    version = f" ({result.version})" if result.version else ""
    print(f"{status} einops{version}")
    if not result.success and args.verbose:
        print(f"  Error: {result.error}")

    # tensorboard
    result = check_dependency("tensorboard", "tensorboard")
    results.append(result)
    status = "[OK]" if result.success else "[FAIL]"
    version = f" ({result.version})" if result.version else ""
    print(f"{status} tensorboard{version}")
    if not result.success and args.verbose:
        print(f"  Error: {result.error}")

    # Development tools
    print("\n--- Development Tools ---")
    dev_deps = [
        ("pytest", "pytest"),
        ("ruff", "ruff"),
        ("ipython", "IPython"),
        ("jupyter", "jupyter"),
    ]
    for name, import_name in dev_deps:
        result = check_dependency(name, import_name)
        results.append(result)
        status = "[OK]" if result.success else "[FAIL]"
        version = f" ({result.version})" if result.version else ""
        print(f"{status} {name}{version}")
        if not result.success and args.verbose:
            print(f"  Error: {result.error}")

    # Summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    passed = sum(1 for r in results if r.success)
    failed = len(results) - passed
    print(f"Total: {passed} passed, {failed} failed")

    if failed > 0:
        print("\nMissing dependencies:")
        for r in results:
            if not r.success:
                print(f"  - {r.name}: {r.error}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
