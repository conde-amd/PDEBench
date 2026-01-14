#!/usr/bin/env python3
"""Test PDEBench model imports and basic functionality.

This script verifies that PDEBench models can be imported and instantiated
correctly. It tests FNO, U-Net, and PINN models across different dimensions.

Usage:
    python test_pdebench_imports.py [--verbose] [--pdebench-path PATH]
"""
from __future__ import annotations

import os

# Set deepxde backend BEFORE any imports that might trigger deepxde
# Note: deepxde uses DDEBACKEND (no underscore), not DDE_BACKEND
os.environ.setdefault("DDEBACKEND", "pytorch")

import argparse
import sys
from pathlib import Path
from typing import NamedTuple


class ImportResult(NamedTuple):
    """Result of an import test."""
    name: str
    success: bool
    error: str | None


def setup_pdebench_path(pdebench_path: str | None = None) -> None:
    """Add PDEBench to Python path if needed."""
    if pdebench_path:
        path = Path(pdebench_path).resolve()
    else:
        # Default paths to try
        possible_paths = [
            Path("/workspace/external/pdebench"),
            Path.cwd() / "external" / "pdebench",
            Path(__file__).parent.parent.parent.parent / "external" / "pdebench",
        ]
        path = None
        for p in possible_paths:
            if p.exists():
                path = p
                break

    if path and path.exists():
        sys.path.insert(0, str(path))
        print(f"Added PDEBench path: {path}")
    elif pdebench_path:
        print(f"Warning: Specified path does not exist: {pdebench_path}")


def test_import(
    module_path: str,
    class_names: list[str] | None = None,
) -> ImportResult:
    """Test importing a module and optionally its classes."""
    try:
        module = __import__(module_path, fromlist=class_names or [""])
        if class_names:
            for cls_name in class_names:
                getattr(module, cls_name)
        return ImportResult(module_path, True, None)
    except Exception as e:
        return ImportResult(module_path, False, str(e))


def test_fno_models(verbose: bool = False) -> list[ImportResult]:
    """Test FNO model imports."""
    results = []

    # Test FNO module (models are in fno.fno submodule)
    result = test_import("pdebench.models.fno.fno")
    results.append(ImportResult("pdebench.models.fno.fno", result.success, result.error))
    if verbose and result.success:
        print("  FNO module imported")

    if not result.success:
        return results

    # Test individual FNO models
    try:
        from pdebench.models.fno.fno import FNO1d, FNO2d, FNO3d

        for cls_name, cls in [("FNO1d", FNO1d), ("FNO2d", FNO2d), ("FNO3d", FNO3d)]:
            results.append(ImportResult(f"FNO.{cls_name}", True, None))
            if verbose:
                print(f"  {cls_name} class available")
    except ImportError as e:
        results.append(ImportResult("FNO classes", False, str(e)))

    return results


def test_unet_models(verbose: bool = False) -> list[ImportResult]:
    """Test U-Net model imports."""
    results = []

    # Test U-Net module (models are in unet.unet submodule)
    result = test_import("pdebench.models.unet.unet")
    results.append(ImportResult("pdebench.models.unet.unet", result.success, result.error))
    if verbose and result.success:
        print("  U-Net module imported")

    if not result.success:
        return results

    # Test individual U-Net models
    try:
        from pdebench.models.unet.unet import UNet1d, UNet2d, UNet3d

        for cls_name, cls in [("UNet1d", UNet1d), ("UNet2d", UNet2d), ("UNet3d", UNet3d)]:
            results.append(ImportResult(f"UNet.{cls_name}", True, None))
            if verbose:
                print(f"  {cls_name} class available")
    except ImportError as e:
        results.append(ImportResult("UNet classes", False, str(e)))

    return results


def test_pinn_models(verbose: bool = False) -> list[ImportResult]:
    """Test PINN model imports."""
    results = []

    # Test PINN module
    result = test_import("pdebench.models.pinn")
    results.append(ImportResult("pdebench.models.pinn", result.success, result.error))
    if verbose and result.success:
        print("  PINN module imported")

    return results


def test_data_loading(verbose: bool = False) -> list[ImportResult]:
    """Test data loading utilities."""
    results = []

    # Test data download module
    result = test_import("pdebench.data_download.download_direct")
    results.append(ImportResult("data_download", result.success, result.error))
    if verbose and result.success:
        print("  Data download module imported")

    return results


def test_model_instantiation(verbose: bool = False) -> list[ImportResult]:
    """Test that models can be instantiated (without training)."""
    results = []

    try:
        import torch
        from pdebench.models.fno.fno import FNO1d

        # Try to instantiate a simple FNO1d model
        model = FNO1d(
            num_channels=1,
            modes=16,
            width=64,
        )
        results.append(ImportResult("FNO1d instantiation", True, None))
        if verbose:
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  FNO1d instantiated ({param_count:,} parameters)")
    except Exception as e:
        results.append(ImportResult("FNO1d instantiation", False, str(e)))

    try:
        from pdebench.models.unet.unet import UNet1d

        # Try to instantiate a simple UNet1d model
        model = UNet1d(
            in_channels=2,
            out_channels=1,
        )
        results.append(ImportResult("UNet1d instantiation", True, None))
        if verbose:
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  UNet1d instantiated ({param_count:,} parameters)")
    except Exception as e:
        results.append(ImportResult("UNet1d instantiation", False, str(e)))

    return results


def main() -> int:
    """Run all PDEBench import tests."""
    parser = argparse.ArgumentParser(
        description="Test PDEBench model imports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output",
    )
    parser.add_argument(
        "--pdebench-path",
        type=str,
        default=None,
        help="Path to PDEBench source directory",
    )
    parser.add_argument(
        "--skip-instantiation",
        action="store_true",
        help="Skip model instantiation tests",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("PDEBench Import Test Suite")
    print("=" * 50)

    # Setup PDEBench path
    setup_pdebench_path(args.pdebench_path)

    results: list[ImportResult] = []

    # Test base PDEBench import
    print("\n--- Base PDEBench Import ---")
    result = test_import("pdebench")
    results.append(result)
    status = "[OK]" if result.success else "[FAIL]"
    print(f"{status} pdebench")
    if not result.success:
        print(f"  Error: {result.error}")
        print("\nCannot continue without base PDEBench import")
        return 1

    # Test FNO models
    print("\n--- FNO Models ---")
    fno_results = test_fno_models(args.verbose)
    for r in fno_results:
        results.append(r)
        status = "[OK]" if r.success else "[FAIL]"
        print(f"{status} {r.name}")
        if not r.success:
            print(f"  Error: {r.error}")

    # Test U-Net models
    print("\n--- U-Net Models ---")
    unet_results = test_unet_models(args.verbose)
    for r in unet_results:
        results.append(r)
        status = "[OK]" if r.success else "[FAIL]"
        print(f"{status} {r.name}")
        if not r.success:
            print(f"  Error: {r.error}")

    # Test PINN models
    print("\n--- PINN Models ---")
    pinn_results = test_pinn_models(args.verbose)
    for r in pinn_results:
        results.append(r)
        status = "[OK]" if r.success else "[FAIL]"
        print(f"{status} {r.name}")
        if not r.success:
            print(f"  Error: {r.error}")

    # Test data loading
    print("\n--- Data Loading ---")
    data_results = test_data_loading(args.verbose)
    for r in data_results:
        results.append(r)
        status = "[OK]" if r.success else "[FAIL]"
        print(f"{status} {r.name}")
        if not r.success:
            print(f"  Error: {r.error}")

    # Test model instantiation
    if not args.skip_instantiation:
        print("\n--- Model Instantiation ---")
        inst_results = test_model_instantiation(args.verbose)
        for r in inst_results:
            results.append(r)
            status = "[OK]" if r.success else "[FAIL]"
            print(f"{status} {r.name}")
            if not r.success:
                print(f"  Error: {r.error}")

    # Summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    passed = sum(1 for r in results if r.success)
    failed = len(results) - passed
    print(f"Total: {passed} passed, {failed} failed")

    if failed > 0:
        print("\nFailed tests:")
        for r in results:
            if not r.success:
                print(f"  - {r.name}")
                if args.verbose and r.error:
                    print(f"    {r.error}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
