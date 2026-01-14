#!/usr/bin/env python3
"""Debug FNO model input/output shapes.

This script helps understand the expected tensor shapes for FNO models.

Usage:
    python test_fno_shapes.py
"""
from __future__ import annotations

import os

os.environ.setdefault("DDEBACKEND", "pytorch")

import sys

sys.path.insert(0, "/workspace/external/pdebench")

import torch
from pdebench.models.fno.fno import FNO1d


def main() -> int:
    """Test FNO shapes."""
    print("=" * 50)
    print("FNO1d Shape Debug")
    print("=" * 50)

    # Model parameters
    num_channels = 1
    modes = 16
    width = 32
    initial_step = 10
    n_points = 128
    batch_size = 4

    print(f"\nModel config:")
    print(f"  num_channels: {num_channels}")
    print(f"  modes: {modes}")
    print(f"  width: {width}")
    print(f"  initial_step: {initial_step}")

    # Create model
    model = FNO1d(
        num_channels=num_channels,
        modes=modes,
        width=width,
        initial_step=initial_step,
    )

    # Create test input
    # Input shape: (batch, n_points, initial_step * num_channels)
    x = torch.randn(batch_size, n_points, initial_step * num_channels)

    # Grid shape: (batch, n_points, 1)
    grid = torch.linspace(0, 1, n_points).reshape(1, n_points, 1)
    grid = grid.repeat(batch_size, 1, 1)

    print(f"\nInput shapes:")
    print(f"  x: {x.shape}")
    print(f"  grid: {grid.shape}")

    # Forward pass
    out = model(x, grid)

    print(f"\nOutput shape:")
    print(f"  out: {out.shape}")

    # Expected target shape for training
    print(f"\nFor training, target should be: ({batch_size}, {n_points}, {num_channels})")

    # Test with GPU if available
    if torch.cuda.is_available():
        print("\n--- GPU Test ---")
        device = torch.device("cuda:0")
        model = model.to(device)
        x = x.to(device)
        grid = grid.to(device)
        out = model(x, grid)
        print(f"  GPU output shape: {out.shape}")
        print(f"  Device: {out.device}")

    print("\n[OK] FNO shape test completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
