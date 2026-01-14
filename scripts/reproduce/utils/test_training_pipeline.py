#!/usr/bin/env python3
"""Test PDEBench training pipeline with synthetic data.

This script validates that the full training pipeline works correctly
by training FNO and U-Net models on synthetic 1D advection-like data.

Usage:
    python test_training_pipeline.py [--epochs N] [--device DEVICE]
"""
from __future__ import annotations

import os

# Set deepxde backend BEFORE any imports
os.environ.setdefault("DDEBACKEND", "pytorch")

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def generate_synthetic_advection_data(
    n_samples: int = 100,
    n_points: int = 128,
    n_timesteps: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic 1D advection-like data.

    Creates simple wave propagation data for testing the training pipeline.

    Returns:
        inputs: (n_samples, n_points, n_timesteps) initial conditions
        targets: (n_samples, n_points, 1) solution at final time
    """
    x = np.linspace(0, 2 * np.pi, n_points)
    inputs = []
    targets = []

    for _ in range(n_samples):
        # Random wave parameters
        k = np.random.randint(1, 5)  # wavenumber
        phase = np.random.uniform(0, 2 * np.pi)
        amplitude = np.random.uniform(0.5, 1.5)
        velocity = np.random.uniform(0.5, 2.0)

        # Generate time series (input)
        input_seq = []
        for t in range(n_timesteps):
            wave = amplitude * np.sin(k * x - velocity * t * 0.1 + phase)
            input_seq.append(wave)
        inputs.append(np.stack(input_seq, axis=-1))

        # Target is the wave at a future time
        target = amplitude * np.sin(k * x - velocity * n_timesteps * 0.1 + phase)
        targets.append(target[:, np.newaxis])

    inputs = torch.tensor(np.array(inputs), dtype=torch.float32)
    targets = torch.tensor(np.array(targets), dtype=torch.float32)

    return inputs, targets


def test_fno_training(
    device: torch.device,
    epochs: int = 5,
    verbose: bool = False,
) -> tuple[bool, str]:
    """Test FNO1d training on synthetic data."""
    try:
        # Add PDEBench to path
        sys.path.insert(0, "/workspace/external/pdebench")
        from pdebench.models.fno.fno import FNO1d

        # Generate data
        n_points = 128
        inputs, targets = generate_synthetic_advection_data(n_samples=64, n_points=n_points)

        # Create spatial grid (required by FNO)
        # Grid shape: (batch, n_points, 1) - must be contiguous for each sample
        grid = torch.linspace(0, 1, n_points).reshape(1, n_points, 1)
        grid = grid.repeat(inputs.shape[0], 1, 1)  # Use repeat instead of expand

        dataset = TensorDataset(inputs, targets, grid)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

        # Create model
        model = FNO1d(
            num_channels=1,
            modes=16,
            width=32,
            initial_step=inputs.shape[-1],
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        # Training loop
        model.train()
        losses = []
        start_time = time.perf_counter()

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_inputs, batch_targets, batch_grid in dataloader:
                batch_inputs = batch_inputs.to(device)
                batch_targets = batch_targets.to(device)
                batch_grid = batch_grid.to(device)

                optimizer.zero_grad()
                outputs = model(batch_inputs, batch_grid)
                # FNO output has shape (batch, points, 1, 1), squeeze to (batch, points, 1)
                outputs = outputs.squeeze(-1)
                loss = criterion(outputs, batch_targets)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            if verbose:
                print(f"    Epoch {epoch + 1}/{epochs}: loss = {avg_loss:.6f}")

        duration = time.perf_counter() - start_time

        # Check that loss decreased
        if losses[-1] < losses[0]:
            return True, f"trained {epochs} epochs in {duration:.1f}s, loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
        else:
            return False, f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    except Exception as e:
        return False, str(e)


def test_unet_training(
    device: torch.device,
    epochs: int = 5,
    verbose: bool = False,
) -> tuple[bool, str]:
    """Test UNet1d training on synthetic data."""
    try:
        sys.path.insert(0, "/workspace/external/pdebench")
        from pdebench.models.unet.unet import UNet1d

        # Generate data
        inputs, targets = generate_synthetic_advection_data(n_samples=64)
        # UNet expects (batch, channels, length)
        inputs = inputs.permute(0, 2, 1)  # (batch, timesteps, points) -> (batch, timesteps, points)
        targets = targets.permute(0, 2, 1)  # (batch, points, 1) -> (batch, 1, points)

        dataset = TensorDataset(inputs, targets)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

        # Create model
        model = UNet1d(
            in_channels=inputs.shape[1],
            out_channels=1,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        # Training loop
        model.train()
        losses = []
        start_time = time.perf_counter()

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_inputs, batch_targets in dataloader:
                batch_inputs = batch_inputs.to(device)
                batch_targets = batch_targets.to(device)

                optimizer.zero_grad()
                outputs = model(batch_inputs)
                loss = criterion(outputs, batch_targets)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            if verbose:
                print(f"    Epoch {epoch + 1}/{epochs}: loss = {avg_loss:.6f}")

        duration = time.perf_counter() - start_time

        if losses[-1] < losses[0]:
            return True, f"trained {epochs} epochs in {duration:.1f}s, loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
        else:
            return False, f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    except Exception as e:
        return False, str(e)


def main() -> int:
    """Run training pipeline tests."""
    parser = argparse.ArgumentParser(
        description="Test PDEBench training pipeline with synthetic data",
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cuda:0",
        help="Device to use (default: cuda:0)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show training progress",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("PDEBench Training Pipeline Test")
    print("=" * 50)

    # Check device
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[FAIL] CUDA not available, falling back to CPU")
            device = torch.device("cpu")
        else:
            device = torch.device(args.device)
            props = torch.cuda.get_device_properties(device)
            print(f"Device: {props.name}")
    else:
        device = torch.device(args.device)
        print(f"Device: {args.device}")

    print(f"Epochs: {args.epochs}")
    print()

    results = []

    # Test FNO training
    print("--- FNO1d Training ---")
    success, msg = test_fno_training(device, args.epochs, args.verbose)
    results.append(("FNO1d", success, msg))
    status = "[OK]" if success else "[FAIL]"
    print(f"{status} {msg}")

    # Test UNet training
    print("\n--- UNet1d Training ---")
    success, msg = test_unet_training(device, args.epochs, args.verbose)
    results.append(("UNet1d", success, msg))
    status = "[OK]" if success else "[FAIL]"
    print(f"{status} {msg}")

    # Summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    passed = sum(1 for _, success, _ in results if success)
    for name, success, msg in results:
        status = "[OK] PASS" if success else "[FAIL]"
        print(f"  {status}: {name}")

    print(f"\nTotal: {passed}/{len(results)} tests passed")

    if passed == len(results):
        print("\n[OK] Training pipeline is working correctly!")
    else:
        print("\n[FAIL] Some training tests failed.")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
