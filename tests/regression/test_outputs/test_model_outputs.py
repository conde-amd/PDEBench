"""
Regression tests for PDEBench model outputs.
"""

from __future__ import annotations

import pytest
import torch
import numpy as np
from pathlib import Path
import json
from typing import Any, Dict
from unittest.mock import MagicMock

# Import models if available
try:
    from external.pdebench.pdebench.models.fno.fno import FNO2d
    FNO_AVAILABLE = True
except ImportError:
    FNO_AVAILABLE = False
    FNO2d = MagicMock

try:
    from external.pdebench.pdebench.models.unet.unet import UNet
    UNET_AVAILABLE = True
except ImportError:
    UNET_AVAILABLE = False
    UNet = MagicMock


@pytest.mark.regression
class TestModelOutputRegression:
    """Test model outputs against reference results."""

    def save_reference_output(
        self,
        output: torch.Tensor,
        filename: str,
        reference_results_dir: Path
    ) -> None:
        """Save reference output for regression testing."""
        reference_results_dir.mkdir(parents=True, exist_ok=True)
        reference_file = reference_results_dir / f"{filename}.npy"
        
        np.save(reference_file, output.detach().cpu().numpy())

    def load_reference_output(
        self,
        filename: str,
        reference_results_dir: Path
    ) -> torch.Tensor:
        """Load reference output for comparison."""
        reference_file = reference_results_dir / f"{filename}.npy"
        
        if reference_file.exists():
            return torch.from_numpy(np.load(reference_file))
        else:
            # Return None if no reference exists (first run)
            return None

    def assert_output_regression(
        self,
        current_output: torch.Tensor,
        reference_output: torch.Tensor,
        tolerance: float = 1e-5,
        test_name: str = ""
    ) -> None:
        """Assert no regression in model outputs."""
        if reference_output is None:
            pytest.skip(f"No reference output found for {test_name} - this may be the first run")
        
        # Check shapes match
        assert current_output.shape == reference_output.shape, \
            f"Shape mismatch in {test_name}: {current_output.shape} vs {reference_output.shape}"
        
        # Check values match within tolerance
        max_diff = torch.max(torch.abs(current_output - reference_output)).item()
        relative_diff = max_diff / (torch.max(torch.abs(reference_output)).item() + 1e-10)
        
        assert max_diff < tolerance or relative_diff < tolerance, \
            f"Output regression in {test_name}: max_diff={max_diff:.2e}, rel_diff={relative_diff:.2e}"
        
        print(f"{test_name} - Max diff: {max_diff:.2e}, Relative diff: {relative_diff:.2e}")

    @pytest.mark.skipif(not FNO_AVAILABLE, reason="FNO not available")
    def test_fno_darcy_output_regression(
        self,
        sample_darcy_data: Dict[str, Any],
        device: torch.device,
        reference_results_dir: Path
    ) -> None:
        """Test FNO output regression on Darcy flow."""
        # Use fixed seed for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)
        
        model = FNO2d(
            modes1=8,
            modes2=8,
            width=32,
            layers=2,
            in_dim=1,
            out_dim=1
        ).to(device)
        
        # Use deterministic input
        permeability = torch.from_numpy(sample_darcy_data["permeability"][:2]).float()
        input_tensor = permeability.unsqueeze(1).to(device)  # Add channel dimension
        
        model.eval()
        with torch.no_grad():
            current_output = model(input_tensor)
        
        # Load reference output
        reference_output = self.load_reference_output("fno_darcy_output", reference_results_dir)
        
        if reference_output is not None:
            reference_output = reference_output.to(device)
            self.assert_output_regression(
                current_output, reference_output, 
                tolerance=1e-4, test_name="FNO Darcy"
            )
        else:
            # Save current output as reference for next run
            self.save_reference_output(current_output, "fno_darcy_output", reference_results_dir)
            pytest.skip("Saved reference output for FNO Darcy - rerun to perform regression test")

    @pytest.mark.skipif(not UNET_AVAILABLE, reason="U-Net not available")
    def test_unet_navier_stokes_output_regression(
        self,
        sample_navier_stokes_data: Dict[str, Any],
        device: torch.device,
        reference_results_dir: Path
    ) -> None:
        """Test U-Net output regression on Navier-Stokes."""
        torch.manual_seed(42)
        np.random.seed(42)
        
        model = UNet(
            in_channels=1,
            out_channels=1,
            init_features=16,
            depth=3
        ).to(device)
        
        # Use first time step as input
        vorticity = torch.from_numpy(sample_navier_stokes_data["vorticity"][:2]).float()
        input_tensor = vorticity[:, :, :, 0:1].permute(0, 3, 1, 2).to(device)  # (B, C, H, W)
        
        model.eval()
        with torch.no_grad():
            current_output = model(input_tensor)
        
        reference_output = self.load_reference_output("unet_ns_output", reference_results_dir)
        
        if reference_output is not None:
            reference_output = reference_output.to(device)
            self.assert_output_regression(
                current_output, reference_output,
                tolerance=1e-4, test_name="U-Net Navier-Stokes"
            )
        else:
            self.save_reference_output(current_output, "unet_ns_output", reference_results_dir)
            pytest.skip("Saved reference output for U-Net Navier-Stokes")

    def test_data_preprocessing_regression(
        self,
        sample_pde_data: Dict[str, Any],
        reference_results_dir: Path
    ) -> None:
        """Test data preprocessing output regression."""
        input_data = sample_pde_data["input"]
        
        # Apply standard preprocessing
        mean_val = input_data.mean()
        std_val = input_data.std()
        normalized_data = (input_data - mean_val) / std_val
        
        # Create tensor and apply additional transforms
        tensor_data = torch.from_numpy(normalized_data).float()
        
        # Apply some padding (common preprocessing step)
        padded_data = torch.nn.functional.pad(tensor_data, (2, 2, 2, 2), mode='constant', value=0)
        
        reference_preprocessing = self.load_reference_output("preprocessing_output", reference_results_dir)
        
        if reference_preprocessing is not None:
            self.assert_output_regression(
                padded_data, reference_preprocessing,
                tolerance=1e-6, test_name="Data Preprocessing"
            )
        else:
            self.save_reference_output(padded_data, "preprocessing_output", reference_results_dir)
            pytest.skip("Saved reference output for data preprocessing")


@pytest.mark.regression
class TestNumericalStabilityRegression:
    """Test numerical stability across different conditions."""

    def test_gradient_computation_stability(
        self,
        device: torch.device
    ) -> None:
        """Test that gradient computations remain stable."""
        torch.manual_seed(42)
        
        # Create simple model for testing
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 50),
            torch.nn.ReLU(),
            torch.nn.Linear(50, 1)
        ).to(device)
        
        x = torch.randn(32, 10, device=device, requires_grad=True)
        target = torch.randn(32, 1, device=device)
        
        # Forward pass
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check gradient norms
        total_grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_grad_norm += param.grad.norm().item() ** 2
        total_grad_norm = total_grad_norm ** 0.5
        
        # Assert gradients are reasonable
        assert not np.isnan(total_grad_norm), "Gradient norm is NaN"
        assert not np.isinf(total_grad_norm), "Gradient norm is infinite"
        assert total_grad_norm > 1e-8, f"Gradient norm too small: {total_grad_norm}"
        assert total_grad_norm < 1000, f"Gradient norm too large: {total_grad_norm}"

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_precision_stability(self, dtype: torch.dtype, device: torch.device) -> None:
        """Test numerical stability across different precisions."""
        torch.manual_seed(42)
        
        # Create identical computations in different precisions
        x = torch.randn(10, 10, device=device, dtype=dtype)
        
        # Matrix operations
        result1 = torch.matmul(x, x.T)
        result2 = x @ x.T
        
        # Should be identical
        diff = torch.max(torch.abs(result1 - result2)).item()
        tolerance = 1e-6 if dtype == torch.float32 else 1e-12
        
        assert diff < tolerance, f"Precision instability: {diff} > {tolerance} for {dtype}"

    def test_extreme_value_handling(self, device: torch.device) -> None:
        """Test handling of extreme values."""
        # Test very small values
        small_tensor = torch.tensor([1e-10, 1e-20, 1e-30], device=device)
        log_small = torch.log(small_tensor + 1e-35)  # Add epsilon to avoid log(0)
        
        assert not torch.isnan(log_small).any(), "NaN in log of small values"
        assert not torch.isinf(log_small).any(), "Inf in log of small values"
        
        # Test large values
        large_tensor = torch.tensor([1e10, 1e20, 1e30], device=device)
        exp_large = torch.exp(-large_tensor)  # Should be very small but not zero
        
        assert not torch.isnan(exp_large).any(), "NaN in exp of large negative values"
        assert torch.all(exp_large >= 0), "Negative values in exp output"

    def test_batch_size_consistency(self, device: torch.device) -> None:
        """Test that results are consistent across batch sizes."""
        torch.manual_seed(42)
        
        # Simple model
        model = torch.nn.Linear(5, 1).to(device)
        model.eval()
        
        # Single sample
        single_input = torch.randn(1, 5, device=device)
        with torch.no_grad():
            single_output = model(single_input)
        
        # Same sample in larger batch
        batch_input = single_input.repeat(10, 1)
        with torch.no_grad():
            batch_output = model(batch_input)
        
        # All batch outputs should match the single output
        for i in range(10):
            diff = torch.max(torch.abs(single_output - batch_output[i:i+1])).item()
            assert diff < 1e-6, f"Batch inconsistency at index {i}: {diff}"


@pytest.mark.regression
class TestDataConsistencyRegression:
    """Test data consistency and integrity."""

    def test_data_loading_consistency(
        self,
        sample_pde_data: Dict[str, Any],
        reference_results_dir: Path
    ) -> None:
        """Test that data loading is consistent."""
        input_data = sample_pde_data["input"]
        
        # Calculate statistics
        data_stats = {
            "mean": float(input_data.mean()),
            "std": float(input_data.std()),
            "min": float(input_data.min()),
            "max": float(input_data.max()),
            "shape": list(input_data.shape)
        }
        
        stats_file = reference_results_dir / "data_stats.json"
        
        if stats_file.exists():
            with open(stats_file, 'r') as f:
                reference_stats = json.load(f)
            
            # Check consistency
            for key in ["mean", "std", "min", "max"]:
                ref_val = reference_stats[key]
                current_val = data_stats[key]
                rel_diff = abs(current_val - ref_val) / (abs(ref_val) + 1e-10)
                
                assert rel_diff < 0.01, f"Data inconsistency in {key}: {current_val} vs {ref_val}"
            
            assert data_stats["shape"] == reference_stats["shape"], "Data shape changed"
            
        else:
            reference_results_dir.mkdir(parents=True, exist_ok=True)
            with open(stats_file, 'w') as f:
                json.dump(data_stats, f, indent=2)
            pytest.skip("Saved reference data statistics")

    def test_deterministic_operations(self, device: torch.device) -> None:
        """Test that operations are deterministic with fixed seed."""
        results = []
        
        for _ in range(3):  # Run multiple times
            torch.manual_seed(42)
            np.random.seed(42)
            
            x = torch.randn(10, 10, device=device)
            y = torch.nn.functional.relu(x)
            z = torch.matmul(y, y.T)
            result = torch.sum(z).item()
            
            results.append(result)
        
        # All results should be identical
        for i in range(1, len(results)):
            assert abs(results[i] - results[0]) < 1e-10, f"Non-deterministic behavior: {results}"

    def test_model_weight_initialization_consistency(self, device: torch.device) -> None:
        """Test that model weights are initialized consistently."""
        torch.manual_seed(42)
        model1 = torch.nn.Linear(10, 5).to(device)
        
        torch.manual_seed(42)
        model2 = torch.nn.Linear(10, 5).to(device)
        
        # Weights should be identical
        weight_diff = torch.max(torch.abs(model1.weight - model2.weight)).item()
        bias_diff = torch.max(torch.abs(model1.bias - model2.bias)).item()
        
        assert weight_diff < 1e-10, f"Weight initialization inconsistent: {weight_diff}"
        assert bias_diff < 1e-10, f"Bias initialization inconsistent: {bias_diff}"


@pytest.mark.regression 
class TestConfigurationRegression:
    """Test configuration consistency."""

    def test_model_architecture_consistency(self) -> None:
        """Test that model architectures remain consistent."""
        if not FNO_AVAILABLE:
            pytest.skip("FNO not available")
            
        model = FNO2d(modes1=8, modes2=8, width=32, layers=2)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # These should remain consistent across versions
        expected_structure = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "has_fc0": hasattr(model, 'fc0'),
            "has_fc1": hasattr(model, 'fc1'),
            "has_fc2": hasattr(model, 'fc2'),
        }
        
        # In a real scenario, you would load expected structure from file
        # and compare against it
        assert expected_structure["total_params"] > 0
        assert expected_structure["trainable_params"] == expected_structure["total_params"]
        assert expected_structure["has_fc0"]
        assert expected_structure["has_fc1"]
        assert expected_structure["has_fc2"]

    def test_hyperparameter_consistency(self, benchmark_config: Dict[str, Any]) -> None:
        """Test that hyperparameters remain within expected ranges."""
        assert "models" in benchmark_config
        assert "problems" in benchmark_config
        assert "batch_sizes" in benchmark_config
        
        # Check reasonable ranges
        assert all(bs > 0 for bs in benchmark_config["batch_sizes"])
        assert benchmark_config["max_runtime"] > 0