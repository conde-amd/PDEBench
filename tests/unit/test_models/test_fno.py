"""
Unit tests for Fourier Neural Operator (FNO) model.
"""

from __future__ import annotations

import pytest
import torch
import numpy as np
from unittest.mock import patch, MagicMock

# Import FNO from PDEBench if available
try:
    from external.pdebench.pdebench.models.fno.fno import FNO2d
    FNO_AVAILABLE = True
except ImportError:
    FNO_AVAILABLE = False
    FNO2d = MagicMock


@pytest.mark.skipif(not FNO_AVAILABLE, reason="FNO not available")
class TestFNO2d:
    """Test suite for FNO2d model."""

    @pytest.fixture
    def fno_model(self, device: torch.device) -> FNO2d:
        """Create FNO model for testing."""
        model = FNO2d(
            modes1=12,
            modes2=12, 
            width=64,
            layers=4,
            fc_dim=128,
            in_dim=3,
            out_dim=1
        )
        return model.to(device)

    @pytest.fixture
    def sample_input(self, device: torch.device) -> torch.Tensor:
        """Create sample input tensor."""
        batch_size, in_channels, height, width = 2, 3, 64, 64
        return torch.randn(batch_size, in_channels, height, width, device=device)

    def test_fno_initialization(self, fno_model: FNO2d) -> None:
        """Test FNO model initialization."""
        assert fno_model.modes1 == 12
        assert fno_model.modes2 == 12
        assert fno_model.width == 64
        assert fno_model.layers == 4
        assert isinstance(fno_model.fc0, torch.nn.Linear)
        assert isinstance(fno_model.fc1, torch.nn.Linear)
        assert isinstance(fno_model.fc2, torch.nn.Linear)

    def test_fno_forward_pass(
        self, 
        fno_model: FNO2d, 
        sample_input: torch.Tensor,
        device: torch.device
    ) -> None:
        """Test FNO forward pass."""
        fno_model.eval()
        
        with torch.no_grad():
            output = fno_model(sample_input)
        
        expected_shape = (sample_input.shape[0], 1, sample_input.shape[2], sample_input.shape[3])
        assert output.shape == expected_shape
        assert output.device == device
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_fno_gradient_flow(self, fno_model: FNO2d, sample_input: torch.Tensor) -> None:
        """Test gradient flow through FNO."""
        fno_model.train()
        
        output = fno_model(sample_input)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist and are not zero
        for name, param in fno_model.named_parameters():
            assert param.grad is not None, f"No gradient for parameter {name}"
            assert not torch.allclose(param.grad, torch.zeros_like(param.grad)), \
                f"Zero gradient for parameter {name}"

    def test_fno_different_input_sizes(self, device: torch.device) -> None:
        """Test FNO with different input sizes."""
        model = FNO2d(modes1=8, modes2=8, width=32, layers=2).to(device)
        
        sizes = [(32, 32), (64, 64), (128, 128)]
        
        for height, width in sizes:
            x = torch.randn(1, 3, height, width, device=device)
            output = model(x)
            assert output.shape == (1, 1, height, width)

    def test_fno_batch_consistency(self, fno_model: FNO2d, device: torch.device) -> None:
        """Test FNO batch processing consistency."""
        fno_model.eval()
        
        # Single sample
        single_input = torch.randn(1, 3, 64, 64, device=device)
        with torch.no_grad():
            single_output = fno_model(single_input)
        
        # Batch with same sample repeated
        batch_input = single_input.repeat(4, 1, 1, 1)
        with torch.no_grad():
            batch_output = fno_model(batch_input)
        
        # Results should be identical for each batch element
        for i in range(4):
            torch.testing.assert_close(single_output[0], batch_output[i], rtol=1e-5, atol=1e-7)

    @pytest.mark.gpu
    def test_fno_memory_efficiency(self, device: torch.device) -> None:
        """Test FNO memory usage."""
        if device.type == "cpu":
            pytest.skip("Memory test only relevant for GPU")
            
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()
        
        model = FNO2d(modes1=16, modes2=16, width=128, layers=4).to(device)
        x = torch.randn(8, 3, 128, 128, device=device)
        
        with torch.no_grad():
            output = model(x)
        
        peak_memory = torch.cuda.max_memory_allocated()
        memory_usage = (peak_memory - initial_memory) / 1024**3  # GB
        
        # Assert reasonable memory usage (adjust threshold as needed)
        assert memory_usage < 2.0, f"Memory usage too high: {memory_usage:.2f} GB"

    def test_fno_parameter_count(self, fno_model: FNO2d) -> None:
        """Test FNO parameter count is reasonable."""
        total_params = sum(p.numel() for p in fno_model.parameters())
        trainable_params = sum(p.numel() for p in fno_model.parameters() if p.requires_grad)
        
        assert total_params == trainable_params  # All parameters should be trainable
        assert 10_000 < total_params < 10_000_000  # Reasonable range

    @pytest.mark.parametrize("modes", [4, 8, 12, 16])
    def test_fno_different_modes(self, modes: int, device: torch.device) -> None:
        """Test FNO with different Fourier modes."""
        model = FNO2d(modes1=modes, modes2=modes, width=32, layers=2).to(device)
        x = torch.randn(2, 3, 64, 64, device=device)
        
        output = model(x)
        assert output.shape == (2, 1, 64, 64)

    def test_fno_reproducibility(self, device: torch.device) -> None:
        """Test FNO reproducibility with fixed seed."""
        torch.manual_seed(42)
        model1 = FNO2d(modes1=8, modes2=8, width=32, layers=2).to(device)
        x = torch.randn(1, 3, 32, 32, device=device)
        
        torch.manual_seed(42)
        model2 = FNO2d(modes1=8, modes2=8, width=32, layers=2).to(device)
        
        model1.eval()
        model2.eval()
        
        with torch.no_grad():
            output1 = model1(x)
            output2 = model2(x)
        
        torch.testing.assert_close(output1, output2)


@pytest.mark.skipif(FNO_AVAILABLE, reason="Testing mock when FNO not available")
def test_fno_import_fallback() -> None:
    """Test graceful handling when FNO is not available."""
    # This test runs when FNO is not available
    assert FNO2d is not None  # Should be MagicMock
    assert callable(FNO2d)