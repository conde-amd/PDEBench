"""
Unit tests for U-Net model.
"""

from __future__ import annotations

import pytest
import torch
import numpy as np
from unittest.mock import MagicMock

# Import U-Net from PDEBench if available
try:
    from external.pdebench.pdebench.models.unet.unet import UNet
    UNET_AVAILABLE = True
except ImportError:
    UNET_AVAILABLE = False
    UNet = MagicMock


@pytest.mark.skipif(not UNET_AVAILABLE, reason="U-Net not available")
class TestUNet:
    """Test suite for U-Net model."""

    @pytest.fixture
    def unet_model(self, device: torch.device) -> UNet:
        """Create U-Net model for testing."""
        model = UNet(
            in_channels=3,
            out_channels=1,
            init_features=32,
            depth=4
        )
        return model.to(device)

    @pytest.fixture
    def sample_input(self, device: torch.device) -> torch.Tensor:
        """Create sample input tensor."""
        batch_size, in_channels, height, width = 2, 3, 128, 128
        return torch.randn(batch_size, in_channels, height, width, device=device)

    def test_unet_initialization(self, unet_model: UNet) -> None:
        """Test U-Net model initialization."""
        assert hasattr(unet_model, 'encoder')
        assert hasattr(unet_model, 'decoder') 
        assert hasattr(unet_model, 'bottleneck')
        
        # Check if model has expected structure
        total_params = sum(p.numel() for p in unet_model.parameters())
        assert total_params > 1000  # Should have reasonable number of parameters

    def test_unet_forward_pass(
        self, 
        unet_model: UNet, 
        sample_input: torch.Tensor,
        device: torch.device
    ) -> None:
        """Test U-Net forward pass."""
        unet_model.eval()
        
        with torch.no_grad():
            output = unet_model(sample_input)
        
        expected_shape = (sample_input.shape[0], 1, sample_input.shape[2], sample_input.shape[3])
        assert output.shape == expected_shape
        assert output.device == device
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_unet_gradient_flow(self, unet_model: UNet, sample_input: torch.Tensor) -> None:
        """Test gradient flow through U-Net."""
        unet_model.train()
        
        output = unet_model(sample_input)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist and are not zero
        gradient_norms = []
        for name, param in unet_model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                gradient_norms.append(grad_norm)
        
        assert len(gradient_norms) > 0, "No gradients found"
        assert any(norm > 1e-8 for norm in gradient_norms), "All gradients too small"

    def test_unet_different_input_sizes(self, device: torch.device) -> None:
        """Test U-Net with different input sizes."""
        model = UNet(in_channels=3, out_channels=1, init_features=16, depth=3).to(device)
        
        # U-Net typically requires power-of-2 sizes due to pooling
        sizes = [(64, 64), (128, 128), (256, 256)]
        
        for height, width in sizes:
            x = torch.randn(1, 3, height, width, device=device)
            output = model(x)
            assert output.shape == (1, 1, height, width)

    def test_unet_skip_connections(self, device: torch.device) -> None:
        """Test U-Net skip connections functionality."""
        model = UNet(in_channels=1, out_channels=1, init_features=16, depth=3).to(device)
        
        # Create input with distinct pattern
        x = torch.zeros(1, 1, 64, 64, device=device)
        x[:, :, 16:48, 16:48] = 1.0  # Square in center
        
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        # Skip connections should preserve some spatial information
        # Check that output has some correlation with input structure
        center_region = output[:, :, 16:48, 16:48]
        outer_region = torch.cat([
            output[:, :, :16, :],
            output[:, :, 48:, :],
            output[:, :, 16:48, :16],
            output[:, :, 16:48, 48:]
        ])
        
        center_mean = center_region.mean()
        outer_mean = outer_region.mean()
        
        # Some difference should exist due to skip connections
        assert abs(center_mean - outer_mean) > 1e-6

    def test_unet_batch_consistency(self, unet_model: UNet, device: torch.device) -> None:
        """Test U-Net batch processing consistency."""
        unet_model.eval()
        
        # Single sample
        single_input = torch.randn(1, 3, 128, 128, device=device)
        with torch.no_grad():
            single_output = unet_model(single_input)
        
        # Batch with same sample repeated
        batch_input = single_input.repeat(4, 1, 1, 1)
        with torch.no_grad():
            batch_output = unet_model(batch_input)
        
        # Results should be identical for each batch element
        for i in range(4):
            torch.testing.assert_close(single_output[0], batch_output[i], rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("depth", [2, 3, 4, 5])
    def test_unet_different_depths(self, depth: int, device: torch.device) -> None:
        """Test U-Net with different depths."""
        model = UNet(
            in_channels=1, 
            out_channels=1, 
            init_features=16, 
            depth=depth
        ).to(device)
        
        # Input size must be divisible by 2^depth
        size = 2 ** (depth + 2)  # Ensure sufficient resolution
        x = torch.randn(1, 1, size, size, device=device)
        
        output = model(x)
        assert output.shape == (1, 1, size, size)

    @pytest.mark.parametrize("features", [8, 16, 32, 64])
    def test_unet_different_features(self, features: int, device: torch.device) -> None:
        """Test U-Net with different feature numbers."""
        model = UNet(
            in_channels=2, 
            out_channels=2, 
            init_features=features, 
            depth=3
        ).to(device)
        
        x = torch.randn(2, 2, 64, 64, device=device)
        output = model(x)
        assert output.shape == (2, 2, 64, 64)

    def test_unet_parameter_count(self, unet_model: UNet) -> None:
        """Test U-Net parameter count is reasonable."""
        total_params = sum(p.numel() for p in unet_model.parameters())
        trainable_params = sum(p.numel() for p in unet_model.parameters() if p.requires_grad)
        
        assert total_params == trainable_params  # All parameters should be trainable
        assert 1_000 < total_params < 50_000_000  # Reasonable range

    @pytest.mark.gpu
    def test_unet_memory_efficiency(self, device: torch.device) -> None:
        """Test U-Net memory usage."""
        if device.type == "cpu":
            pytest.skip("Memory test only relevant for GPU")
            
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()
        
        model = UNet(in_channels=3, out_channels=1, init_features=64, depth=4).to(device)
        x = torch.randn(4, 3, 256, 256, device=device)
        
        with torch.no_grad():
            output = model(x)
        
        peak_memory = torch.cuda.max_memory_allocated()
        memory_usage = (peak_memory - initial_memory) / 1024**3  # GB
        
        # Assert reasonable memory usage
        assert memory_usage < 3.0, f"Memory usage too high: {memory_usage:.2f} GB"

    def test_unet_reproducibility(self, device: torch.device) -> None:
        """Test U-Net reproducibility with fixed seed."""
        torch.manual_seed(42)
        model1 = UNet(in_channels=1, out_channels=1, init_features=16, depth=2).to(device)
        x = torch.randn(1, 1, 64, 64, device=device)
        
        torch.manual_seed(42)
        model2 = UNet(in_channels=1, out_channels=1, init_features=16, depth=2).to(device)
        
        model1.eval()
        model2.eval()
        
        with torch.no_grad():
            output1 = model1(x)
            output2 = model2(x)
        
        torch.testing.assert_close(output1, output2)


@pytest.mark.skipif(UNET_AVAILABLE, reason="Testing mock when U-Net not available")
def test_unet_import_fallback() -> None:
    """Test graceful handling when U-Net is not available."""
    # This test runs when U-Net is not available
    assert UNet is not None  # Should be MagicMock
    assert callable(UNet)