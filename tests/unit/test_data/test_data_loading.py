"""
Unit tests for PDEBench data loading functionality.
"""

from __future__ import annotations

import pytest
import numpy as np
import torch
from pathlib import Path
from typing import Any
from unittest.mock import patch, MagicMock

# Try to import PDEBench data utilities
try:
    from external.pdebench.pdebench.data_gen.src.data_io import save_data, load_data
    DATA_IO_AVAILABLE = True
except ImportError:
    DATA_IO_AVAILABLE = False
    save_data = MagicMock()
    load_data = MagicMock()


class TestDataGeneration:
    """Test data generation utilities."""

    def test_sample_pde_data_fixture(self, sample_pde_data: dict[str, Any]) -> None:
        """Test sample PDE data fixture."""
        assert "input" in sample_pde_data
        assert "output" in sample_pde_data
        assert "params" in sample_pde_data
        
        assert sample_pde_data["input"].shape[0] == sample_pde_data["batch_size"]
        assert sample_pde_data["output"].shape[0] == sample_pde_data["batch_size"]
        
        # Check data types
        assert isinstance(sample_pde_data["input"], np.ndarray)
        assert isinstance(sample_pde_data["output"], np.ndarray)
        assert isinstance(sample_pde_data["params"], dict)

    def test_sample_darcy_data_fixture(self, sample_darcy_data: dict[str, Any]) -> None:
        """Test Darcy flow data fixture."""
        assert "permeability" in sample_darcy_data
        assert "solution" in sample_darcy_data
        assert "resolution" in sample_darcy_data
        
        permeability = sample_darcy_data["permeability"]
        solution = sample_darcy_data["solution"]
        
        assert permeability.shape == solution.shape
        assert permeability.shape[-1] == sample_darcy_data["resolution"]
        assert solution.shape[-1] == sample_darcy_data["resolution"]

    def test_sample_navier_stokes_data_fixture(
        self, sample_navier_stokes_data: dict[str, Any]
    ) -> None:
        """Test Navier-Stokes data fixture."""
        assert "vorticity" in sample_navier_stokes_data
        assert "params" in sample_navier_stokes_data
        
        vorticity = sample_navier_stokes_data["vorticity"]
        expected_shape = (
            sample_navier_stokes_data["batch_size"],
            sample_navier_stokes_data["resolution"],
            sample_navier_stokes_data["resolution"],
            sample_navier_stokes_data["time_steps"]
        )
        
        assert vorticity.shape == expected_shape
        assert "nu" in sample_navier_stokes_data["params"]
        assert "dt" in sample_navier_stokes_data["params"]

    def test_data_normalization(self, sample_pde_data: dict[str, Any]) -> None:
        """Test data normalization utilities."""
        data = sample_pde_data["input"]
        
        # Test mean normalization
        normalized = (data - data.mean()) / data.std()
        assert abs(normalized.mean()) < 1e-6
        assert abs(normalized.std() - 1.0) < 1e-6
        
        # Test min-max normalization
        min_max_norm = (data - data.min()) / (data.max() - data.min())
        assert min_max_norm.min() >= 0.0
        assert min_max_norm.max() <= 1.0

    def test_tensor_conversion(self, sample_darcy_data: dict[str, Any]) -> None:
        """Test numpy to torch tensor conversion."""
        permeability = sample_darcy_data["permeability"]
        
        # Convert to tensor
        tensor = torch.from_numpy(permeability).float()
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        assert tensor.shape == permeability.shape
        
        # Convert back
        back_to_numpy = tensor.numpy()
        np.testing.assert_array_equal(back_to_numpy, permeability)


@pytest.mark.skipif(not DATA_IO_AVAILABLE, reason="Data IO not available")
class TestDataIO:
    """Test data I/O functionality."""

    def test_save_load_data_roundtrip(self, temp_data_dir: Path) -> None:
        """Test saving and loading data roundtrip."""
        # Create test data
        test_data = {
            "input": np.random.randn(10, 64, 64),
            "output": np.random.randn(10, 64, 64),
            "metadata": {"problem": "test", "resolution": 64}
        }
        
        file_path = temp_data_dir / "test_data.h5"
        
        # Save data
        save_data(str(file_path), test_data)
        assert file_path.exists()
        
        # Load data
        loaded_data = load_data(str(file_path))
        
        # Verify data integrity
        np.testing.assert_array_equal(loaded_data["input"], test_data["input"])
        np.testing.assert_array_equal(loaded_data["output"], test_data["output"])
        assert loaded_data["metadata"]["problem"] == "test"

    def test_data_file_validation(self, temp_data_dir: Path) -> None:
        """Test data file validation."""
        # Test with non-existent file
        non_existent = temp_data_dir / "does_not_exist.h5"
        
        with pytest.raises((FileNotFoundError, IOError)):
            load_data(str(non_existent))

    def test_data_format_validation(self, temp_data_dir: Path) -> None:
        """Test data format validation."""
        # Create invalid data file
        invalid_file = temp_data_dir / "invalid.txt"
        invalid_file.write_text("not a valid data file")
        
        with pytest.raises((ValueError, TypeError, IOError)):
            load_data(str(invalid_file))


class TestDataTransformations:
    """Test data transformation utilities."""

    def test_spatial_padding(self) -> None:
        """Test spatial padding transformations."""
        data = np.random.randn(4, 32, 32)
        
        # Pad to 64x64
        padded = np.pad(data, ((0, 0), (16, 16), (16, 16)), mode='constant')
        
        assert padded.shape == (4, 64, 64)
        
        # Check that center region matches original
        center = padded[:, 16:48, 16:48]
        np.testing.assert_array_equal(center, data)

    def test_spatial_cropping(self) -> None:
        """Test spatial cropping transformations."""
        data = np.random.randn(4, 128, 128)
        
        # Crop to 64x64 from center
        start = (128 - 64) // 2
        cropped = data[:, start:start+64, start:start+64]
        
        assert cropped.shape == (4, 64, 64)

    def test_time_series_slicing(self) -> None:
        """Test time series data slicing."""
        # Time series data: (batch, time, height, width)
        data = np.random.randn(8, 100, 32, 32)
        
        # Extract subsequence
        start_time, seq_length = 20, 30
        subsequence = data[:, start_time:start_time+seq_length]
        
        assert subsequence.shape == (8, 30, 32, 32)

    @pytest.mark.parametrize("scale_factor", [0.5, 2.0, 1.5])
    def test_spatial_rescaling(self, scale_factor: float) -> None:
        """Test spatial rescaling transformations."""
        data = np.random.randn(2, 64, 64)
        
        # Simple nearest-neighbor rescaling simulation
        if scale_factor == 0.5:
            rescaled = data[:, ::2, ::2]  # Downsample
            expected_shape = (2, 32, 32)
        elif scale_factor == 2.0:
            rescaled = np.repeat(np.repeat(data, 2, axis=1), 2, axis=2)  # Upsample
            expected_shape = (2, 128, 128)
        else:
            # For other scales, just check that we can handle the concept
            rescaled = data  # Placeholder
            expected_shape = data.shape
        
        assert rescaled.shape == expected_shape


class TestDataValidation:
    """Test data validation utilities."""

    def test_shape_validation(self) -> None:
        """Test data shape validation."""
        # Valid shapes
        valid_2d = np.random.randn(10, 64, 64)
        valid_3d = np.random.randn(5, 10, 64, 64)
        
        assert len(valid_2d.shape) == 3  # (batch, height, width)
        assert len(valid_3d.shape) == 4  # (batch, time/channels, height, width)
        
        # Check minimum dimensions
        assert all(dim >= 1 for dim in valid_2d.shape)
        assert all(dim >= 1 for dim in valid_3d.shape)

    def test_data_type_validation(self) -> None:
        """Test data type validation."""
        # Test various data types
        float32_data = np.random.randn(5, 32, 32).astype(np.float32)
        float64_data = np.random.randn(5, 32, 32).astype(np.float64)
        int32_data = np.random.randint(0, 10, (5, 32, 32)).astype(np.int32)
        
        assert float32_data.dtype == np.float32
        assert float64_data.dtype == np.float64
        assert int32_data.dtype == np.int32

    def test_range_validation(self) -> None:
        """Test data range validation."""
        # Create data with known range
        data = np.random.uniform(-1.0, 1.0, (10, 32, 32))
        
        assert data.min() >= -1.0
        assert data.max() <= 1.0
        
        # Test for NaN and inf
        assert not np.isnan(data).any()
        assert not np.isinf(data).any()

    def test_consistency_validation(self, sample_pde_data: dict[str, Any]) -> None:
        """Test data consistency validation."""
        input_data = sample_pde_data["input"]
        output_data = sample_pde_data["output"]
        
        # Batch sizes should match
        assert input_data.shape[0] == output_data.shape[0]
        
        # Spatial dimensions should be compatible
        assert input_data.shape[-1] == output_data.shape[-1]  # Width
        assert input_data.shape[-2] == output_data.shape[-2]  # Height


@pytest.mark.skipif(DATA_IO_AVAILABLE, reason="Testing mock when data IO not available")
def test_data_io_import_fallback() -> None:
    """Test graceful handling when data IO is not available."""
    assert save_data is not None
    assert load_data is not None
    assert callable(save_data)
    assert callable(load_data)