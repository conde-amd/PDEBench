"""
Shared pytest configuration for PDEBench test suite.

This module provides fixtures and configuration for unit, integration,
benchmark, and regression tests across the PDEBench project.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Generator

import numpy as np
import pytest
import torch


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add custom command line options for pytest."""
    parser.addoption(
        "--gpu-platform",
        action="store",
        default="auto",
        help="GPU platform to test: rocm, cuda, or auto",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow tests (benchmark and integration tests)",
    )
    parser.addoption(
        "--docker-tests",
        action="store_true", 
        default=False,
        help="Run Docker integration tests",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Configure pytest markers and settings."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselected by default)"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "docker: marks tests that require Docker"
    )
    config.addinivalue_line(
        "markers", "benchmark: marks performance benchmark tests"
    )
    config.addinivalue_line(
        "markers", "regression: marks regression tests"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Modify test collection based on command line options."""
    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)
                
    if not config.getoption("--docker-tests"):
        skip_docker = pytest.mark.skip(reason="need --docker-tests option to run")
        for item in items:
            if "docker" in item.keywords:
                item.add_marker(skip_docker)


@pytest.fixture(scope="session")
def gpu_platform(request: pytest.FixtureRequest) -> str:
    """Determine GPU platform for testing."""
    platform = request.config.getoption("--gpu-platform")
    if platform == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.version, "hip") and torch.version.hip is not None:
            return "rocm"
        else:
            return "cpu"
    return platform


@pytest.fixture(scope="session")
def device(gpu_platform: str) -> torch.device:
    """Get appropriate torch device for testing."""
    if gpu_platform in ("cuda", "rocm"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


@pytest.fixture
def temp_data_dir() -> Generator[Path, None, None]:
    """Create temporary directory for test data."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_pde_data() -> dict[str, Any]:
    """Generate sample PDE data for testing."""
    np.random.seed(42)
    batch_size, spatial_dim, time_steps = 4, 32, 20
    
    return {
        "input": np.random.randn(batch_size, spatial_dim, spatial_dim),
        "output": np.random.randn(batch_size, time_steps, spatial_dim, spatial_dim),
        "params": {"dx": 1.0 / spatial_dim, "dt": 0.01, "nu": 0.01},
        "spatial_dim": spatial_dim,
        "time_steps": time_steps,
        "batch_size": batch_size,
    }


@pytest.fixture
def sample_darcy_data() -> dict[str, Any]:
    """Generate sample Darcy flow data."""
    np.random.seed(42)
    batch_size, resolution = 8, 64
    
    # Permeability field
    a = np.random.randn(batch_size, resolution, resolution)
    # Solution field  
    u = np.random.randn(batch_size, resolution, resolution)
    
    return {
        "permeability": a,
        "solution": u,
        "resolution": resolution,
        "batch_size": batch_size,
    }


@pytest.fixture
def sample_navier_stokes_data() -> dict[str, Any]:
    """Generate sample Navier-Stokes data."""
    np.random.seed(42)
    batch_size, resolution, time_steps = 4, 64, 20
    
    # Vorticity field
    w = np.random.randn(batch_size, resolution, resolution, time_steps)
    
    return {
        "vorticity": w,
        "resolution": resolution,
        "time_steps": time_steps,
        "batch_size": batch_size,
        "params": {"nu": 1e-3, "dt": 1e-4},
    }


@pytest.fixture
def docker_test_config() -> dict[str, str]:
    """Configuration for Docker-based tests."""
    return {
        "amd_image": "pdebench-rocm",
        "cuda_image": "pdebench-cuda", 
        "data_dir": "/tmp/pdebench_test_data",
        "log_dir": "/tmp/pdebench_test_logs",
        "timeout": "300",  # 5 minutes
    }


@pytest.fixture
def benchmark_config() -> dict[str, Any]:
    """Configuration for benchmark tests."""
    return {
        "models": ["fno", "unet", "pinn"],
        "problems": ["darcy", "navier_stokes", "burgers"],
        "batch_sizes": [1, 4, 8],
        "resolutions": [32, 64],
        "max_runtime": 60.0,  # Maximum seconds per benchmark
        "tolerance": {
            "runtime": 0.2,  # 20% variance allowed
            "accuracy": 1e-4,  # Numerical tolerance
        },
    }


@pytest.fixture  
def reference_results_dir() -> Path:
    """Directory containing reference results for regression tests."""
    return Path(__file__).parent / "regression" / "fixtures"


@pytest.fixture
def test_data_root() -> Path:
    """Root directory for test data."""
    return Path(__file__).parent / "data"


class TestMetrics:
    """Helper class for test metrics and assertions."""
    
    @staticmethod
    def assert_tensor_close(
        actual: torch.Tensor,
        expected: torch.Tensor, 
        rtol: float = 1e-5,
        atol: float = 1e-8
    ) -> None:
        """Assert tensors are close within tolerance."""
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    
    @staticmethod
    def assert_performance_regression(
        current_time: float,
        reference_time: float,
        tolerance: float = 0.2
    ) -> None:
        """Assert no significant performance regression."""
        slowdown = (current_time - reference_time) / reference_time
        assert slowdown <= tolerance, (
            f"Performance regression detected: {slowdown:.1%} slower than reference"
        )


@pytest.fixture
def test_metrics() -> TestMetrics:
    """Provide test metrics helper."""
    return TestMetrics()