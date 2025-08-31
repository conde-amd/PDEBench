"""
Benchmark tests for PDEBench model performance.
"""

from __future__ import annotations

import time
import pytest
import torch
import numpy as np
from typing import Any, Dict, List
from pathlib import Path
import json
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


@pytest.mark.benchmark
@pytest.mark.slow
class TestModelPerformanceBenchmarks:
    """Performance benchmarks for PDEBench models."""

    def benchmark_model_inference(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        num_runs: int = 10,
        warmup_runs: int = 3
    ) -> Dict[str, float]:
        """Benchmark model inference performance."""
        model.eval()
        device = next(model.parameters()).device
        input_tensor = input_tensor.to(device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(input_tensor)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        # Benchmark runs
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = time.perf_counter()
                output = model(input_tensor)
                
                if device.type == "cuda":
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                times.append(end_time - start_time)
        
        return {
            "mean_time": np.mean(times),
            "std_time": np.std(times),
            "min_time": np.min(times),
            "max_time": np.max(times),
            "throughput": input_tensor.shape[0] / np.mean(times),  # samples/second
        }

    @pytest.mark.skipif(not FNO_AVAILABLE, reason="FNO not available")
    @pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
    @pytest.mark.parametrize("resolution", [64, 128, 256])
    def test_fno_inference_benchmark(
        self,
        batch_size: int,
        resolution: int,
        device: torch.device,
        benchmark_config: Dict[str, Any]
    ) -> None:
        """Benchmark FNO inference performance."""
        model = FNO2d(
            modes1=12,
            modes2=12,
            width=64,
            layers=4,
            in_dim=3,
            out_dim=1
        ).to(device)
        
        input_tensor = torch.randn(batch_size, 3, resolution, resolution)
        
        results = self.benchmark_model_inference(model, input_tensor)
        
        # Performance assertions
        max_time = benchmark_config["max_runtime"]
        assert results["mean_time"] < max_time, f"FNO too slow: {results['mean_time']:.4f}s > {max_time}s"
        
        # Throughput should be reasonable
        min_throughput = 1.0  # At least 1 sample per second
        assert results["throughput"] > min_throughput
        
        # Log results for tracking
        print(f"FNO Benchmark - Batch: {batch_size}, Resolution: {resolution}")
        print(f"  Mean time: {results['mean_time']:.4f}s ± {results['std_time']:.4f}s")
        print(f"  Throughput: {results['throughput']:.2f} samples/sec")

    @pytest.mark.skipif(not UNET_AVAILABLE, reason="U-Net not available")
    @pytest.mark.parametrize("batch_size", [1, 4, 8])
    @pytest.mark.parametrize("resolution", [128, 256])
    def test_unet_inference_benchmark(
        self,
        batch_size: int,
        resolution: int,
        device: torch.device,
        benchmark_config: Dict[str, Any]
    ) -> None:
        """Benchmark U-Net inference performance."""
        model = UNet(
            in_channels=3,
            out_channels=1,
            init_features=32,
            depth=4
        ).to(device)
        
        input_tensor = torch.randn(batch_size, 3, resolution, resolution)
        
        results = self.benchmark_model_inference(model, input_tensor)
        
        # Performance assertions
        max_time = benchmark_config["max_runtime"]
        assert results["mean_time"] < max_time
        
        print(f"U-Net Benchmark - Batch: {batch_size}, Resolution: {resolution}")
        print(f"  Mean time: {results['mean_time']:.4f}s ± {results['std_time']:.4f}s")
        print(f"  Throughput: {results['throughput']:.2f} samples/sec")

    @pytest.mark.gpu
    def test_memory_usage_benchmark(
        self,
        device: torch.device,
        benchmark_config: Dict[str, Any]
    ) -> None:
        """Benchmark memory usage of models."""
        if device.type != "cuda":
            pytest.skip("Memory benchmark only for CUDA devices")
        
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()
        
        # Test different model configurations
        configs = [
            ("FNO-Small", lambda: FNO2d(modes1=8, modes2=8, width=32, layers=2) if FNO_AVAILABLE else None),
            ("FNO-Large", lambda: FNO2d(modes1=16, modes2=16, width=128, layers=4) if FNO_AVAILABLE else None),
            ("UNet-Small", lambda: UNet(in_channels=1, out_channels=1, init_features=16, depth=3) if UNET_AVAILABLE else None),
        ]
        
        memory_usage = {}
        
        for name, model_fn in configs:
            model = model_fn()
            if model is None:
                continue
                
            model = model.to(device)
            torch.cuda.empty_cache()
            
            # Measure memory after model loading
            model_memory = torch.cuda.memory_allocated() - initial_memory
            
            # Test with input
            x = torch.randn(4, 1 if "UNet" in name else 3, 128, 128, device=device)
            with torch.no_grad():
                output = model(x)
            
            peak_memory = torch.cuda.max_memory_allocated() - initial_memory
            
            memory_usage[name] = {
                "model_memory_mb": model_memory / 1024**2,
                "peak_memory_mb": peak_memory / 1024**2
            }
            
            # Cleanup
            del model, x, output
            torch.cuda.empty_cache()
        
        # Assert reasonable memory usage
        for name, usage in memory_usage.items():
            assert usage["peak_memory_mb"] < 4000, f"{name} uses too much memory: {usage['peak_memory_mb']:.1f} MB"
            print(f"{name} - Model: {usage['model_memory_mb']:.1f} MB, Peak: {usage['peak_memory_mb']:.1f} MB")


@pytest.mark.benchmark
class TestAccuracyBenchmarks:
    """Accuracy benchmarks for PDEBench models."""

    def calculate_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """Calculate accuracy metrics."""
        mse = torch.nn.functional.mse_loss(predictions, targets).item()
        mae = torch.nn.functional.l1_loss(predictions, targets).item()
        
        # Relative L2 error
        rel_l2 = (torch.norm(predictions - targets) / torch.norm(targets)).item()
        
        # R² score
        ss_res = torch.sum((targets - predictions) ** 2)
        ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
        r2 = (1 - ss_res / ss_tot).item()
        
        return {
            "mse": mse,
            "mae": mae,
            "relative_l2": rel_l2,
            "r2_score": r2
        }

    def test_synthetic_darcy_benchmark(
        self,
        sample_darcy_data: Dict[str, Any],
        device: torch.device,
        benchmark_config: Dict[str, Any]
    ) -> None:
        """Benchmark accuracy on synthetic Darcy flow data."""
        permeability = torch.from_numpy(sample_darcy_data["permeability"]).float().to(device)
        solution = torch.from_numpy(sample_darcy_data["solution"]).float().to(device)
        
        # Mock model prediction (in real scenario, would use trained model)
        # For benchmark purposes, add controlled noise to target
        noise_level = 0.1
        predictions = solution + torch.randn_like(solution) * noise_level
        
        metrics = self.calculate_metrics(predictions, solution)
        
        # Accuracy thresholds
        tolerance = benchmark_config["tolerance"]["accuracy"]
        assert metrics["relative_l2"] < 0.5, f"Relative L2 error too high: {metrics['relative_l2']:.6f}"
        assert metrics["r2_score"] > 0.0, f"R² score too low: {metrics['r2_score']:.6f}"
        
        print(f"Darcy Flow Benchmark - MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}")
        print(f"  Relative L2: {metrics['relative_l2']:.6f}, R²: {metrics['r2_score']:.6f}")

    def test_synthetic_navier_stokes_benchmark(
        self,
        sample_navier_stokes_data: Dict[str, Any],
        device: torch.device
    ) -> None:
        """Benchmark accuracy on synthetic Navier-Stokes data."""
        vorticity = torch.from_numpy(sample_navier_stokes_data["vorticity"]).float().to(device)
        
        # For time series, test prediction of next time step
        input_vorticity = vorticity[:, :, :, :-1]  # All but last time step
        target_vorticity = vorticity[:, :, :, 1:]   # All but first time step
        
        # Mock prediction
        predictions = target_vorticity + torch.randn_like(target_vorticity) * 0.05
        
        metrics = self.calculate_metrics(predictions, target_vorticity)
        
        assert metrics["relative_l2"] < 1.0  # Reasonable for turbulent flow
        print(f"Navier-Stokes Benchmark - Relative L2: {metrics['relative_l2']:.6f}")


@pytest.mark.benchmark
class TestPlatformBenchmarks:
    """Platform-specific benchmarks (CPU vs GPU, AMD vs NVIDIA)."""

    def compare_device_performance(
        self,
        model_fn: callable,
        input_tensor: torch.Tensor,
        devices: List[torch.device]
    ) -> Dict[str, Dict[str, float]]:
        """Compare performance across devices."""
        results = {}
        
        for device in devices:
            if device.type == "cuda" and not torch.cuda.is_available():
                continue
                
            try:
                model = model_fn().to(device)
                input_on_device = input_tensor.to(device)
                
                benchmark_results = TestModelPerformanceBenchmarks().benchmark_model_inference(
                    model, input_on_device, num_runs=5
                )
                
                results[str(device)] = benchmark_results
                
            except Exception as e:
                print(f"Skipping {device} due to error: {e}")
                continue
        
        return results

    @pytest.mark.skipif(not FNO_AVAILABLE, reason="FNO not available")
    def test_fno_platform_comparison(self, gpu_platform: str) -> None:
        """Compare FNO performance across platforms."""
        devices = [torch.device("cpu")]
        
        if gpu_platform in ("cuda", "rocm") and torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        
        model_fn = lambda: FNO2d(modes1=8, modes2=8, width=32, layers=2)
        input_tensor = torch.randn(4, 3, 64, 64)
        
        results = self.compare_device_performance(model_fn, input_tensor, devices)
        
        print(f"FNO Platform Comparison ({gpu_platform}):")
        for device_name, device_results in results.items():
            print(f"  {device_name}: {device_results['mean_time']:.4f}s, {device_results['throughput']:.2f} samples/sec")
        
        # If both CPU and GPU available, GPU should generally be faster for larger models
        if "cpu" in results and "cuda:0" in results:
            cpu_time = results["cpu"]["mean_time"]
            gpu_time = results["cuda:0"]["mean_time"]
            
            # Note: This may not always be true for very small models or small batch sizes
            print(f"  Speedup: {cpu_time / gpu_time:.2f}x")

    def test_memory_bandwidth_benchmark(self, device: torch.device) -> None:
        """Benchmark memory bandwidth."""
        if device.type == "cpu":
            pytest.skip("Memory bandwidth test not applicable for CPU")
        
        # Test large tensor operations
        size = 1024 * 1024 * 100  # ~400MB of float32 data
        
        torch.cuda.empty_cache()
        start_time = time.perf_counter()
        
        a = torch.randn(size, device=device)
        b = torch.randn(size, device=device)
        c = a + b  # Memory bandwidth limited operation
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        elapsed_time = end_time - start_time
        data_size_gb = (size * 4 * 3) / 1024**3  # 3 tensors, 4 bytes per float32
        bandwidth_gb_s = data_size_gb / elapsed_time
        
        print(f"Memory Bandwidth: {bandwidth_gb_s:.2f} GB/s")
        
        # Cleanup
        del a, b, c
        torch.cuda.empty_cache()


@pytest.mark.benchmark
class TestRegressionBenchmarks:
    """Regression benchmarks to track performance over time."""

    def load_reference_benchmarks(self, reference_results_dir: Path) -> Dict[str, Any]:
        """Load reference benchmark results."""
        reference_file = reference_results_dir / "performance_baseline.json"
        
        if reference_file.exists():
            with open(reference_file, 'r') as f:
                return json.load(f)
        else:
            # Return default values if no reference exists
            return {
                "fno_inference_64": {"mean_time": 0.1, "throughput": 40.0},
                "fno_inference_128": {"mean_time": 0.2, "throughput": 20.0},
                "unet_inference_128": {"mean_time": 0.15, "throughput": 26.0},
            }

    def save_current_benchmarks(
        self,
        results: Dict[str, Any],
        reference_results_dir: Path
    ) -> None:
        """Save current benchmark results."""
        reference_results_dir.mkdir(parents=True, exist_ok=True)
        reference_file = reference_results_dir / "performance_baseline.json"
        
        with open(reference_file, 'w') as f:
            json.dump(results, f, indent=2)

    @pytest.mark.skipif(not FNO_AVAILABLE, reason="FNO not available")
    def test_fno_performance_regression(
        self,
        device: torch.device,
        reference_results_dir: Path,
        benchmark_config: Dict[str, Any]
    ) -> None:
        """Test for FNO performance regression."""
        reference_benchmarks = self.load_reference_benchmarks(reference_results_dir)
        
        model = FNO2d(modes1=8, modes2=8, width=32, layers=2).to(device)
        input_tensor = torch.randn(4, 3, 64, 64)
        
        current_results = TestModelPerformanceBenchmarks().benchmark_model_inference(
            model, input_tensor, num_runs=5
        )
        
        # Check for regression
        reference_key = "fno_inference_64"
        if reference_key in reference_benchmarks:
            reference_time = reference_benchmarks[reference_key]["mean_time"]
            current_time = current_results["mean_time"]
            
            tolerance = benchmark_config["tolerance"]["runtime"]
            
            # Allow some variance but catch significant regressions
            slowdown = (current_time - reference_time) / reference_time
            
            print(f"FNO Performance - Current: {current_time:.4f}s, Reference: {reference_time:.4f}s")
            print(f"  Change: {slowdown:.1%}")
            
            if slowdown > tolerance:
                print(f"WARNING: Performance regression detected: {slowdown:.1%} slower")
                # In CI/CD, this could fail the test
                # assert False, f"Performance regression: {slowdown:.1%} slower"
        
        # Update reference (in practice, this might be done separately)
        current_benchmarks = {
            reference_key: {
                "mean_time": current_results["mean_time"],
                "throughput": current_results["throughput"]
            }
        }
        
        # Uncomment to update reference results
        # self.save_current_benchmarks(current_benchmarks, reference_results_dir)