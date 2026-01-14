"""
GPU Platform Detection Utilities

Automatically detects whether ROCm (AMD) or CUDA (NVIDIA) is available,
and provides appropriate environment variable names.
"""

import subprocess
import os
from typing import Tuple, Optional


def detect_gpu_platform() -> str:
    """
    Detect the GPU platform (ROCm or CUDA).

    Returns:
        str: 'rocm', 'cuda', or 'cpu'
    """
    # Check for ROCm first
    if _check_rocm():
        return 'rocm'

    # Check for CUDA
    if _check_cuda():
        return 'cuda'

    return 'cpu'


def _check_rocm() -> bool:
    """Check if ROCm is available."""
    # Check for rocm-smi
    try:
        result = subprocess.run(
            ['rocm-smi', '--showid'],
            capture_output=True,
            timeout=5
        )
        if result.returncode == 0:
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check for HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES
    if os.environ.get('HIP_VISIBLE_DEVICES') or os.environ.get('ROCR_VISIBLE_DEVICES'):
        return True

    # Check for /opt/rocm
    if os.path.exists('/opt/rocm'):
        return True

    return False


def _check_cuda() -> bool:
    """Check if CUDA is available."""
    # Check for nvidia-smi
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True,
            timeout=5
        )
        if result.returncode == 0:
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check for CUDA_VISIBLE_DEVICES
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        return True

    return False


def get_device_env_var(platform: Optional[str] = None) -> str:
    """
    Get the appropriate environment variable name for GPU device selection.

    Args:
        platform: GPU platform ('rocm', 'cuda', or None for auto-detect)

    Returns:
        str: Environment variable name (e.g., 'HIP_VISIBLE_DEVICES' or 'CUDA_VISIBLE_DEVICES')
    """
    if platform is None:
        platform = detect_gpu_platform()

    if platform == 'rocm':
        return 'HIP_VISIBLE_DEVICES'
    elif platform == 'cuda':
        return 'CUDA_VISIBLE_DEVICES'
    else:
        return 'CUDA_VISIBLE_DEVICES'  # Default fallback


def get_gpu_count(platform: Optional[str] = None) -> int:
    """
    Get the number of available GPUs.

    Args:
        platform: GPU platform ('rocm', 'cuda', or None for auto-detect)

    Returns:
        int: Number of available GPUs
    """
    if platform is None:
        platform = detect_gpu_platform()

    if platform == 'rocm':
        try:
            result = subprocess.run(
                ['rocm-smi', '--showid'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                # Count GPU lines
                lines = [l for l in result.stdout.strip().split('\n') if l.strip() and 'GPU' in l]
                return len(lines)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    elif platform == 'cuda':
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                lines = [l for l in result.stdout.strip().split('\n') if l.strip()]
                return len(lines)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return 0


def get_gpu_info() -> dict:
    """
    Get detailed GPU information.

    Returns:
        dict: GPU information including platform, count, and device names
    """
    platform = detect_gpu_platform()
    gpu_count = get_gpu_count(platform)

    info = {
        'platform': platform,
        'count': gpu_count,
        'devices': [],
        'env_var': get_device_env_var(platform),
    }

    if platform == 'rocm':
        try:
            result = subprocess.run(
                ['rocm-smi', '--showproductname'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split('\n'):
                    if 'Card series' in line or 'GPU' in line:
                        info['devices'].append(line.strip())
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    elif platform == 'cuda':
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                info['devices'] = [l.strip() for l in result.stdout.strip().split('\n') if l.strip()]
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return info


if __name__ == '__main__':
    # Test GPU detection
    info = get_gpu_info()
    print(f"GPU Platform: {info['platform']}")
    print(f"GPU Count: {info['count']}")
    print(f"Environment Variable: {info['env_var']}")
    print(f"Devices: {info['devices']}")
