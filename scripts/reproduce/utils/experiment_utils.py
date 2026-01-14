"""
Experiment Utilities

Functions for running PDEBench training experiments,
managing output directories, and handling configurations.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

from .gpu_utils import detect_gpu_platform, get_device_env_var


# Base paths
SCRIPT_DIR = Path(__file__).parent.parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PDEBENCH_ROOT = PROJECT_ROOT / 'external' / 'pdebench'
MODELS_DIR = PDEBENCH_ROOT / 'pdebench' / 'models'
DEFAULT_RESULTS_DIR = PROJECT_ROOT / 'results'
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data'


def get_pdebench_path() -> Path:
    """Get the path to the PDEBench installation."""
    return PDEBENCH_ROOT


def get_train_script() -> Path:
    """Get the path to the training script."""
    return MODELS_DIR / 'train_models_forward.py'


def run_training(
    config_name: str,
    filename: str,
    model_name: str,
    data_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    gpu_id: int = 0,
    extra_args: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
    if_training: bool = True,
) -> subprocess.CompletedProcess:
    """
    Run a PDEBench training experiment.

    Args:
        config_name: Hydra config name (e.g., 'config_Adv')
        filename: Dataset filename
        model_name: Model name ('FNO', 'Unet', 'PINN')
        data_dir: Data directory path
        results_dir: Results output directory
        gpu_id: GPU device ID to use
        extra_args: Additional Hydra arguments
        dry_run: If True, only print command without executing
        if_training: If True, run training; if False, run inference only

    Returns:
        subprocess.CompletedProcess result
    """
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    if results_dir is None:
        results_dir = DEFAULT_RESULTS_DIR

    # Detect GPU platform and set environment
    platform = detect_gpu_platform()
    env_var = get_device_env_var(platform)

    # Build command
    train_script = get_train_script()

    cmd = [
        sys.executable,
        str(train_script),
        f'+args={config_name}',
        f'++args.filename={filename}',
        f'++args.model_name={model_name}',
        f'++args.if_training={str(if_training)}',
    ]

    # Add extra arguments
    if extra_args:
        for key, value in extra_args.items():
            if isinstance(value, bool):
                value = str(value)
            elif isinstance(value, list):
                value = str(value)
            cmd.append(f'++args.{key}={value}')

    # Set up environment
    env = os.environ.copy()
    env[env_var] = str(gpu_id)

    # Add PDEBench to Python path
    pythonpath = env.get('PYTHONPATH', '')
    pdebench_path = str(PDEBENCH_ROOT)
    if pdebench_path not in pythonpath:
        env['PYTHONPATH'] = f"{pdebench_path}:{pythonpath}" if pythonpath else pdebench_path

    # Working directory should be the models directory for Hydra config resolution
    cwd = MODELS_DIR

    if dry_run:
        print(f"Would run: {' '.join(cmd)}")
        print(f"  Working dir: {cwd}")
        print(f"  {env_var}={gpu_id}")
        return subprocess.CompletedProcess(cmd, 0)

    print(f"Running: {model_name} on {filename}")
    print(f"  Config: {config_name}")
    print(f"  GPU: {env_var}={gpu_id} ({platform})")
    print(f"  Command: {' '.join(cmd)}")
    print("-" * 60)

    # Run training
    result = subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        capture_output=False,  # Stream output to terminal
    )

    return result


def create_experiment_dir(
    results_dir: Path,
    dimension: str,
    pde_name: str,
    model_name: str,
    dataset_name: str,
) -> Path:
    """
    Create a structured experiment output directory.

    Args:
        results_dir: Base results directory
        dimension: '1D', '2D', or '3D'
        pde_name: Name of the PDE
        model_name: Name of the model
        dataset_name: Name of the dataset file

    Returns:
        Path to the experiment directory
    """
    # Extract parameter info from dataset name
    # e.g., '1D_Advection_Sols_beta0.4.hdf5' -> 'beta0.4'
    param = dataset_name.replace('.hdf5', '').replace('.h5', '')
    param = param.split('_')[-1] if '_' in param else param

    exp_dir = results_dir / dimension / pde_name / model_name / param
    exp_dir.mkdir(parents=True, exist_ok=True)

    return exp_dir


def save_experiment_config(exp_dir: Path, config: Dict[str, Any]):
    """Save experiment configuration to JSON."""
    config_path = exp_dir / 'config.json'
    config['timestamp'] = datetime.now().isoformat()

    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, default=str)


def load_experiment_config(exp_dir: Path) -> Dict[str, Any]:
    """Load experiment configuration from JSON."""
    config_path = exp_dir / 'config.json'
    if config_path.exists():
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def get_available_configs() -> List[str]:
    """Get list of available Hydra config files."""
    config_dir = MODELS_DIR / 'config' / 'args'
    configs = []

    if config_dir.exists():
        for f in config_dir.glob('config_*.yaml'):
            configs.append(f.stem)

    return sorted(configs)


def run_all_models_on_dataset(
    config_name: str,
    filename: str,
    models: List[str] = None,
    gpu_id: int = 0,
    **kwargs
) -> Dict[str, subprocess.CompletedProcess]:
    """
    Run all specified models on a single dataset.

    Args:
        config_name: Hydra config name
        filename: Dataset filename
        models: List of model names (default: ['FNO', 'Unet'])
        gpu_id: GPU device ID
        **kwargs: Additional arguments passed to run_training

    Returns:
        Dict mapping model names to their results
    """
    if models is None:
        models = ['FNO', 'Unet']

    results = {}
    for model in models:
        print(f"\n{'='*60}")
        print(f"Training {model} on {filename}")
        print(f"{'='*60}\n")

        results[model] = run_training(
            config_name=config_name,
            filename=filename,
            model_name=model,
            gpu_id=gpu_id,
            **kwargs
        )

    return results


if __name__ == '__main__':
    # Test: List available configs
    print("Available configs:")
    for config in get_available_configs():
        print(f"  - {config}")

    print(f"\nPDEBench path: {get_pdebench_path()}")
    print(f"Train script: {get_train_script()}")
