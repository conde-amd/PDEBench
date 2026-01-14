"""
Metrics Utilities

Functions for computing evaluation metrics, loading results,
and comparing against paper benchmarks.
"""

import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np


def compute_relative_l2_error(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute relative L2 error between predictions and targets.

    Args:
        pred: Predicted values
        target: Ground truth values

    Returns:
        float: Relative L2 error
    """
    diff = pred - target
    l2_diff = np.sqrt(np.sum(diff ** 2))
    l2_target = np.sqrt(np.sum(target ** 2))

    if l2_target < 1e-10:
        return float('inf')

    return l2_diff / l2_target


def compute_mse(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute Mean Squared Error.

    Args:
        pred: Predicted values
        target: Ground truth values

    Returns:
        float: MSE
    """
    return np.mean((pred - target) ** 2)


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute Mean Absolute Error.

    Args:
        pred: Predicted values
        target: Ground truth values

    Returns:
        float: MAE
    """
    return np.mean(np.abs(pred - target))


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """
    Compute all standard metrics.

    Args:
        pred: Predicted values
        target: Ground truth values

    Returns:
        Dict with metric names and values
    """
    return {
        'relative_l2': compute_relative_l2_error(pred, target),
        'mse': compute_mse(pred, target),
        'mae': compute_mae(pred, target),
        'rmse': np.sqrt(compute_mse(pred, target)),
    }


def load_results(results_path: Path) -> Dict[str, Any]:
    """
    Load results from a pickle or JSON file.

    Args:
        results_path: Path to results file

    Returns:
        Dict containing results
    """
    results_path = Path(results_path)

    if results_path.suffix == '.pickle' or results_path.suffix == '.pkl':
        with open(results_path, 'rb') as f:
            return pickle.load(f)
    elif results_path.suffix == '.json':
        with open(results_path, 'r') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported file format: {results_path.suffix}")


def save_metrics(metrics: Dict[str, Any], output_path: Path):
    """
    Save metrics to a JSON file.

    Args:
        metrics: Dict of metrics
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)


def aggregate_metrics(
    metrics_list: List[Dict[str, float]],
    keys: Optional[List[str]] = None
) -> Dict[str, Tuple[float, float]]:
    """
    Aggregate metrics across multiple runs (mean and std).

    Args:
        metrics_list: List of metric dicts
        keys: Specific keys to aggregate (None = all)

    Returns:
        Dict mapping metric names to (mean, std) tuples
    """
    if not metrics_list:
        return {}

    if keys is None:
        keys = list(metrics_list[0].keys())

    aggregated = {}
    for key in keys:
        values = [m[key] for m in metrics_list if key in m]
        if values:
            aggregated[key] = (np.mean(values), np.std(values))

    return aggregated


def format_metrics_table(
    results: Dict[str, Dict[str, float]],
    metric_key: str = 'relative_l2',
    format_str: str = '{:.4f}'
) -> str:
    """
    Format results as a markdown table.

    Args:
        results: Dict mapping experiment names to metric dicts
        metric_key: Which metric to display
        format_str: Format string for values

    Returns:
        str: Markdown table
    """
    lines = []
    lines.append(f"| Experiment | {metric_key} |")
    lines.append("|------------|------------|")

    for name, metrics in sorted(results.items()):
        value = metrics.get(metric_key, float('nan'))
        lines.append(f"| {name} | {format_str.format(value)} |")

    return '\n'.join(lines)


def compare_with_paper(
    our_results: Dict[str, float],
    paper_results: Dict[str, float],
    tolerance: float = 0.1
) -> Dict[str, Dict[str, Any]]:
    """
    Compare our results with published paper results.

    Args:
        our_results: Our computed metrics
        paper_results: Published paper metrics
        tolerance: Relative tolerance for "matching" (default 10%)

    Returns:
        Dict with comparison info for each metric
    """
    comparison = {}

    for key in our_results:
        if key in paper_results:
            our_val = our_results[key]
            paper_val = paper_results[key]

            if paper_val != 0:
                rel_diff = abs(our_val - paper_val) / abs(paper_val)
            else:
                rel_diff = float('inf') if our_val != 0 else 0

            comparison[key] = {
                'ours': our_val,
                'paper': paper_val,
                'relative_diff': rel_diff,
                'matches': rel_diff <= tolerance,
            }

    return comparison


# Paper benchmark results (from PDEBench paper Table 2)
PAPER_BENCHMARKS = {
    '1D_Advection': {
        'FNO': {
            'beta0.1': {'relative_l2': 0.0037},
            'beta0.4': {'relative_l2': 0.0067},
            'beta1.0': {'relative_l2': 0.0109},
            'beta4.0': {'relative_l2': 0.0285},
        },
        'Unet': {
            'beta0.1': {'relative_l2': 0.0019},
            'beta0.4': {'relative_l2': 0.0037},
            'beta1.0': {'relative_l2': 0.0058},
            'beta4.0': {'relative_l2': 0.0146},
        },
    },
    '1D_Burgers': {
        'FNO': {
            'Nu0.001': {'relative_l2': 0.0401},
            'Nu0.01': {'relative_l2': 0.0207},
            'Nu0.1': {'relative_l2': 0.0089},
            'Nu1.0': {'relative_l2': 0.0049},
        },
        'Unet': {
            'Nu0.001': {'relative_l2': 0.0293},
            'Nu0.01': {'relative_l2': 0.0148},
            'Nu0.1': {'relative_l2': 0.0061},
            'Nu1.0': {'relative_l2': 0.0030},
        },
    },
    '1D_ReacDiff': {
        'FNO': {
            'Nu0.5_Rho1.0': {'relative_l2': 0.0127},
            'Nu0.5_Rho10.0': {'relative_l2': 0.0284},
            'Nu2.0_Rho1.0': {'relative_l2': 0.0089},
            'Nu2.0_Rho10.0': {'relative_l2': 0.0196},
        },
        'Unet': {
            'Nu0.5_Rho1.0': {'relative_l2': 0.0084},
            'Nu0.5_Rho10.0': {'relative_l2': 0.0203},
            'Nu2.0_Rho1.0': {'relative_l2': 0.0058},
            'Nu2.0_Rho10.0': {'relative_l2': 0.0141},
        },
    },
}


def get_paper_benchmark(pde: str, model: str, param: str) -> Optional[Dict[str, float]]:
    """
    Get paper benchmark for a specific experiment.

    Args:
        pde: PDE name (e.g., '1D_Advection')
        model: Model name (e.g., 'FNO')
        param: Parameter string (e.g., 'beta0.4')

    Returns:
        Dict of metrics or None if not found
    """
    if pde in PAPER_BENCHMARKS:
        if model in PAPER_BENCHMARKS[pde]:
            if param in PAPER_BENCHMARKS[pde][model]:
                return PAPER_BENCHMARKS[pde][model][param]
    return None


if __name__ == '__main__':
    # Test: Print paper benchmarks
    print("Paper Benchmarks:")
    print("=" * 60)

    for pde, models in PAPER_BENCHMARKS.items():
        print(f"\n{pde}:")
        for model, params in models.items():
            print(f"  {model}:")
            for param, metrics in params.items():
                print(f"    {param}: {metrics}")
