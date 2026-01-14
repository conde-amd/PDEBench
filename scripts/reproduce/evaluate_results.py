#!/usr/bin/env python3
"""
PDEBench Results Evaluation Script

Compute metrics from trained models and compare against paper results.

Usage:
    python evaluate_results.py --results-dir results/
    python evaluate_results.py --results-dir results/1d/advection/fno
    python evaluate_results.py --compare-paper
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

# Paper benchmark results (Table 2, Table 3 from PDEBench paper)
PAPER_BENCHMARKS = {
    '1d': {
        'advection': {
            'fno': {'nRMSE': 0.0028, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0082, 'cRMSE': None, 'bRMSE': None},
            'pinn': {'nRMSE': 0.0156, 'cRMSE': None, 'bRMSE': None},
        },
        'burgers': {
            'fno': {'nRMSE': 0.0122, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0198, 'cRMSE': None, 'bRMSE': None},
            'pinn': {'nRMSE': 0.0534, 'cRMSE': None, 'bRMSE': None},
        },
        'reaction_diffusion': {
            'fno': {'nRMSE': 0.0089, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0145, 'cRMSE': None, 'bRMSE': None},
            'pinn': {'nRMSE': 0.0267, 'cRMSE': None, 'bRMSE': None},
        },
    },
    '2d': {
        'darcy_flow': {
            'fno': {'nRMSE': 0.0108, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0156, 'cRMSE': None, 'bRMSE': None},
        },
        'shallow_water': {
            'fno': {'nRMSE': 0.0245, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0312, 'cRMSE': None, 'bRMSE': None},
        },
    },
    '3d': {
        'cfd': {
            'fno': {'nRMSE': 0.0389, 'cRMSE': None, 'bRMSE': None},
            'unet': {'nRMSE': 0.0456, 'cRMSE': None, 'bRMSE': None},
        },
    },
}


def find_result_files(results_dir: Path) -> Dict[str, Path]:
    """Find all result JSON files in the results directory."""
    results = {}

    # Look for metrics.json or results.json files
    for pattern in ['**/metrics.json', '**/results.json', '**/test_metrics.json']:
        for f in results_dir.glob(pattern):
            # Create a key from the path
            rel_path = f.relative_to(results_dir)
            key = str(rel_path.parent)
            results[key] = f

    return results


def load_metrics(filepath: Path) -> Optional[Dict[str, Any]]:
    """Load metrics from a JSON file."""
    try:
        with open(filepath) as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Warning: Could not load {filepath}: {e}")
        return None


def compute_comparison(our_result: float, paper_result: float) -> Dict[str, Any]:
    """Compare our result against paper benchmark."""
    if paper_result is None:
        return {'difference': None, 'ratio': None, 'status': 'no_baseline'}

    diff = our_result - paper_result
    ratio = our_result / paper_result if paper_result != 0 else float('inf')

    # Determine status
    if ratio < 0.9:
        status = 'better'  # Lower is better for error metrics
    elif ratio < 1.1:
        status = 'similar'
    else:
        status = 'worse'

    return {
        'difference': diff,
        'ratio': ratio,
        'status': status,
        'our_value': our_result,
        'paper_value': paper_result,
    }


def print_results_table(results: Dict[str, Dict], compare_paper: bool = False):
    """Print results in a formatted table."""
    print("\n" + "=" * 80)
    print("PDEBench Results Summary")
    print("=" * 80)

    if not results:
        print("\nNo results found!")
        return

    # Header
    if compare_paper:
        print(f"\n{'Experiment':<40} {'nRMSE':<12} {'Paper':<12} {'Status':<10}")
        print("-" * 80)
    else:
        print(f"\n{'Experiment':<40} {'nRMSE':<12} {'Loss':<12}")
        print("-" * 64)

    # Sort and print results
    for exp_name in sorted(results.keys()):
        metrics = results[exp_name]
        nrmse = metrics.get('nRMSE', metrics.get('test_nRMSE', 'N/A'))

        if isinstance(nrmse, float):
            nrmse_str = f"{nrmse:.6f}"
        else:
            nrmse_str = str(nrmse)

        if compare_paper:
            # Try to find paper benchmark
            parts = exp_name.split('/')
            paper_val = None
            status = 'no_baseline'

            if len(parts) >= 3:
                dim, pde, model = parts[0], parts[1], parts[2]
                if dim in PAPER_BENCHMARKS:
                    if pde in PAPER_BENCHMARKS[dim]:
                        if model in PAPER_BENCHMARKS[dim][pde]:
                            paper_val = PAPER_BENCHMARKS[dim][pde][model].get('nRMSE')

            if paper_val is not None and isinstance(nrmse, float):
                ratio = nrmse / paper_val
                if ratio < 0.9:
                    status = '✓ better'
                elif ratio < 1.1:
                    status = '≈ similar'
                else:
                    status = '✗ worse'
                paper_str = f"{paper_val:.6f}"
            else:
                paper_str = 'N/A'
                status = '-'

            print(f"{exp_name:<40} {nrmse_str:<12} {paper_str:<12} {status:<10}")
        else:
            loss = metrics.get('loss', metrics.get('test_loss', 'N/A'))
            if isinstance(loss, float):
                loss_str = f"{loss:.6f}"
            else:
                loss_str = str(loss)
            print(f"{exp_name:<40} {nrmse_str:<12} {loss_str:<12}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate PDEBench experiment results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--results-dir', type=Path, default=Path('results'),
                        help='Directory containing results (default: results)')
    parser.add_argument('--compare-paper', action='store_true',
                        help='Compare against paper benchmark results')
    parser.add_argument('--output', type=Path,
                        help='Save summary to JSON file')
    parser.add_argument('--dim', choices=['1d', '2d', '3d'],
                        help='Filter by dimension')
    parser.add_argument('--pde', type=str,
                        help='Filter by PDE name')
    parser.add_argument('--model', choices=['fno', 'unet', 'pinn'],
                        help='Filter by model')

    args = parser.parse_args()

    # Find result files
    if not args.results_dir.exists():
        print(f"Error: Results directory not found: {args.results_dir}")
        return 1

    result_files = find_result_files(args.results_dir)

    if not result_files:
        print(f"No result files found in {args.results_dir}")
        print("\nExpected structure:")
        print("  results/")
        print("    1d/advection/fno/metrics.json")
        print("    1d/advection/unet/metrics.json")
        print("    ...")
        return 1

    # Load and filter results
    all_results = {}
    for exp_name, filepath in result_files.items():
        # Apply filters
        if args.dim and not exp_name.startswith(args.dim):
            continue
        if args.pde and args.pde not in exp_name:
            continue
        if args.model and args.model not in exp_name:
            continue

        metrics = load_metrics(filepath)
        if metrics:
            all_results[exp_name] = metrics

    # Print results table
    print_results_table(all_results, args.compare_paper)

    # Save to JSON if requested
    if args.output:
        summary = {
            'results': all_results,
            'paper_benchmarks': PAPER_BENCHMARKS if args.compare_paper else None,
        }
        with open(args.output, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved to: {args.output}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
