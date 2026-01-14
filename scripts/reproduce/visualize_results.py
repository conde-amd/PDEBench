#!/usr/bin/env python3
"""
PDEBench Results Visualization Script

Generate plots comparing model performance across experiments.

Usage:
    python visualize_results.py --results-dir results/
    python visualize_results.py --results-dir results/ --output-dir plots/
    python visualize_results.py --compare-paper
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Install with: pip install matplotlib")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Paper benchmark results
PAPER_BENCHMARKS = {
    '1d': {
        'advection': {'fno': 0.0028, 'unet': 0.0082, 'pinn': 0.0156},
        'burgers': {'fno': 0.0122, 'unet': 0.0198, 'pinn': 0.0534},
        'reaction_diffusion': {'fno': 0.0089, 'unet': 0.0145, 'pinn': 0.0267},
    },
    '2d': {
        'darcy_flow': {'fno': 0.0108, 'unet': 0.0156},
        'shallow_water': {'fno': 0.0245, 'unet': 0.0312},
    },
    '3d': {
        'cfd': {'fno': 0.0389, 'unet': 0.0456},
    },
}


def find_result_files(results_dir: Path) -> Dict[str, Path]:
    """Find all result JSON files."""
    results = {}
    for pattern in ['**/metrics.json', '**/results.json', '**/test_metrics.json']:
        for f in results_dir.glob(pattern):
            rel_path = f.relative_to(results_dir)
            key = str(rel_path.parent)
            results[key] = f
    return results


def load_metrics(filepath: Path) -> Optional[Dict]:
    """Load metrics from JSON."""
    try:
        with open(filepath) as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None


def parse_experiment_name(name: str) -> Dict[str, str]:
    """Parse experiment name into components."""
    parts = name.split('/')
    result = {'dim': None, 'pde': None, 'model': None}
    if len(parts) >= 1:
        result['dim'] = parts[0]
    if len(parts) >= 2:
        result['pde'] = parts[1]
    if len(parts) >= 3:
        result['model'] = parts[2]
    return result


def plot_model_comparison(results: Dict[str, Dict], output_dir: Path,
                          compare_paper: bool = False):
    """Create bar chart comparing models across PDEs."""
    if not HAS_MATPLOTLIB:
        print("Skipping plot: matplotlib not available")
        return

    # Organize data by dimension
    for dim in ['1d', '2d', '3d']:
        dim_results = {k: v for k, v in results.items() if k.startswith(dim)}
        if not dim_results:
            continue

        # Get unique PDEs and models
        pdes = set()
        models = set()
        data = {}

        for exp_name, metrics in dim_results.items():
            parsed = parse_experiment_name(exp_name)
            if parsed['pde'] and parsed['model']:
                pdes.add(parsed['pde'])
                models.add(parsed['model'])

                nrmse = metrics.get('nRMSE', metrics.get('test_nRMSE'))
                if nrmse is not None:
                    data[(parsed['pde'], parsed['model'])] = nrmse

        if not data:
            continue

        pdes = sorted(pdes)
        models = sorted(models)

        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(pdes))
        width = 0.25
        colors = {'fno': '#2ecc71', 'unet': '#3498db', 'pinn': '#e74c3c'}

        for i, model in enumerate(models):
            values = [data.get((pde, model), 0) for pde in pdes]
            offset = (i - len(models)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=model.upper(),
                         color=colors.get(model, '#95a5a6'))

            # Add paper comparison if requested
            if compare_paper and dim in PAPER_BENCHMARKS:
                for j, pde in enumerate(pdes):
                    if pde in PAPER_BENCHMARKS[dim]:
                        paper_val = PAPER_BENCHMARKS[dim][pde].get(model)
                        if paper_val is not None:
                            ax.hlines(paper_val, x[j] + offset - width/2,
                                     x[j] + offset + width/2,
                                     colors='red', linestyles='dashed',
                                     linewidth=2)

        ax.set_xlabel('PDE Problem')
        ax.set_ylabel('nRMSE')
        ax.set_title(f'{dim.upper()} Model Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace('_', ' ').title() for p in pdes])
        ax.legend()
        ax.set_ylim(bottom=0)

        if compare_paper:
            # Add legend entry for paper baseline
            paper_line = mpatches.Patch(color='red', label='Paper baseline',
                                        linestyle='dashed')
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles + [paper_line], labels + ['Paper baseline'])

        plt.tight_layout()

        # Save
        output_file = output_dir / f'{dim}_comparison.png'
        plt.savefig(output_file, dpi=150)
        print(f"Saved: {output_file}")
        plt.close()


def plot_training_curves(results_dir: Path, output_dir: Path):
    """Plot training loss curves if available."""
    if not HAS_MATPLOTLIB:
        return

    # Look for training history files
    for history_file in results_dir.glob('**/training_history.json'):
        try:
            with open(history_file) as f:
                history = json.load(f)
        except:
            continue

        if 'loss' not in history:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = range(1, len(history['loss']) + 1)
        ax.plot(epochs, history['loss'], label='Training Loss')

        if 'val_loss' in history:
            ax.plot(epochs, history['val_loss'], label='Validation Loss')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Curve')
        ax.legend()
        ax.set_yscale('log')

        rel_path = history_file.relative_to(results_dir).parent
        output_file = output_dir / f'{str(rel_path).replace("/", "_")}_training.png'
        plt.savefig(output_file, dpi=150)
        print(f"Saved: {output_file}")
        plt.close()


def create_summary_table(results: Dict[str, Dict], output_dir: Path,
                         compare_paper: bool = False):
    """Create a text summary table."""
    lines = []
    lines.append("=" * 80)
    lines.append("PDEBench Results Summary")
    lines.append("=" * 80)

    if compare_paper:
        lines.append(f"\n{'Experiment':<40} {'nRMSE':<12} {'Paper':<12} {'Ratio':<10}")
    else:
        lines.append(f"\n{'Experiment':<40} {'nRMSE':<12}")
    lines.append("-" * 80)

    for exp_name in sorted(results.keys()):
        metrics = results[exp_name]
        nrmse = metrics.get('nRMSE', metrics.get('test_nRMSE', 'N/A'))

        if isinstance(nrmse, float):
            nrmse_str = f"{nrmse:.6f}"
        else:
            nrmse_str = str(nrmse)

        if compare_paper:
            parsed = parse_experiment_name(exp_name)
            paper_val = None
            if parsed['dim'] in PAPER_BENCHMARKS:
                if parsed['pde'] in PAPER_BENCHMARKS[parsed['dim']]:
                    paper_val = PAPER_BENCHMARKS[parsed['dim']][parsed['pde']].get(parsed['model'])

            if paper_val is not None and isinstance(nrmse, float):
                ratio = f"{nrmse / paper_val:.2f}x"
                paper_str = f"{paper_val:.6f}"
            else:
                ratio = "-"
                paper_str = "N/A"

            lines.append(f"{exp_name:<40} {nrmse_str:<12} {paper_str:<12} {ratio:<10}")
        else:
            lines.append(f"{exp_name:<40} {nrmse_str:<12}")

    lines.append("=" * 80)

    summary_text = "\n".join(lines)

    # Save to file
    output_file = output_dir / "summary.txt"
    with open(output_file, 'w') as f:
        f.write(summary_text)
    print(f"Saved: {output_file}")

    # Also print
    print(summary_text)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize PDEBench results',
    )

    parser.add_argument('--results-dir', type=Path, default=Path('results'),
                        help='Results directory')
    parser.add_argument('--output-dir', type=Path, default=Path('plots'),
                        help='Output directory for plots')
    parser.add_argument('--compare-paper', action='store_true',
                        help='Compare against paper benchmarks')
    parser.add_argument('--training-curves', action='store_true',
                        help='Plot training curves if available')

    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"Error: Results directory not found: {args.results_dir}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    result_files = find_result_files(args.results_dir)

    if not result_files:
        print(f"No results found in {args.results_dir}")
        return 1

    results = {}
    for exp_name, filepath in result_files.items():
        metrics = load_metrics(filepath)
        if metrics:
            results[exp_name] = metrics

    # Generate outputs
    create_summary_table(results, args.output_dir, args.compare_paper)

    if HAS_MATPLOTLIB:
        plot_model_comparison(results, args.output_dir, args.compare_paper)

        if args.training_curves:
            plot_training_curves(args.results_dir, args.output_dir)

    print(f"\nAll outputs saved to: {args.output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
