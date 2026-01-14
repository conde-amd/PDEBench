#!/usr/bin/env python3
"""
PDEBench Experiment Runner Script

Run all or specific PDEBench experiments to reproduce paper results.

Usage:
    python run_all.py --all                         # Run everything
    python run_all.py --dim 1d                      # Run all 1D experiments
    python run_all.py --pde advection --model FNO   # Run FNO on Advection
    python run_all.py --quick-test                  # Quick smoke test (10 epochs)
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


# Map of dimension/pde to run scripts
RUN_SCRIPTS = {
    '1d': {
        'all': SCRIPT_DIR / '1d' / 'run_all_1d.sh',
        'advection': {
            'all': SCRIPT_DIR / '1d' / 'advection' / 'run_all.sh',
            'fno': SCRIPT_DIR / '1d' / 'advection' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '1d' / 'advection' / 'run_unet.sh',
            'pinn': SCRIPT_DIR / '1d' / 'advection' / 'run_pinn.sh',
        },
        'burgers': {
            'all': SCRIPT_DIR / '1d' / 'burgers' / 'run_all.sh',
            'fno': SCRIPT_DIR / '1d' / 'burgers' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '1d' / 'burgers' / 'run_unet.sh',
            'pinn': SCRIPT_DIR / '1d' / 'burgers' / 'run_pinn.sh',
        },
        'reaction_diffusion': {
            'all': SCRIPT_DIR / '1d' / 'reaction_diffusion' / 'run_all.sh',
            'fno': SCRIPT_DIR / '1d' / 'reaction_diffusion' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '1d' / 'reaction_diffusion' / 'run_unet.sh',
            'pinn': SCRIPT_DIR / '1d' / 'reaction_diffusion' / 'run_pinn.sh',
        },
        'cfd': {
            'all': SCRIPT_DIR / '1d' / 'cfd' / 'run_all.sh',
            'fno': SCRIPT_DIR / '1d' / 'cfd' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '1d' / 'cfd' / 'run_unet.sh',
        },
        'diffusion_sorption': {
            'all': SCRIPT_DIR / '1d' / 'diffusion_sorption' / 'run_all.sh',
            'fno': SCRIPT_DIR / '1d' / 'diffusion_sorption' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '1d' / 'diffusion_sorption' / 'run_unet.sh',
        },
    },
    '2d': {
        'all': SCRIPT_DIR / '2d' / 'run_all_2d.sh',
        'darcy_flow': {
            'all': SCRIPT_DIR / '2d' / 'darcy_flow' / 'run_all.sh',
            'fno': SCRIPT_DIR / '2d' / 'darcy_flow' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '2d' / 'darcy_flow' / 'run_unet.sh',
        },
        'shallow_water': {
            'all': SCRIPT_DIR / '2d' / 'shallow_water' / 'run_all.sh',
            'fno': SCRIPT_DIR / '2d' / 'shallow_water' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '2d' / 'shallow_water' / 'run_unet.sh',
            'pinn': SCRIPT_DIR / '2d' / 'shallow_water' / 'run_pinn.sh',
        },
    },
    '3d': {
        'all': SCRIPT_DIR / '3d' / 'run_all_3d.sh',
        'cfd': {
            'all': SCRIPT_DIR / '3d' / 'cfd' / 'run_all.sh',
            'fno': SCRIPT_DIR / '3d' / 'cfd' / 'run_fno.sh',
            'unet': SCRIPT_DIR / '3d' / 'cfd' / 'run_unet.sh',
        },
    },
}


def list_available():
    """List all available experiments."""
    print("\nAvailable experiments:")
    print("=" * 60)

    for dim, pdes in RUN_SCRIPTS.items():
        print(f"\n{dim.upper()}:")
        for pde, scripts in pdes.items():
            if pde == 'all':
                continue
            if isinstance(scripts, dict):
                models = [m for m in scripts.keys() if m != 'all']
                print(f"  {pde}: {', '.join(models)}")
            else:
                print(f"  {pde}")

    print("\n" + "=" * 60)
    print("\nUsage examples:")
    print("  python run_all.py --all                       # Run everything")
    print("  python run_all.py --dim 1d                    # Run all 1D")
    print("  python run_all.py --pde advection             # Run all models on Advection")
    print("  python run_all.py --pde advection --model fno # Run FNO on Advection")
    print("  python run_all.py --quick-test                # Smoke test (10 epochs)")
    print()


def run_script(script_path: Path, env: dict = None) -> bool:
    """Run a script with optional environment variables."""
    if not script_path.exists():
        print(f"Warning: Script not found: {script_path}")
        return False

    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    print(f"\nRunning: {script_path}")
    print("-" * 60)

    result = subprocess.run(
        ['bash', str(script_path)],
        cwd=script_path.parent,
        env=run_env
    )

    return result.returncode == 0


def run_dimension(dim: str, env: dict = None) -> bool:
    """Run all experiments for a dimension."""
    if dim not in RUN_SCRIPTS:
        print(f"Error: Unknown dimension '{dim}'")
        return False

    script = RUN_SCRIPTS[dim].get('all')
    if isinstance(script, Path) and script.exists():
        return run_script(script, env)

    return False


def run_pde(pde: str, model: str = None, env: dict = None) -> bool:
    """Run experiments for a specific PDE."""
    pde = pde.lower().replace('-', '_')
    model = model.lower() if model else 'all'

    # Search for the PDE in all dimensions
    for dim, pdes in RUN_SCRIPTS.items():
        if pde in pdes:
            scripts = pdes[pde]
            if isinstance(scripts, dict):
                if model in scripts:
                    script = scripts[model]
                    if script.exists():
                        return run_script(script, env)
                    else:
                        print(f"Warning: Script not found: {script}")
                else:
                    print(f"Error: Model '{model}' not available for {pde}")
                    print(f"Available: {list(scripts.keys())}")
            return False

    print(f"Error: Unknown PDE '{pde}'")
    return False


def run_all(env: dict = None) -> bool:
    """Run all experiments."""
    success = True
    for dim in ['1d', '2d', '3d']:
        print(f"\n{'='*60}")
        print(f"Running {dim.upper()} experiments...")
        print(f"{'='*60}")

        if not run_dimension(dim, env):
            # Dimension script may not exist, try individual PDEs
            if dim in RUN_SCRIPTS:
                for pde, scripts in RUN_SCRIPTS[dim].items():
                    if pde != 'all' and isinstance(scripts, dict):
                        all_script = scripts.get('all')
                        if all_script and all_script.exists():
                            if not run_script(all_script, env):
                                success = False

    return success


def main():
    parser = argparse.ArgumentParser(
        description='Run PDEBench experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --all                        Run all experiments
  %(prog)s --dim 1d                     Run all 1D experiments
  %(prog)s --pde advection              Run all models on Advection
  %(prog)s --pde advection --model fno  Run FNO on Advection
  %(prog)s --quick-test                 Quick smoke test (10 epochs)
  %(prog)s --list                       List available experiments
        """
    )

    parser.add_argument('--all', action='store_true',
                        help='Run all experiments')
    parser.add_argument('--dim', nargs='+', choices=['1d', '2d', '3d'],
                        help='Run all experiments for specified dimensions')
    parser.add_argument('--pde', nargs='+',
                        help='Run experiments for specific PDEs')
    parser.add_argument('--model', choices=['fno', 'unet', 'pinn', 'all'],
                        default='all', help='Model to run (default: all)')
    parser.add_argument('--list', action='store_true',
                        help='List available experiments')

    # Environment overrides
    parser.add_argument('--epochs', type=int,
                        help='Override number of epochs')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID (default: 0)')
    parser.add_argument('--quick-test', action='store_true',
                        help='Quick smoke test (10 epochs)')
    parser.add_argument('--data-dir', type=Path,
                        help='Data directory')
    parser.add_argument('--results-dir', type=Path,
                        help='Results directory')

    args = parser.parse_args()

    # Build environment
    env = {'GPU_ID': str(args.gpu)}

    if args.quick_test:
        env['EPOCHS'] = '10'
    elif args.epochs:
        env['EPOCHS'] = str(args.epochs)

    if args.data_dir:
        env['DATA_DIR'] = str(args.data_dir.resolve())
    if args.results_dir:
        env['RESULTS_DIR'] = str(args.results_dir.resolve())

    if args.list:
        list_available()
        return 0

    if args.all:
        success = run_all(env)
        return 0 if success else 1

    if args.dim:
        success = True
        for dim in args.dim:
            if not run_dimension(dim, env):
                success = False
        return 0 if success else 1

    if args.pde:
        success = True
        for pde in args.pde:
            if not run_pde(pde, args.model, env):
                success = False
        return 0 if success else 1

    # No arguments - show help
    parser.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
