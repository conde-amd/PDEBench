#!/usr/bin/env python3
"""
PDEBench Dataset Download Script

Download all or specific PDEBench datasets from the DaRUS repository.

Usage:
    python download_all.py --all                    # Download everything
    python download_all.py --dim 1d                 # Download all 1D datasets
    python download_all.py --pde advection burgers  # Download specific PDEs
    python download_all.py --list                   # List available datasets
"""

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


# Map of dimension/pde to download scripts
DOWNLOAD_SCRIPTS = {
    '1d': {
        'all': SCRIPT_DIR / '1d' / 'download_all_1d.sh',
        'advection': SCRIPT_DIR / '1d' / 'advection' / 'download_data.sh',
        'burgers': SCRIPT_DIR / '1d' / 'burgers' / 'download_data.sh',
        'reaction_diffusion': SCRIPT_DIR / '1d' / 'reaction_diffusion' / 'download_data.sh',
        'cfd': SCRIPT_DIR / '1d' / 'cfd' / 'download_data.sh',
        'diffusion_sorption': SCRIPT_DIR / '1d' / 'diffusion_sorption' / 'download_data.sh',
    },
    '2d': {
        'all': SCRIPT_DIR / '2d' / 'download_all_2d.sh',
        'darcy_flow': SCRIPT_DIR / '2d' / 'darcy_flow' / 'download_data.sh',
        'shallow_water': SCRIPT_DIR / '2d' / 'shallow_water' / 'download_data.sh',
        'reaction_diffusion': SCRIPT_DIR / '2d' / 'reaction_diffusion' / 'download_data.sh',
        'cfd': SCRIPT_DIR / '2d' / 'cfd' / 'download_data.sh',
    },
    '3d': {
        'all': SCRIPT_DIR / '3d' / 'download_all_3d.sh',
        'cfd': SCRIPT_DIR / '3d' / 'cfd' / 'download_data.sh',
    },
}


def list_available():
    """List all available datasets."""
    print("\nAvailable datasets:")
    print("=" * 60)

    for dim, pdes in DOWNLOAD_SCRIPTS.items():
        print(f"\n{dim.upper()}:")
        for pde, script in pdes.items():
            if pde != 'all':
                status = "✓" if script.exists() else "✗"
                print(f"  [{status}] {pde}")

    print("\n" + "=" * 60)
    print("\nUsage examples:")
    print("  python download_all.py --all              # Download everything")
    print("  python download_all.py --dim 1d           # Download all 1D")
    print("  python download_all.py --pde advection    # Download Advection only")
    print()


def run_download_script(script_path: Path) -> bool:
    """Run a download script."""
    if not script_path.exists():
        print(f"Warning: Script not found: {script_path}")
        return False

    print(f"Running: {script_path}")
    result = subprocess.run(['bash', str(script_path)], cwd=script_path.parent)
    return result.returncode == 0


def download_dimension(dim: str) -> bool:
    """Download all datasets for a dimension."""
    if dim not in DOWNLOAD_SCRIPTS:
        print(f"Error: Unknown dimension '{dim}'")
        return False

    script = DOWNLOAD_SCRIPTS[dim].get('all')
    if script and script.exists():
        return run_download_script(script)
    else:
        # Fall back to running individual scripts
        success = True
        for pde, script in DOWNLOAD_SCRIPTS[dim].items():
            if pde != 'all' and script.exists():
                if not run_download_script(script):
                    success = False
        return success


def download_pde(pde: str) -> bool:
    """Download a specific PDE's datasets."""
    pde = pde.lower().replace('-', '_')

    # Search for the PDE in all dimensions
    for dim, pdes in DOWNLOAD_SCRIPTS.items():
        if pde in pdes:
            script = pdes[pde]
            if script.exists():
                return run_download_script(script)
            else:
                print(f"Warning: Script not found for {pde} in {dim}")

    print(f"Error: Unknown PDE '{pde}'")
    return False


def download_all() -> bool:
    """Download all datasets."""
    success = True
    for dim in ['1d', '2d', '3d']:
        print(f"\n{'='*60}")
        print(f"Downloading {dim.upper()} datasets...")
        print(f"{'='*60}\n")
        if not download_dimension(dim):
            success = False
    return success


def main():
    parser = argparse.ArgumentParser(
        description='Download PDEBench datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --all                    Download all datasets
  %(prog)s --dim 1d                 Download all 1D datasets
  %(prog)s --dim 1d 2d              Download all 1D and 2D datasets
  %(prog)s --pde advection          Download Advection dataset
  %(prog)s --pde advection burgers  Download Advection and Burgers
  %(prog)s --list                   List available datasets
        """
    )

    parser.add_argument('--all', action='store_true',
                        help='Download all datasets')
    parser.add_argument('--dim', nargs='+', choices=['1d', '2d', '3d'],
                        help='Download all datasets for specified dimensions')
    parser.add_argument('--pde', nargs='+',
                        help='Download specific PDE datasets')
    parser.add_argument('--list', action='store_true',
                        help='List available datasets')
    parser.add_argument('--data-dir', type=Path,
                        help='Data directory (default: PROJECT_ROOT/data)')

    args = parser.parse_args()

    # Set data directory environment variable if specified
    if args.data_dir:
        import os
        os.environ['DATA_DIR'] = str(args.data_dir.resolve())

    if args.list:
        list_available()
        return 0

    if args.all:
        success = download_all()
        return 0 if success else 1

    if args.dim:
        success = True
        for dim in args.dim:
            if not download_dimension(dim):
                success = False
        return 0 if success else 1

    if args.pde:
        success = True
        for pde in args.pde:
            if not download_pde(pde):
                success = False
        return 0 if success else 1

    # No arguments - show help
    parser.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
