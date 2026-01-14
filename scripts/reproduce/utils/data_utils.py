"""
Data Download Utilities

Functions for downloading PDEBench datasets from DaRUS repository,
with resume capability, MD5 verification, and progress reporting.
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Callable
import csv


# Base paths
SCRIPT_DIR = Path(__file__).parent.parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PDEBENCH_ROOT = PROJECT_ROOT / 'external' / 'pdebench'
DATA_URLS_CSV = PDEBENCH_ROOT / 'pdebench' / 'data_download' / 'pdebench_data_urls.csv'

# Default data directory
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data'


def get_dataset_info() -> Dict[str, List[Dict]]:
    """
    Load dataset information from pdebench_data_urls.csv.

    Returns:
        Dict mapping PDE names to list of dataset info dicts
    """
    datasets = {}

    if not DATA_URLS_CSV.exists():
        raise FileNotFoundError(f"Dataset URLs file not found: {DATA_URLS_CSV}")

    with open(DATA_URLS_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pde = row['PDE']
            if pde not in datasets:
                datasets[pde] = []
            datasets[pde].append({
                'filename': row['Filename'],
                'url': row['URL'],
                'path': row['Path'],
                'md5': row.get('MD5', ''),
            })

    return datasets


def get_pde_datasets(pde_name: str) -> List[Dict]:
    """
    Get datasets for a specific PDE.

    Args:
        pde_name: Name of the PDE (e.g., 'Advection', 'Burgers')

    Returns:
        List of dataset info dicts
    """
    all_datasets = get_dataset_info()

    # Try exact match first
    if pde_name in all_datasets:
        return all_datasets[pde_name]

    # Try case-insensitive match
    for key in all_datasets:
        if key.lower() == pde_name.lower():
            return all_datasets[key]

    # Try partial match
    for key in all_datasets:
        if pde_name.lower() in key.lower():
            return all_datasets[key]

    raise KeyError(f"PDE '{pde_name}' not found. Available: {list(all_datasets.keys())}")


def download_file(
    url: str,
    dest_path: Path,
    expected_md5: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    resume: bool = True
) -> bool:
    """
    Download a file with resume capability and optional MD5 verification.

    Args:
        url: URL to download from
        dest_path: Destination file path
        expected_md5: Expected MD5 hash for verification
        progress_callback: Callback function(downloaded_bytes, total_bytes)
        resume: Whether to resume partial downloads

    Returns:
        bool: True if download successful and verified
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Check for existing complete file
    if dest_path.exists() and expected_md5:
        if verify_md5(dest_path, expected_md5):
            print(f"  File already exists and verified: {dest_path.name}")
            return True

    # Handle resume
    start_byte = 0
    mode = 'wb'
    if resume and dest_path.exists():
        start_byte = dest_path.stat().st_size
        mode = 'ab'
        print(f"  Resuming download from byte {start_byte}")

    # Create request with range header for resume
    request = urllib.request.Request(url)
    if start_byte > 0:
        request.add_header('Range', f'bytes={start_byte}-')

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            # Get total size
            if start_byte > 0:
                # For resumed downloads, content-range header has total size
                content_range = response.headers.get('Content-Range', '')
                if '/' in content_range:
                    total_size = int(content_range.split('/')[-1])
                else:
                    total_size = start_byte + int(response.headers.get('Content-Length', 0))
            else:
                total_size = int(response.headers.get('Content-Length', 0))

            downloaded = start_byte
            block_size = 8192

            with open(dest_path, mode) as f:
                while True:
                    buffer = response.read(block_size)
                    if not buffer:
                        break
                    f.write(buffer)
                    downloaded += len(buffer)

                    if progress_callback:
                        progress_callback(downloaded, total_size)
                    else:
                        # Default progress bar
                        _print_progress(downloaded, total_size, dest_path.name)

        print()  # New line after progress

        # Verify MD5
        if expected_md5:
            if verify_md5(dest_path, expected_md5):
                print(f"  MD5 verified: {dest_path.name}")
                return True
            else:
                print(f"  MD5 verification failed: {dest_path.name}")
                return False

        return True

    except Exception as e:
        print(f"\n  Download error: {e}")
        return False


def verify_md5(file_path: Path, expected_md5: str) -> bool:
    """
    Verify MD5 hash of a file.

    Args:
        file_path: Path to the file
        expected_md5: Expected MD5 hash

    Returns:
        bool: True if hash matches
    """
    if not expected_md5:
        return True

    md5_hash = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            md5_hash.update(chunk)

    return md5_hash.hexdigest() == expected_md5


def _print_progress(downloaded: int, total: int, filename: str):
    """Print download progress bar."""
    if total > 0:
        percent = downloaded * 100 / total
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total / (1024 * 1024)
        bar_len = 40
        filled = int(bar_len * downloaded / total)
        bar = '=' * filled + '-' * (bar_len - filled)
        print(f"\r  [{bar}] {percent:.1f}% ({downloaded_mb:.1f}/{total_mb:.1f} MB) - {filename}", end='')
    else:
        downloaded_mb = downloaded / (1024 * 1024)
        print(f"\r  Downloaded: {downloaded_mb:.1f} MB - {filename}", end='')


def download_pde_datasets(
    pde_name: str,
    data_dir: Optional[Path] = None,
    filenames: Optional[List[str]] = None
) -> List[Path]:
    """
    Download datasets for a specific PDE.

    Args:
        pde_name: Name of the PDE
        data_dir: Base directory for data storage
        filenames: Specific filenames to download (None = all)

    Returns:
        List of downloaded file paths
    """
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    data_dir = Path(data_dir)
    datasets = get_pde_datasets(pde_name)

    downloaded = []
    for ds in datasets:
        if filenames and ds['filename'] not in filenames:
            continue

        dest_path = data_dir / ds['path'] / ds['filename']
        print(f"Downloading {ds['filename']}...")

        if download_file(ds['url'], dest_path, ds['md5']):
            downloaded.append(dest_path)
        else:
            print(f"  Failed to download {ds['filename']}")

    return downloaded


def list_available_datasets():
    """Print all available datasets."""
    datasets = get_dataset_info()

    print("\nAvailable PDEBench Datasets:")
    print("=" * 60)

    for pde, files in sorted(datasets.items()):
        print(f"\n{pde}:")
        for f in files:
            print(f"  - {f['filename']}")

    print("\n" + "=" * 60)


if __name__ == '__main__':
    list_available_datasets()
