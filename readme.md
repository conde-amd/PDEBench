# PDEBench: AMD GPU Development Environment

A specialized development environment for [PDEBench](https://www.simtech.uni-stuttgart.de/communication/SimTech-Best-Paper-Award-2023-Benchmark-for-ML-for-scientific-simulations-00001/), an extensive benchmark for scientific machine learning focused on partial differential equations (PDEs).

## About PDEBench

PDEBench is a comprehensive benchmark suite for scientific machine learning that provides:

- **11 different PDE problems** including fluid dynamics, heat transfer, and wave propagation
- **Ready-to-use datasets** with various initial/boundary conditions and PDE parameters  
- **Baseline ML models** like Fourier Neural Operators (FNO), U-Net, and PINNs
- **Forward and inverse problems** for realistic scientific computing scenarios
- **Extensible framework** for the SciML community

This project is based on the NeurIPS 2022 paper: [PDEBench: An Extensive Benchmark for Scientific Machine Learning](https://arxiv.org/abs/2210.07182)

## GPU Platform Support

This repository provides dual GPU platform support for maximum compatibility:

### AMD ROCm Development
- **Container**: `.devcontainer/amd-rocm/`
- **Features**: AMD ROCm 6.2.4, AMD Flang compiler, hipFFT, rocBLAS
- **Libraries**: PyTorch+ROCm, JAX+ROCm, scientific computing stack
- **Hardware**: AMD GPUs with ROCm support

### NVIDIA CUDA Development  
- **Container**: `.devcontainer/nvidia-cuda/`
- **Features**: CUDA 12.1 runtime, development tools
- **Libraries**: PyTorch+CUDA, JAX+CUDA, scientific computing stack
- **Hardware**: NVIDIA GPUs with CUDA support

## Quick Start

### Option 1: CLI Build & Run (Recommended)

Build the container image and launch it from the command line:

```bash
# Build the Docker image (saves to containers/ as a tar)
.devcontainer/amd-rocm/build.sh

# Launch the container interactively
.devcontainer/amd-rocm/spinup.sh
```

The `build.sh` script will:
- Build the Docker image from `.devcontainer/amd-rocm/Dockerfile`
- Save the image as a compressed tar in `containers/` for portability
- On subsequent runs, load from tar instead of rebuilding (use `--override` to force rebuild)

The `spinup.sh` script will:
- Auto-load the image from tar if not already in Docker
- Clean up any previous container with the same name
- Mount the project root to `/workspace` inside the container
- Pass through AMD GPU devices (`/dev/kfd`, `/dev/dri`)
- Set `--shm-size 16G` to avoid PyTorch DataLoader shared memory errors

Once inside the container, apply upstream patches and run training:

```bash
# Apply patches for upstream PDEBench bugs
bash /workspace/patches/apply-patches.sh

# Download data for a specific problem
bash /workspace/scripts/reproduce/1d/advection/download_data.sh

# Run training (e.g., FNO on 1D Advection, 2 epochs for smoke test)
EPOCHS=2 bash /workspace/scripts/reproduce/1d/advection/run_fno.sh
```

### Option 2: VS Code Dev Containers

```bash
# Open in VS Code with Dev Containers extension
# Select: .devcontainer/amd-rocm/devcontainer.json   (AMD ROCm)
# Or:     .devcontainer/nvidia-cuda/devcontainer.json (NVIDIA CUDA)
```

### Option 3: Local Installation

```bash
# Install with ROCm support
pip install -e . --extra-index-url https://download.pytorch.org/whl/rocm6.2.4

# Or install with CUDA support
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu121
```

## Project Structure

```
├── external/pdebench/          # PDEBench submodule
├── .devcontainer/
│   ├── amd-rocm/              # AMD ROCm development environment
│   │   ├── Dockerfile         #   Container image definition
│   │   ├── devcontainer.json  #   VS Code Dev Container config
│   │   ├── build.sh           #   CLI: build image and save to tar
│   │   └── spinup.sh          #   CLI: launch container interactively
│   ├── nvidia-cuda/           # NVIDIA CUDA development environment
│   └── devcontainer.json      # Platform selection guide
├── patches/                   # Upstream PDEBench bug fixes
│   ├── apply-patches.sh       #   Apply all patches to external/pdebench
│   ├── unet-device-fix.patch  #   U-Net path and dataset loader fixes
│   └── pinn-seed-fix.patch    #   PINN seed parameter fix
├── scripts/reproduce/         # Reproducibility training scripts
│   ├── 1d/                    #   1D problems (Advection, Burgers, CFD, etc.)
│   ├── 2d/                    #   2D problems (Darcy Flow, Shallow Water)
│   └── 3d/                    #   3D problems (CFD/Turbulence)
├── containers/                # Built Docker image tars (git-ignored)
├── data/                      # Downloaded datasets (git-ignored)
└── results/                   # Training results (git-ignored)
```

## Dependencies

Core scientific computing stack:
- **PyTorch/JAX** with GPU acceleration (ROCm or CUDA)
- **NumPy, SciPy, Matplotlib** for numerical computing
- **DeepXDE** for physics-informed neural networks
- **Hydra** for configuration management
- **H5PY, Pandas** for data handling

## Reproducibility Scripts

Each 1D problem has its own directory under `scripts/reproduce/1d/` with:
- `download_data.sh` — download datasets from DaRUS
- `run_fno.sh` — train Fourier Neural Operator
- `run_unet.sh` — train U-Net
- `run_pinn.sh` — train Physics-Informed Neural Network
- `run_all.sh` — run all models sequentially

### Running Training

From inside the container:

```bash
# Download data for a problem
bash scripts/reproduce/1d/burgers/download_data.sh

# Train a specific model (default 500 epochs)
bash scripts/reproduce/1d/burgers/run_fno.sh

# Quick smoke test (2 epochs)
EPOCHS=2 bash scripts/reproduce/1d/burgers/run_fno.sh

# Train all models for a problem
bash scripts/reproduce/1d/burgers/run_all.sh
```

### Available Problems and Models

| Problem | FNO | U-Net | PINN |
|---------|-----|-------|------|
| 1D Advection | x | x | x |
| 1D Burgers | x | x | x |
| 1D CFD (Compressible Navier-Stokes) | x | x | x |
| 1D Diffusion-Sorption | x | x | — |
| 1D Reaction-Diffusion | x | x | x |
| 2D Darcy Flow | x | x | — |
| 2D Shallow Water | x | x | x |
| 3D CFD | x | x | — |

### Upstream Patches

PDEBench has several bugs that must be patched before training. Apply them with:

```bash
bash patches/apply-patches.sh
```

Patches fix:
- **unet-device-fix**: U-Net path concatenation bug and missing `UNetDatasetMult` parameters
- **pinn-seed-fix**: Missing PINN seed parameter in config

## Links

- **Original PDEBench**: https://github.com/pdebench/PDEBench
- **Paper**: https://arxiv.org/abs/2210.07182
- **Datasets**: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986
- **Pre-trained Models**: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2987