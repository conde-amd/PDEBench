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

### Using AMD ROCm (Default)
```bash
# Open in VS Code with Dev Containers extension
# Select: .devcontainer/amd-rocm/devcontainer.json
```

### Using NVIDIA CUDA
```bash
# Open in VS Code with Dev Containers extension  
# Select: .devcontainer/nvidia-cuda/devcontainer.json
```

### Local Installation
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
│   ├── nvidia-cuda/           # NVIDIA CUDA development environment
│   └── devcontainer.json      # Platform selection guide
├── pyro/                      # Pyro probabilistic programming
├── scripts/                   # Build and utility scripts
├── requirements.txt           # ROCm dependencies
├── modified_pyproject.toml    # Project configuration with GPU support
└── CLAUDE.md                  # Development configuration
```

## Dependencies

Core scientific computing stack:
- **PyTorch/JAX** with GPU acceleration (ROCm or CUDA)
- **NumPy, SciPy, Matplotlib** for numerical computing
- **DeepXDE** for physics-informed neural networks
- **Hydra** for configuration management
- **H5PY, Pandas** for data handling

## Benchmark Execution

### Docker-based Benchmarking (Recommended)

Build the appropriate Docker image:
```bash
# For AMD ROCm
docker build -t pdebench-rocm .devcontainer/amd-rocm/

# For NVIDIA CUDA  
docker build -t pdebench-cuda .devcontainer/nvidia-cuda/
```

Configure and run benchmarks:
```bash
# Set basic configuration
export PDEBENCH_DATADIR=/data/pdebench
export PDEBENCH_LOGDIR=/data/pdebench/results
export PDEBENCH_MODEL=fno
export PDEBENCH_PROBLEM=darcy
export GPU_PLATFORM=rocm  # or "cuda"

# Run single experiment
./run_with_docker.sh

# Run multiple experiments
export NEXP=5
./run_with_docker.sh
```

### Available Models and Problems

**Models:**
- `fno` - Fourier Neural Operator
- `unet` - U-Net architecture
- `pinn` - Physics-Informed Neural Networks
- `forward` - General forward problem solver
- `inverse` - General inverse problem solver

**Problems:**
- `darcy` - Darcy Flow
- `navier_stokes` - Navier-Stokes equations
- `burgers` - Burgers equation
- `shallow_water` - Shallow water equations
- `wave` - Wave equation
- `heat` - Heat transfer

### Configuration Examples

View all configuration options:
```bash
./scripts/config_examples.sh
```

## Getting Started

1. **Choose your GPU platform** (AMD ROCm or NVIDIA CUDA)
2. **Build the Docker image** for your platform
3. **Configure environment variables** for your benchmark
4. **Run benchmarks** using `./run_with_docker.sh`
5. **View results** in the specified log directory

## Links

- **Original PDEBench**: https://github.com/pdebench/PDEBench
- **Paper**: https://arxiv.org/abs/2210.07182
- **Datasets**: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986
- **Pre-trained Models**: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2987