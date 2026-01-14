# PDEBench ROCm Development Container
# Base: Official ROCm PyTorch image with pre-installed PyTorch + ROCm 7.1 support
FROM rocm/pytorch:rocm7.1_ubuntu24.04_py3.12_pytorch_release_2.9.1

# Environment setup
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# Set deepxde to use PyTorch backend (DDEBACKEND is the correct env var name)
ENV DDEBACKEND=pytorch

# System packages for PDEBench and development
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    vim \
    htop \
    tmux \
    libhdf5-dev \
    libhdf5-serial-dev \
    hdf5-tools \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install PDEBench dependencies
# Note: torch and torchvision are pre-installed in the base image
RUN pip install --no-cache-dir \
    scipy \
    "numpy<2" \
    matplotlib \
    h5py \
    pandas \
    python-dotenv \
    hydra-core \
    omegaconf \
    "deepxde~=1.1.3" \
    pyro-ppl \
    tqdm \
    tensorboard \
    einops

# Development tools
RUN pip install --no-cache-dir \
    pytest \
    ruff \
    ipython \
    jupyter

# Set working directory
WORKDIR /workspace

# Verify PyTorch + ROCm installation
RUN python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'ROCm available: {torch.cuda.is_available()}'); print(f'Device count: {torch.cuda.device_count()}')" || echo "GPU verification will complete at runtime"

# Default command
CMD ["/bin/bash"]
