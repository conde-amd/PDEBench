#!/bin/bash

# Set strict mode for better error handling
set -euo pipefail

# Find and export AMD Flang compiler
# export FC=$(which amdflang)  
export FC=$(which gfortran)
export CC=gcc
export FC=gfortran
# Set compiler flags to enable OpenMP and use the AMD Flang compiler
# export CFLAGS="-fopenmp -I/opt/rocm-6.3.1/include"

# Define linker flags to find libflang and libpgmath libraries
# export LDFLAGS="-L/opt/rocm-6.3.1/lib -L/opt/rocm-6.3.1/lib/flang -L/opt/rocm-6.3.1/lib/pgmath"

# Set LD_LIBRARY_PATH to include ROCm library paths
# export LD_LIBRARY_PATH="/opt/rocm-6.3.1/lib:/opt/rocm-6.3.1/lib/flang:/opt/rocm-6.3.1/lib/pgmath"

# Activate conda environment for PDEBench-ROCm
ENV_NAME="pdebench-rocm"
PYTHON_VERSION=3.10

if [ ! -z "$(conda info --base)" ]; then
  if [ ! -d "${CONDA_DEFAULT_ENV}" ] || [ ! -f "${CONDA_PREFIX_0}/etc/conda/info/envs.yaml" ]; then
    conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y
  fi
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${ENV_NAME}


echo "Installing torch, torchvision and torchaudio from ROCm index..."
pip3 install torch==1.13.1+rocm5.2 torchvision==0.14.1+rocm5.2 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/rocm5.2


# Install dependencies using pip and conda
pip3 install -r requirements.txt

# pip install numpy==1.20.0
# echo "Installing JAX with ROCm support..."
# pip install "jax[rocm]"

# Install deepxde, hydra-core, and h5py from conda-forge
# conda install -y deepxde hydra-core h5py -c conda-forge

# echo "Installing base dependencies..."
# pip install \
#   scipy \
#   numpy \
#   matplotlib \
#   h5py \
#   pandas \
#   python-dotenv \
#   hydra-core \
#   deepdde~=1.1.3 \
#   pyro-ppl \
#   tqdm

# echo "Installing optional modules..."
# pip install six
# pip install "clawpack@git+https://github.com/clawpack/clawpack.git"
# pip install dash
# pip install phiflow
# pip install imageio
# pip install einops

echo "All installations completed successfully."
