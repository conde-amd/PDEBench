# Use NVIDIA CUDA runtime image
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables for locale
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=America/New_York

# Install locale packages and configure
RUN apt-get update && apt-get install -y locales && \
    locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

# Update and install necessary packages
RUN apt-get update && \
    apt-get install -y wget curl gnupg2 ca-certificates build-essential git perl \
    clang-format clang-tidy nvtop glances htop tmux \
    ninja-build vim gfortran libfftw3-dev libhwloc-dev libevent-dev && \
    rm -rf /var/lib/apt/lists/*

# Update cmake to latest version
WORKDIR /tmp/cmake
RUN wget https://github.com/Kitware/CMake/releases/download/v3.27.6/cmake-3.27.6-linux-x86_64.sh && \
    chmod +x cmake-3.27.6-linux-x86_64.sh && \
    ./cmake-3.27.6-linux-x86_64.sh --skip-license --prefix=/usr/local

# Install Miniconda
WORKDIR /tmp
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    bash Miniconda3-latest-Linux-x86_64.sh -b -p /opt/miniconda && \
    rm Miniconda3-latest-Linux-x86_64.sh && \
    /opt/miniconda/bin/conda init && \
    echo "source /opt/miniconda/etc/profile.d/conda.sh" >> ~/.bashrc

ENV PATH="/opt/miniconda/bin:$PATH"

# Create the 'base_main' environment with Python 3.10 for CUDA compatibility
RUN conda create -y -n base_main python=3.10 && \
    echo "conda activate base_main" >> ~/.bashrc && \
    /opt/miniconda/envs/base_main/bin/pip3 install ninja

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="$CUDA_HOME/bin:$PATH"
ENV LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

WORKDIR /workspace