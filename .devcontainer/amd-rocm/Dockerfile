# Use Ubuntu 22.04 as the base image
FROM ubuntu:22.04

# Set environment variables for locale
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV DEBIAN_FRONTEND noninteractive
ENV TZ=America/New_York 


# Install locale packages and configure
RUN apt-get update && apt-get install -y locales && \
    locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
    
# Set the ROCm AFAR download URL as an environment variable
# https://github.com/amd/InfinityHub-CI/blob/main/fortran/README.md
# https://github.com/amd/InfinityHub-CI/blob/main/fortran/README.md#known-issues
# Build argument for ROCm AFAR version
ARG ROCM_AFAR_VERSION="6356-drop-4.1.0"
# ARG ROCM_AFAR_VERSION="6455-drop-4.3.0"
ARG ROCM_AFAR_VERSION="6711-drop-5.1.0"
# ENV ROCM_AFAR_URL=https://repo.radeon.com/rocm/misc/flang/
ENV ROCM_AFAR_URL="https://repo.radeon.com/rocm/misc/flang/rocm-afar-${ROCM_AFAR_VERSION}-ubuntu.tar.bz2"
ENV ROCM_AFAR_DIR="/opt/rocm-afar-${ROCM_AFAR_VERSION}"
ENV ROCM_PATH="/opt/rocm-afar-${ROCM_AFAR_VERSION}"

# Update and install necessary packages
# RUN apt-get update && \
#     apt-get install -y wget curl gnupg2 ca-certificates build-essential git perl \
#     linux-headers-$(uname -r) linux-modules-extra-$(uname -r)
RUN apt-get update && \
    apt-get install -y wget curl gnupg2 ca-certificates build-essential git perl linux-headers-generic

# Download and extract the AMD Fortran compiler
RUN wget $ROCM_AFAR_URL && \
    tar -jxf $(basename $ROCM_AFAR_URL) -C /opt

# Set environment variables for the compiler
ENV PATH="${ROCM_AFAR_DIR}/bin:${ROCM_AFAR_DIR}/llvm/bin:${PATH}"
ENV LD_LIBRARY_PATH="${ROCM_AFAR_DIR}/lib:${ROCM_AFAR_DIR}/lib/llvm/lib:${LD_LIBRARY_PATH}"
ENV FC=${ROCM_AFAR_DIR}/bin/amdflang
ENV F77=${ROCM_AFAR_DIR}/bin/amdflang
ENV F90=${ROCM_AFAR_DIR}/bin/amdflang
ENV CC=${ROCM_AFAR_DIR}/bin/amdclang
ENV CXX=${ROCM_AFAR_DIR}/bin/amdclang++



# Install amdgpu-install package
RUN wget https://repo.radeon.com/amdgpu-install/6.2.4/ubuntu/jammy/amdgpu-install_6.2.60204-1_all.deb && \
    apt-get install -y ./amdgpu-install_6.2.60204-1_all.deb

# Create a symlink so ROCm packages install into ROCM_AFAR_DIR
RUN ln -s ${ROCM_AFAR_DIR} /opt/rocm

# Install ROCm packages (including rocblas)
RUN apt-get update && \
    apt-get install -y rocm-dev rocblas hipblas rocrand rocsparse rocm-cmake \
                     rocm-libs hipfft rocsparse rocrand rocfft rocm-device-libs rocm-utils && \
    rm -rf /var/lib/apt/lists/*


# install clang-format and clang-tidy
RUN apt-get update && \
    apt-get install -y clang-format clang-tidy nvtop glances htop tmux && \
    rm -rf /var/lib/apt/lists/*

# install build-essentials and ninja and git
RUN apt-get update && \
    apt-get install -y build-essential ninja-build git clangd vim \
    gfortran \
    # libgfortran5 libgfortran5-dbg libgfortran-10-dev libgfortran-10-dev-dbg \
    libfftw3-dev \
    # libfftw3-mpi-dev libfftw3-mpi3 libfftw3-quad3 libfftw3-single3 \
    # libfftw3-long3 libfftw3-threads3 libfftw3-mpi3 libfftw3-quad3 libfftw3-single3 \
    libhwloc-dev libevent-dev &&\
    rm -rf /var/lib/apt/lists/*

# Test the AMD Fortran compiler
RUN echo 'program test; print *, "Hello, world!"; end program test' > test.f90 && \
    amdflang test.f90 -o test \
    -L${ROCM_AFAR_DIR}/lib/llvm/lib \
    -lflang \
    -lflangrti \
    -lompstub \
    -lpgmath && \
    ./test

# Update cmake to latest version
WORKDIR /tmp/cmake
RUN wget https://github.com/Kitware/CMake/releases/download/v3.27.6/cmake-3.27.6-linux-x86_64.sh && \
    chmod +x cmake-3.27.6-linux-x86_64.sh && \
    ./cmake-3.27.6-linux-x86_64.sh --skip-license --prefix=/usr/local


##############################################################################
# Build rocFFT, rocRAND, hipFFT, and hipRAND from source
##############################################################################

# Make sure we have a working directory
WORKDIR /tmp

# 1) Build rocFFT from source
RUN git clone https://github.com/ROCmSoftwarePlatform/rocFFT.git && \
    cd rocFFT && \
    mkdir build && cd build && \
    cmake -DCMAKE_INSTALL_PREFIX=${ROCM_AFAR_DIR} \
          -DCMAKE_PREFIX_PATH=${ROCM_AFAR_DIR} \
          -DCMAKE_C_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang \
          -DCMAKE_CXX_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang++ \
          -DCMAKE_Fortran_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
          -DBUILD_CLIENTS_SAMPLES=OFF \
          -DBUILD_CLIENTS_BENCHMARKS=OFF \
          -DBUILD_CLIENTS_TESTS=OFF \
          ../ && \
    make -j$(nproc) && \
    make install && \
    cd /tmp && rm -rf rocFFT

# 2) Build rocRAND from source
RUN git clone https://github.com/ROCmSoftwarePlatform/rocRAND.git && \
    cd rocRAND && \
    mkdir build && cd build && \
    cmake -DCMAKE_INSTALL_PREFIX=${ROCM_AFAR_DIR} \
          -DCMAKE_PREFIX_PATH=${ROCM_AFAR_DIR} \
          -DCMAKE_C_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang \
          -DCMAKE_CXX_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang++ \
          -DCMAKE_Fortran_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
          -DBUILD_TEST=OFF \
          -DBUILD_BENCHMARK=OFF \
          ../ && \
    make -j$(nproc) && \
    make install && \
    cd /tmp && rm -rf rocRAND


# 3) Build hipRAND from source
RUN git clone https://github.com/ROCmSoftwarePlatform/hipRAND.git && \
    cd hipRAND && \
    mkdir build && cd build && \
    cmake -DCMAKE_INSTALL_PREFIX=${ROCM_AFAR_DIR} \
          -DCMAKE_PREFIX_PATH=${ROCM_AFAR_DIR} \
          -DCMAKE_C_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang \
          -DCMAKE_CXX_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang++ \
          -DCMAKE_Fortran_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
          ../ && \
    make -j$(nproc) && \
    make install && \
    cd /tmp && rm -rf hipRAND

# 4) Build hipFFT from source
RUN git clone https://github.com/ROCmSoftwarePlatform/hipFFT.git && \
    cd hipFFT && \
    git checkout release/rocm-rel-6.2 && \
    mkdir build && cd build && \
    cmake -DCMAKE_INSTALL_PREFIX=${ROCM_AFAR_DIR} \
          -DCMAKE_PREFIX_PATH=${ROCM_AFAR_DIR} \
          -DCMAKE_C_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang \
          -DCMAKE_CXX_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang++ \
          -DCMAKE_Fortran_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
          ../ && \
    make -j$(nproc) && \
    make install && \
    cd /tmp && rm -rf hipFFT

# Clone and build hipfort using amdflang
WORKDIR /tmp
RUN git clone https://github.com/ROCm/hipfort.git

# Build hipfort
RUN cd hipfort && \
    # git checkout release/rocm-rel-6.2 && \
    mkdir build && cd build && \
    cmake ../ \
        -DCMAKE_Fortran_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
        -DCMAKE_C_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang \
        -DCMAKE_CXX_COMPILER=${ROCM_AFAR_DIR}/bin/amdclang++ \
        -DCMAKE_EXE_LINKER_FLAGS="-L${ROCM_AFAR_DIR}/lib \
                                  -L${ROCM_AFAR_DIR}/lib \
                                  -L${ROCM_AFAR_DIR}/lib/llvm/lib \
                                  -lflang \
                                  -lflangrti \
                                  -lompstub \
                                  -lpgmath" \
        -DHIPFORT_INSTALL_DIR=/opt/hipfort \
        -DHIPFORT_BUILD_TYPE=RELEASE \
        -DHIPFORT_COMPILER=${ROCM_AFAR_DIR}/bin/amdflang \
        -DHIPFORT_COMPILER_FLAGS="-ffree-form -cpp" \
        -DHIPFORT_AR=/usr/bin/ar \
        -DHIPFORT_RANLIB=/usr/bin/ranlib && \
    make -j$(nproc) install

# Set environment variable for hipfort
ENV HIPFORT_DIR=/opt/hipfort

# Download and build OpenMPI with AMD compilers
# WORKDIR /tmp
# # RUN wget https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.1.tar.gz && \
# RUN wget --no-check-certificate https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.5.tar.gz 
# RUN  tar -xzf openmpi-4.1.5.tar.gz && \
#     cd openmpi-4.1.5 && \
#     ./configure CC=${ROCM_AFAR_DIR}/bin/amdclang CXX=${ROCM_AFAR_DIR}/bin/amdclang++ \
#     FC=${ROCM_AFAR_DIR}/bin/amdflang  \
#     --enable-mpi-fortran=all \
#     --prefix=/opt/openmpi --with-rocm=${ROCM_AFAR_DIR} && \
#     make -j$(nproc) && \
#     make install
#     # FC=/opt/hipfort/bin/hipfc \
#     # FCFLAGS="-J." \
# # Set environment variables to use OpenMPI
# # ENV PATH="/opt/openmpi/bin:${PATH}"
# # ENV LD_LIBRARY_PATH="/opt/openmpi/lib:${LD_LIBRARY_PATH}"

# # Download and build MPICH with AMD compilers
# WORKDIR /tmp
# RUN wget https://www.mpich.org/static/downloads/4.1/mpich-4.1.tar.gz && \
#     tar -xzf mpich-4.1.tar.gz && \
#     cd mpich-4.1 && \
#     ./configure CC=${ROCM_AFAR_DIR}/bin/amdclang CXX=${ROCM_AFAR_DIR}/bin/amdclang++ \
#                 FC=${ROCM_AFAR_DIR}/bin/amdflang \
#                 F77=${ROCM_AFAR_DIR}/bin/amdflang \
#                 --prefix=/opt/mpich \
#                 --enable-fast=all,O3 \
#                 # --disable-f08 \
#                 --disable-shared \
#                 # --enable-wrapper-rpath=no \
#                 # --disable-weak-symbols \
#                 && \
#     make -j$(nproc) && \
#     make install

# Optionally, set environment variables to use MPICH by default
# If you want MPICH by default, uncomment the following lines:
# ENV PATH="/opt/mpich/bin:${PATH}"
# ENV LD_LIBRARY_PATH="/opt/mpich/lib:${LD_LIBRARY_PATH}"


# ENV PATH="/opt/rocm/bin:${PATH}"
# ENV LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/llvm/lib:${LD_LIBRARY_PATH}"
# ENV ROCM_PATH=/"opt/rocm"
# ENV ROCM_PATH=/opt/rocm-afar-6455-drop-4.3.0
# ENV ROCM_PATH=/opt/rocm-6.2.4
# ENV OMP_TARGET_DEBUG=1
# ENV OMP_TARGET_OFFLOAD=MANDATORY


# RUN apt-get update && \
#     apt-get install -y \
#         libnuma-dev \
#         libnuma1 \
#         python3 \
#         python3-dev \
#         python3-pip && \
#     rm -rf /var/lib/apt/lists/*

# ENV OMP_TARGET_OFFLOAD=MANDATORY
# ENV LIBOMPTARGET_PLUGIN=AMDGPU
# ENV LIBOMPTARGET_AMDGCN_GFX1030=1

# ENV LD_LIBRARY_PATH=/opt/rocm-6.2.4/llvm/lib:${LD_LIBRARY_PATH}

# ENV PATH="/usr/bin:${PATH}"


# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    bash Miniconda3-latest-Linux-x86_64.sh -b -p /opt/miniconda && \
    rm Miniconda3-latest-Linux-x86_64.sh && \
    /opt/miniconda/bin/conda init && \
    echo "source /opt/miniconda/etc/profile.d/conda.sh" >> ~/.bashrc

ENV PATH="/opt/miniconda/bin:$PATH"

# Create the 'base_main' environment
RUN conda create -y -n base_main python=3.12 && \
    echo "conda activate base_main" >> ~/.bashrc && \
    # /opt/miniconda/envs/base_main/bin/pip3 install ninja fprettify  fortran-language-server
    /opt/miniconda/envs/base_main/bin/pip3 install ninja fprettify fortls