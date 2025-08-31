
#!/bin/bash

# Function to handle errors without closing the current shell when sourced.
error_exit() {
  echo "ERROR: $*" >&2
  if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 1
  else
    exit 1
  fi
}

# Treat unset variables as an error when substituting.
set -u
# NOTE: -e (exit on error) and -o pipefail were intentionally not enabled

# --- Configuration ---
CONDA_ENV_NAME="pdebench-rocm"
PYTHON_VERSION="3.10"  # Or 3.9 if preferred
# ROCm PyTorch index URL for torch packages only
TORCH_INDEX_URL="https://download.pytorch.org/whl/rocm6.2.4"
EXTRAS_TO_INSTALL="${1:-}"  # Optional extras passed as first argument

# --- Paths ---
MAIN_DIR="$(pwd)"
PDEBENCH_DIR="$MAIN_DIR/external/pdebench"
MODIFIED_TOML="$MAIN_DIR/modified_pyproject.toml"
ORIGINAL_TOML="$PDEBENCH_DIR/pyproject.toml"
BACKUP_TOML="$PDEBENCH_DIR/pyproject.toml.bak"

# --- Variables ---
INSTALL_SUCCESS="false"  # Flag to track installation status

# --- Pre-checks ---
echo "--- Checking prerequisites ---"
if ! command -v conda &> /dev/null; then
    error_exit "Conda command not found. Please ensure conda is installed and initialized."
fi

if [ ! -f "$MODIFIED_TOML" ]; then
    error_exit "Modified config file not found at: $MODIFIED_TOML"
fi

if [ ! -d "$PDEBENCH_DIR" ]; then
    echo "ERROR: PDEBench directory not found at: $PDEBENCH_DIR" >&2
    echo "Please ensure the path is correct and the submodule/directory exists." >&2
    error_exit ""
fi

if [ ! -f "$ORIGINAL_TOML" ]; then
    echo "ERROR: Original config file not found at: $ORIGINAL_TOML" >&2
    echo "Is the pdebench submodule checked out correctly, or is the PDEBENCH_DIR wrong?" >&2
    error_exit ""
fi
echo "Prerequisites met."
echo ""

# --- Backup and Replace ---
echo "--- Configuring build files ---"
if [ ! -f "$BACKUP_TOML" ]; then
    echo "Backing up original '$ORIGINAL_TOML' to '$BACKUP_TOML'..."
    cp "$ORIGINAL_TOML" "$BACKUP_TOML" || echo "WARNING: Failed to create backup '$BACKUP_TOML'. Check permissions or disk space." >&2
else
    echo "Backup file '$BACKUP_TOML' already exists. Skipping backup."
fi

echo "Replacing '$ORIGINAL_TOML' with '$MODIFIED_TOML'..."
cp "$MODIFIED_TOML" "$ORIGINAL_TOML" || error_exit "Failed to replace '$ORIGINAL_TOML' with '$MODIFIED_TOML'. Cannot proceed with configuration."
echo "Configuration complete."
echo ""

# --- Conda Environment Setup ---
echo "--- Setting up Conda environment '$CONDA_ENV_NAME' ---"
ENV_EXISTS=$(conda env list | grep -c "^${CONDA_ENV_NAME}\s" || true)
if [ "$ENV_EXISTS" -gt 0 ]; then
    echo "Conda environment '$CONDA_ENV_NAME' already exists. Using it."
else
    echo "Creating new conda environment '$CONDA_ENV_NAME' with Python $PYTHON_VERSION..."
    conda create --name "$CONDA_ENV_NAME" python="$PYTHON_VERSION" -y || error_exit "Failed to create conda environment '$CONDA_ENV_NAME'."
fi
echo "Conda environment setup complete."
echo ""

# --- Installation ---
echo "--- Installing pdebench project ---"
if [ -n "$EXTRAS_TO_INSTALL" ]; then
    echo "Including extras: [$EXTRAS_TO_INSTALL]"
    INSTALL_TARGET="$PDEBENCH_DIR[$EXTRAS_TO_INSTALL]"
else
    echo "Installing base project dependencies."
    INSTALL_TARGET="$PDEBENCH_DIR"
fi

# Install the pdebench project without any extra index settings.
echo "Installing project dependencies from PyPI..."
conda run -n "$CONDA_ENV_NAME" pip install "$INSTALL_TARGET"
if [ $? -ne 0 ]; then
    echo "############################################################" >&2
    echo "ERROR: Project installation failed." >&2
    echo "Please check the output above for details." >&2
    echo "############################################################" >&2
    INSTALL_SUCCESS="false"
else
    INSTALL_SUCCESS="true"
fi

# Now, install torch packages using the ROCm-specific index.
echo ""
echo "Installing torch packages using the ROCm-specific index..."
conda run -n "$CONDA_ENV_NAME" pip install torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"
if [ $? -ne 0 ]; then
    echo "############################################################" >&2
    echo "ERROR: Torch package installation failed." >&2
    echo "Please check the output above for details." >&2
    echo "############################################################" >&2
    INSTALL_SUCCESS="false"
fi

echo ""
echo "--- Script Finished ---"
if [ "$INSTALL_SUCCESS" = "true" ]; then
    echo "Project 'pdebench' appears to have installed successfully in conda environment '$CONDA_ENV_NAME'."
    echo ""
    echo "To activate this environment, run:"
    echo "  conda activate $CONDA_ENV_NAME"
else
    echo "Installation encountered errors. Please review the messages above." >&2
    echo "The conda environment '$CONDA_ENV_NAME' was created (or existed). You may want to inspect or remove it:" >&2
    echo "  conda activate $CONDA_ENV_NAME"
    echo "  conda env remove --name $CONDA_ENV_NAME"
fi

echo ""
echo "NOTE: '$ORIGINAL_TOML' has been overwritten."
echo "To restore the original (if backup succeeded), run:"
echo "  cp \"$BACKUP_TOML\" \"$ORIGINAL_TOML\""
echo "---"

# Terminate the script gracefully based on success
if [ "$INSTALL_SUCCESS" = "true" ]; then
    if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
      return 0
    else
      exit 0
    fi
else
    if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
      return 1
    else
      exit 1
    fi
fi
