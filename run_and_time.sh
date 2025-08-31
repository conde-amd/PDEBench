#!/bin/bash

# PDEBench Timing Script
# Adapted from MLCommons training_results_v5.0
# Times execution of PDEBench training runs

set -euxo pipefail

# Configuration from environment
: ${PDEBENCH_MODEL:="fno"}
: ${PDEBENCH_PROBLEM:="darcy"}
: ${PDEBENCH_SEED:=42}
: ${PDEBENCH_EXP_ID:=1}
: ${PDEBENCH_LOGDIR:="/results/exp_1"}
: ${PDEBENCH_DATADIR:="/data"}

# Create log directory
mkdir -p "${PDEBENCH_LOGDIR}"

# Determine training script based on model type
case "${PDEBENCH_MODEL}" in
    "fno")
        TRAIN_SCRIPT="external/pdebench/pdebench/models/fno/train.py"
        MODEL_CONFIG="external/pdebench/pdebench/models/config/fno.yaml"
        ;;
    "unet")
        TRAIN_SCRIPT="external/pdebench/pdebench/models/unet/train.py"
        MODEL_CONFIG="external/pdebench/pdebench/models/config/unet.yaml"
        ;;
    "pinn")
        TRAIN_SCRIPT="external/pdebench/pdebench/models/pinn/train.py"
        MODEL_CONFIG="external/pdebench/pdebench/models/config/pinn.yaml"
        ;;
    "forward")
        TRAIN_SCRIPT="external/pdebench/pdebench/models/train_models_forward.py"
        MODEL_CONFIG=""
        ;;
    "inverse")
        TRAIN_SCRIPT="external/pdebench/pdebench/models/train_models_inverse.py"
        MODEL_CONFIG=""
        ;;
    *)
        echo "ERROR: Unknown model type: ${PDEBENCH_MODEL}"
        echo "Supported models: fno, unet, pinn, forward, inverse"
        exit 1
        ;;
esac

# Check if training script exists
if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "ERROR: Training script not found: ${TRAIN_SCRIPT}"
    echo "Please ensure PDEBench submodule is properly initialized"
    exit 1
fi

# Log configuration
echo "=== PDEBench Training Configuration ==="
echo "Model:        ${PDEBENCH_MODEL}"
echo "Problem:      ${PDEBENCH_PROBLEM}"
echo "Seed:         ${PDEBENCH_SEED}"
echo "Experiment:   ${PDEBENCH_EXP_ID}"
echo "Data Dir:     ${PDEBENCH_DATADIR}"
echo "Log Dir:      ${PDEBENCH_LOGDIR}"
echo "Train Script: ${TRAIN_SCRIPT}"
if [ -n "${MODEL_CONFIG}" ]; then
    echo "Config:       ${MODEL_CONFIG}"
fi
echo "======================================="

# Record start time
START_TIME=$(date)
START_TIMESTAMP=$(date +%s.%N)
echo "Starting training at: ${START_TIME}"

# Build training command based on model type
if [ "${PDEBENCH_MODEL}" = "forward" ] || [ "${PDEBENCH_MODEL}" = "inverse" ]; then
    # For general forward/inverse training
    TRAIN_COMMAND="python ${TRAIN_SCRIPT} \
        --config_path=external/pdebench/pdebench/models/config/ \
        --model_name=${PDEBENCH_MODEL} \
        --problem=${PDEBENCH_PROBLEM} \
        --seed=${PDEBENCH_SEED} \
        --log_dir=${PDEBENCH_LOGDIR} \
        --data_dir=${PDEBENCH_DATADIR}"
else
    # For specific model training scripts
    TRAIN_COMMAND="python ${TRAIN_SCRIPT} \
        --problem=${PDEBENCH_PROBLEM} \
        --seed=${PDEBENCH_SEED} \
        --log_dir=${PDEBENCH_LOGDIR} \
        --data_dir=${PDEBENCH_DATADIR}"
    
    # Add config file if it exists
    if [ -n "${MODEL_CONFIG}" ] && [ -f "${MODEL_CONFIG}" ]; then
        TRAIN_COMMAND="${TRAIN_COMMAND} --config=${MODEL_CONFIG}"
    fi
fi

# Execute training with output redirection
echo "Executing: ${TRAIN_COMMAND}"
echo "Output will be logged to: ${PDEBENCH_LOGDIR}/training.log"

# Run the training command
set +e  # Don't exit on error to capture return code
${TRAIN_COMMAND} 2>&1 | tee "${PDEBENCH_LOGDIR}/training.log"
TRAIN_EXIT_CODE=$?
set -e

# Record end time
END_TIME=$(date)
END_TIMESTAMP=$(date +%s.%N)
echo "Training completed at: ${END_TIME}"

# Calculate runtime
RUNTIME=$(echo "${END_TIMESTAMP} - ${START_TIMESTAMP}" | bc)
RUNTIME_FORMATTED=$(printf "%.2f" "${RUNTIME}")

# Log timing results
echo ""
echo "=== PDEBench Training Results ==="
echo "Start Time:    ${START_TIME}"
echo "End Time:      ${END_TIME}"
echo "Runtime:       ${RUNTIME_FORMATTED} seconds"
echo "Exit Code:     ${TRAIN_EXIT_CODE}"
echo "Model:         ${PDEBENCH_MODEL}"
echo "Problem:       ${PDEBENCH_PROBLEM}"
echo "Experiment:    ${PDEBENCH_EXP_ID}"
echo "=================================="

# Save results to file
RESULTS_FILE="${PDEBENCH_LOGDIR}/benchmark_results.txt"
cat > "${RESULTS_FILE}" << EOF
PDEBENCH_TRAINING, ${RUNTIME_FORMATTED}, AMD, ${PDEBENCH_MODEL}, ${PDEBENCH_PROBLEM}, ${PDEBENCH_EXP_ID}
Start: ${START_TIME}
End: ${END_TIME}
Runtime: ${RUNTIME_FORMATTED} seconds
Exit Code: ${TRAIN_EXIT_CODE}
EOF

echo "Results saved to: ${RESULTS_FILE}"

# Exit with the same code as the training script
if [ ${TRAIN_EXIT_CODE} -eq 0 ]; then
    echo "Training completed successfully"
    exit 0
else
    echo "Training failed with exit code: ${TRAIN_EXIT_CODE}"
    exit ${TRAIN_EXIT_CODE}
fi