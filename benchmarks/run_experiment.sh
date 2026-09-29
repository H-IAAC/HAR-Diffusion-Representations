#!/usr/bin/env bash
# Generate and run experiments for one dataset.
# Edit SEED and DATASET below, then run: bash benchmarks/execute_experiment.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the conda environment.
# source "$HOME/miniconda3/etc/profile.d/conda.sh"
# conda activate har_diff_env

# Set experiment parameters.
cd "$SCRIPT_DIR"
SEED=42
DATASET="KH"  # KH, MS, RW-thigh, RW-waist, UCI, or WISDM
BASE_EXP="diffusionts-representations-seed-${SEED}"

BASE_DIR="$SCRIPT_DIR/experiments/best_models/$BASE_EXP"
PATH_EXP="$BASE_DIR/seed-${SEED}-${DATASET}-finetunings"
export PYTHONPATH="$SCRIPT_DIR/../diffusion:$SCRIPT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"

# 1. Generate the execution plan for the selected dataset.
echo "Generating experiments for ${BASE_EXP} and dataset ${DATASET}."
python scripts/execution_planner.py \
    --executions_path "$PATH_EXP/configs/experiments.csv" \
    --base_configs_path ./base_configs/ \
    --overrides_path "$PATH_EXP/configs/overrides/" \
    --db_file "$PATH_EXP/configs/generated_executions.csv" \
    --log_dir "$PATH_EXP/logs/" \
    --seed "$SEED" \
    --version_name final

# 2. Configure resources and start Ray.
# Limit numerical-library threads when running multiple experiments in parallel.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

RAY_TMP="/tmp/ray_${SLURM_JOB_ID:-$$}"
mkdir -p "$RAY_TMP"
ulimit -n 65536
NODE_IP=$(hostname -i | awk '{print $1}')
RAY_PORT=6383

ray start --head \
    --node-ip-address="$NODE_IP" \
    --port="$RAY_PORT" \
    --num-cpus="${SLURM_CPUS_PER_TASK:-32}" \
    --num-gpus=1 \
    --temp-dir="$RAY_TMP"

# Stop Ray and remove its temporary files when the script exits.
trap 'ray stop --force; rm -rf "$RAY_TMP"' EXIT

# 3. Execute the generated experiments with eight workers.
CUDA_VISIBLE_DEVICES=1 python scripts/submit_it.py \
    "$PATH_EXP/configs/generated_executions.csv" \
    -w 8 \
    --use-ray \
    --ray-address "$NODE_IP:$RAY_PORT"
