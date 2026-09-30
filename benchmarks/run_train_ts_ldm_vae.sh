#!/usr/bin/env bash
# Train the reusable TS-LDM VAE on the combined All dataset.
# Run data/download_data.sh first and check the All data module's data_path.
# Run: bash benchmarks/run_train_ts_ldm_vae.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the conda environment before running this script.
# source "$HOME/miniconda3/etc/profile.d/conda.sh"
# conda activate har_diff_env

# Set the seed and select the dedicated autoencoder experiment.
cd "$SCRIPT_DIR"
SEED=42
BASE_EXP="ts_ldm-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark/$BASE_EXP"
PATH_EXP="$BASE_DIR/seed-${SEED}-autoencoder-train"
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"

# 1. Generate the VAE training plan using the All dataset configuration.
echo "Generating VAE training experiments for ${BASE_EXP}."
python scripts/execution_planner.py \
    --executions_path "$PATH_EXP/configs/experiments.csv" \
    --base_configs_path ./base_configs/ \
    --overrides_path "$PATH_EXP/configs/overrides/" \
    --db_file "$PATH_EXP/configs/generated_executions.csv" \
    --log_dir "$PATH_EXP/logs/" \
    --seed "$SEED" \
    --version_name final

# 2. Configure resources and start Ray.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

RAY_TMP="/tmp/ray_${SLURM_JOB_ID:-$$}"
mkdir -p "$RAY_TMP"
ulimit -n 65536
NODE_IP=$(hostname -i | awk '{print $1}')
RAY_PORT=6379

ray start --head \
    --node-ip-address="$NODE_IP" \
    --port="$RAY_PORT" \
    --num-cpus="${SLURM_CPUS_PER_TASK:-32}" \
    --num-gpus=1 \
    --temp-dir="$RAY_TMP"

# Stop Ray and remove its temporary files when the script exits.
trap 'ray stop --force; rm -rf "$RAY_TMP"' EXIT

# 3. Train the VAE with one worker using the full GPU.
python scripts/submit_it.py \
    "$PATH_EXP/configs/generated_executions.csv" \
    -w 1 \
    --use-ray \
    --ray-address "$NODE_IP:$RAY_PORT"

# The best checkpoint is selected by validation reconstruction loss (val_rec_loss).
# Reuse logs/<execution-uid>/final/checkpoints/best.ckpt by setting
# first_stage_model.ckpt_path in the TS-LDM model overrides.
