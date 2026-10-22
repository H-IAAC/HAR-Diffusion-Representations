#!/usr/bin/env bash
# Summarize all datasets for the selected model and seed.
# Run: bash benchmarks/run_summarize_experiments.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the conda environment before running this script.
# source "$HOME/miniconda3/etc/profile.d/conda.sh"
# conda activate har_diff_env

# Set experiment parameters.
cd "$SCRIPT_DIR"
SEED=42
BASE_EXP="best-models-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/${BASE_EXP}"
OUTPUT_ROOT="$SCRIPT_DIR/output"

# 1. Generate a summary for each dataset.

PATH_EXP="${BASE_DIR}"
echo "Summarizing ${BASE_EXP}"
python scripts/summarizer.py \
    "$PATH_EXP/configs/generated_executions.csv" \
    --output_csv "$PATH_EXP/configs/summary.csv"


# 2. Collect all dataset summaries into a single CSV.
mkdir -p "$OUTPUT_ROOT"
# Use local date/time plus a random suffix to avoid collisions between runs.
OUTPUT_DIR="$OUTPUT_ROOT/results"
mkdir -p "$OUTPUT_DIR"

python scripts/collect_results.py \
    --exp_path "$BASE_DIR" \
    --output_path "$OUTPUT_DIR/${BASE_EXP}-results.csv" \
    --seed "$SEED"

echo "Results saved to $OUTPUT_DIR/${BASE_EXP}-results.csv"
