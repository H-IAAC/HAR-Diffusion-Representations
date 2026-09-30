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
BASE_EXP="diffwave-base-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark/${BASE_EXP}/"
DATASETS=("KH" "MS" "RW-thigh" "RW-waist" "UCI" "WISDM")
OUTPUT_ROOT="$SCRIPT_DIR/output"

# 1. Generate a summary for each dataset.
for ds in "${DATASETS[@]}"; do
    PATH_EXP="${BASE_DIR}seed-${SEED}-${ds}-finetunings"
    echo "Summarizing seed-${SEED}-${ds}-finetunings"
    python scripts/summarizer.py \
        "$PATH_EXP/configs/generated_executions.csv" \
        --output_csv "$PATH_EXP/configs/summary.csv"
done

# 2. Collect all dataset summaries into a single CSV.
mkdir -p "$OUTPUT_ROOT"
# Use local date/time plus a random suffix to avoid collisions between runs.
OUTPUT_DIR="$(mktemp -d "$OUTPUT_ROOT/$(date +%Y-%m-%d_%H-%M-%S).XXXXXX")"
python scripts/collect_results.py \
    --base_dir "$BASE_DIR" \
    --output_path "$OUTPUT_DIR/${BASE_EXP}-results.csv" \
    --seed "$SEED"

echo "Results saved to $OUTPUT_DIR/${BASE_EXP}-results.csv"
