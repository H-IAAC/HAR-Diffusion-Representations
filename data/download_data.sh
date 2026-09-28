#!/usr/bin/env bash
# download_data.sh — Download DAGHAR from Zenodo and prepare all data formats
#
# Usage:
#   bash data/download_data.sh               # default: this script's directory (data/)
#   bash data/download_data.sh /path/to/data # custom root
#
# With the default root, the following directories will be ready:
#   data/daghar/standardized_view/         (DAGHAR benchmark, 6 datasets)
#   data/daghar/standardized_view/All/     (combined train, validation and test CSVs)
#
# Requires: wget, unzip, python (with pandas, numpy, minerva-ml)

set -euo pipefail

# Locate the data preparation script, regardless of the current directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Use the path provided as an argument, or default to this script's directory.
DATA_ROOT="${1:-$SCRIPT_DIR}"
DAGHAR_DIR="$DATA_ROOT/daghar/standardized_view"
ZENODO_ID="13987073"

echo "============================================================"
echo "Step 1: Download DAGHAR from Zenodo (record $ZENODO_ID)"
echo "  target: $DAGHAR_DIR"
echo "============================================================"

# Check if already extracted (look for at least one expected dataset folder)
if [ -d "$DAGHAR_DIR/MotionSense" ] && [ -d "$DAGHAR_DIR/KuHar" ]; then
    echo "DAGHAR already present at $DAGHAR_DIR. Skipping download."
else
    mkdir -p "$DATA_ROOT/daghar"
    echo "Downloading standardized_view.zip ..."
    wget -q --show-progress \
        "https://zenodo.org/records/${ZENODO_ID}/files/standardized_view.zip?download=1" \
        -O "$DATA_ROOT/daghar/standardized_view.zip"
    echo "Extracting ..."
    unzip -q -o "$DATA_ROOT/daghar/standardized_view.zip" -d "$DATA_ROOT/daghar/"
    rm "$DATA_ROOT/daghar/standardized_view.zip"
    echo "Done. DAGHAR extracted to $DAGHAR_DIR"
fi

# Prepare combined datasets in standardized_view/All exclusively for LDM VAE training.
# Keep the train, validation, and test splits separate.
# Also run this step when the data already exists and the download was skipped.
echo ""
echo "============================================================"
echo "Step 2: Combine DAGHAR datasets"
echo "  target: $DAGHAR_DIR/All"
echo "============================================================"
python "$SCRIPT_DIR/prepare_ts_ldm_vae_data.py" --base_path "$DAGHAR_DIR"

echo ""
echo "============================================================"
echo "All data ready under $DATA_ROOT"
echo "You can now run the replication experiments."
echo "============================================================"
