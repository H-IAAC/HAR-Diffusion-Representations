#!/usr/bin/env bash
# Recreate and activate the project environment before installing dependencies.
# Usage: bash install.sh [--current-env]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="har_diff_env"
PANDAS_VERSION="2.3.3"

# 1. Help message
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: bash install.sh [--current-env]"
    echo "  Default: Delete and recreate the Conda environment '$ENV_NAME'."
    echo "  --current-env: Use the current Python environment without Conda."
    exit 0
fi

# 2. Setup Conda if --current-env is not passed
if [[ "${1:-}" != "--current-env" ]]; then
    command -v conda >/dev/null 2>&1 || { echo "Conda is required (or use --current-env)." >&2; exit 1; }

    # Load Conda functions
    source "$(conda info --base)/etc/profile.d/conda.sh"

    echo ">> Recreating Conda environment '${ENV_NAME}'..."
    conda env remove --name "$ENV_NAME" --yes 2>/dev/null || true
    conda create --name "$ENV_NAME" --channel conda-forge python=3.11 pip --yes
    conda activate "$ENV_NAME"
fi

echo ">> Cloning and installing Minerva..."
MINERVA_TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$MINERVA_TMP_DIR"' EXIT
git clone --branch feature/add-diffusion-models --single-branch \
    https://github.com/cesarav95/Minerva.git "$MINERVA_TMP_DIR/Minerva"
(cd "$MINERVA_TMP_DIR/Minerva" && python -m pip install .)

echo ">> Installing requirements..."
python -m pip install --upgrade pip
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"

echo ">> Pinning pandas==${PANDAS_VERSION} (overrides Minerva's dependency)..."
python -m pip install --force-reinstall --no-deps "pandas==${PANDAS_VERSION}"

echo ">> Verifying installation..."
python -c "import minerva; print('minerva:', minerva.__version__)"
python -c "import ray, pandasql, networkx; print('extras OK')"
python -c "import pandas; print('pandas:', pandas.__version__)"

echo ">> Done."

if [[ "${1:-}" != "--current-env" ]]; then
    echo "For subsequent commands: conda activate $ENV_NAME"
fi
