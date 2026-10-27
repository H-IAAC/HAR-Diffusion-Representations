#!/bin/bash
# post_start.sh — runs automatically when the dev container starts.
# Installs Minerva from PyPI plus the orchestration dependencies for
# benchmarks/scripts.

set -e

# -----------------------------------------------------------------------------
# Extra dependencies for the orchestration scripts in benchmarks/scripts
# -----------------------------------------------------------------------------
echo "🎈 Installing extra benchmark dependencies"

# pip install -r /workspaces/HAR-Diffusion-Representations/requirements.txt

# pip3 install opencv-python-headless

# # Fix Numba compatibility with NumPy and llvmlite
# python -m pip install --user --no-cache-dir \
#     "numba==0.61.2" \
#     "llvmlite==0.44.0"

# pip install git+https://github.com/KaiyangZhou/Dassl.pytorch


# 1. Install NumPy first (needed to build Dassl)
python -m pip install --user "numpy==1.26.4"

# 2. Install Dassl using the current environment
python -m pip install --no-build-isolation \
    git+https://github.com/KaiyangZhou/Dassl.pytorch

# 3. Install OpenCV with a compatible version
python -m pip install --user \
    "opencv-python-headless==4.8.1.78"

# 4. Install project dependencies
python -m pip install \
    -r /workspaces/HAR-Diffusion-Representations/requirements.txt

# 5. Install compatible Numba and llvmlite
python -m pip install --user \
    "numba==0.61.2" \
    "llvmlite==0.44.0"


echo "🎈 Everything installed"

# -----------------------------------------------------------------------------
# Quality-of-life tweaks
# -----------------------------------------------------------------------------
echo "🎈 Adding useful options...."

# tmux: 256-color, mouse on, ^B e/E to sync/unsync panes
echo -e "set -g default-terminal \"screen-256color\"\nset -g mouse on\nbind e setw synchronize-panes on\nbind E setw synchronize-panes off" >> ~/.tmux.conf

# bash prompt: short directory instead of full path
sed -i '/^\s*PS1.*\\w/s/\\w/\\W/g' ~/.bashrc

# data/ is mounted at /workspaces/data by devcontainer.json.
# Convenience symlink for shared runs (if mounted)
if [ -d "/workspaces/shared/runs" ]; then
    ln -sf "/workspaces/shared/runs" /workspaces/HAR-Diffusion-Representations/shared_runs
fi

echo "Done 🎉 🎈"
exit 0
