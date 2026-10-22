# Self-Supervised Representation Learning via Denoising Diffusion Models for Smartphone Human Activity Recognition

A benchmark framework evaluating unconditional Denoising Diffusion Probabilistic Models (DDPMs) as self-supervised representation learners for smartphone inertial Human Activity Recognition (HAR).
<img src="graphical_abstract.png" width="100%">

## Overview
This repository investigates feature extraction from four diffusion architectures (**BioDiffusion**, **DiffWave**, **Diffusion-TS**, and **Latent Diffusion**) across six standardized **DAGHAR** datasets without requiring activity labels during pretraining.

## Key Takeaways
- **Outperforms Baselines:** Diffusion representations surpass standardized supervised models on 5 of 6 DAGHAR datasets and consistently outperform state-of-the-art SSL baselines (TF-C, TNC).
- **Optimal Extraction Point:** The most discriminative features systematically emerge at **75% encoder depth** and fully denoised states ($t = 0$).
- **Few-Shot Performance:** **DiffWave** with **Double Pass** dominates extreme few-shot regimes ($1	ext{--}5$ samples/class), while **BioDiffusion** is optimal as labeled data increases ($\ge 25$ samples/class).

## Summary of Peak Results

The six selected configurations below report **mean accuracy ± sample standard
deviation across three seeds (42, 43, and 44)**. Accuracy and standard deviation
are expressed in percent and percentage points, respectively, using the original
[benchmark summary](benchmarks/output/tables/diffusion_performance_summary.csv).

| Dataset | Top Model | Adaptation Strategy | Depth | Best $t$ | Accuracy (mean ± std) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **KuHAR** | DiffWave | Freeze (Single Pass) | 75% | $t = 0$ | **$83.10 \pm 0.40$** |
| **MotionSense** | BioDiffusion | Full FT (Double Pass) | 50% | $t = 0$ | **$96.42 \pm 0.41$** |
| **RealWorld-Thigh** | BioDiffusion | Full FT (Single Pass) | 75% | $t = 0$ | **$83.15 \pm 1.10$** |
| **RealWorld-Waist** | Latent Diffusion | Full FT (Double Pass) | 50% | $t = 999$ | **$82.81 \pm 1.10$** |
| **UCI-HAR** | BioDiffusion | Full FT (Single Pass) | 25% | $t = 299$ | **$97.58 \pm 0.08$** |
| **WISDM** | BioDiffusion | Full FT (Double Pass) | 100% | $t = 0$ | **$89.77 \pm 1.02$** |

The $t$ column preserves the experiment labels used in the summary. Some historical
`t0` overrides use an effective timestep of `1`; checkpoint configuration metadata
records the effective value. The [published checkpoints](benchmarks/scripts/README.md#published-checkpoint-selection)
are selected by the best individual result for each technique and dataset across
the three seeds, so their configurations can differ from these mean-based selections.

## Installation and datasets

Run these commands from the repository root. Training uses Linux and an NVIDIA
GPU; dataset preparation and checkpoint downloads do not require a GPU.

### Set up the environment

With Conda installed and available in your shell, run:

```bash
bash install.sh
```

[install.sh](install.sh) removes `har_diff_env` if present, creates it again with
Python 3.10 and pip, and activates it before installing packages. **Each default
run replaces the existing environment and its installed packages.** Additional
dependencies are listed in [requirements.txt](requirements.txt).

The script always clones Minerva from `feature/add-diffusion-models` and installs
it with `python -m pip install .` before upgrading pip, installing the project
requirements, reapplying the benchmark's pandas pin, and verifying the imports.
The temporary Minerva checkout is removed when the script exits.

After installation, activate the environment in your terminal for subsequent
commands:

```bash
conda activate har_diff_env
```

The activation performed inside `bash install.sh` only affects the installer
process; it does not change the parent terminal's active environment.

To install into your current Python environment instead, use:

```bash
bash install.sh --current-env
```

This skips Conda removal, creation and activation while keeping the same dependency
installation steps. It is also suitable for an existing container or virtual
environment.

You can open the included [.devcontainer](.devcontainer/) configuration in
Visual Studio Code with **Dev Containers: Reopen in Container**. Its
[post-start script](.devcontainer/post_start.sh) provisions the container separately;
use `--current-env` when invoking this installer there.

Training requires a compatible PyTorch build and NVIDIA driver. To check CUDA
in the active environment:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### Download and prepare the datasets

The download script requires `wget`, `unzip` and the active Python environment:

```bash
bash data/download_data.sh
```

[data/download_data.sh](data/download_data.sh) downloads the standardized DAGHAR
archive from Zenodo and runs
[prepare_ts_ldm_vae_data.py](data/prepare_ts_ldm_vae_data.py) to create the combined
`All` dataset.

```text
data/daghar/standardized_view/
├── KuHar/
├── MotionSense/
├── RealWorld_thigh/
├── RealWorld_waist/
├── UCI/
├── WISDM/
└── All/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

Each individual dataset also contains training, validation and test CSVs.
`All` combines the corresponding partitions from the six datasets and records
the source in `original_dataset`. Training, validation and test rows remain
separate. This combined dataset supplies inputs for the TS-LDM VAE; preparing
it does not train the VAE.

To use another storage location:

```bash
bash data/download_data.sh /absolute/path/to/data
```

If the script finds the `KuHar` and `MotionSense` directories, it skips the
download and rebuilds `All`; all six datasets must be present for preparation.
Downloading does not rewrite the data-module YAML paths. Configure them for
your storage location as described in the
[benchmark preparation guide](benchmarks/README.md#before-running).
The Dev Container mounts the repository's `data/` directory at `/workspaces/data`.

## Training, reproduction and model usage

- [Benchmark guide](benchmarks/README.md): train from scratch, fine-tune downloaded
  checkpoints, run the Bash scripts or individual commands, and collect results.
- [Checkpoint and model utilities](benchmarks/scripts/README.md): download all
  model checkpoints with one command, use `CheckpointManager`, and create models
  or encoders with `DiffusionModelAdapter`.

## Citation

```bibtex
@article{vilca2026self,
  title={Self-Supervised Diffusion Model Representations for Smartphone Human Activity Recognition},
  author={Vilca, César Ernesto Achahui and Soto, Darlinne Hubert Palo and Reis, Marcelo da Silva and Rocha, Anderson and Boccato, Levy and Borin, Edson},
  journal={Preprint submitted to Elsevier / Hub for Artificial Intelligence and Cognitive Architectures (H.IAAC)},
  year={2026}
}
```
