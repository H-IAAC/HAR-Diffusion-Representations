# Self-Supervised Representation Learning via Denoising Diffusion Models for Smartphone Human Activity Recognition

A benchmark framework evaluating unconditional Denoising Diffusion Probabilistic
Models (DDPMs) as self-supervised representation learners for smartphone inertial
Human Activity Recognition (HAR). It investigates feature extraction from four
diffusion architectures (**BioDiffusion**, **DiffWave**, **DiffusionTS**, and
**TS-LDM / Latent Diffusion**) across six standardized **DAGHAR** datasets, without
requiring activity labels during pretraining. The repository provides training
and evaluation configurations, pretrained generators, finetuned classifiers,
and tools for extracting diffusion-based features.

<img src="graphical_abstract.png" alt="Overview of the diffusion representation learning benchmark" width="100%">

This project was developed as part of the Cognitive Architectures research line
from the Hub for Artificial Intelligence and Cognitive Architectures (H.IAAC) of
the State University of Campinas (UNICAMP). See more projects from the group
[here](https://h-iaac.github.io/HIAAC-Index).

[![H.IAAC](https://img.shields.io/badge/-H.IAAC-eb901a?style=for-the-badge&labelColor=black)](https://hiaac.unicamp.br/)
<!--Meta 4: Representação de Conhecimento-->
[![](https://img.shields.io/badge/-KNOWLEDGE%20REPRESENTATION-black?style=for-the-badge&labelColor=white&logo=data:image/png;base64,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)](https://h-iaac.github.io/HIAAC-Index)

## Repository Structure

| Path | Contents |
| --- | --- |
| [benchmarks/](benchmarks/) | Benchmark configurations, execution scripts, notebooks and results. |
| [benchmarks/base_configs/](benchmarks/base_configs/) | YAML definitions for models, data modules and training/evaluation pipelines. |
| [benchmarks/experiments/](benchmarks/experiments/) | Experiment definitions and CSV parameter overrides. |
| [benchmarks/scripts/](benchmarks/scripts/) | Execution planning, distributed runs, checkpoint loading and shared configuration. |
| [benchmarks/notebooks/](benchmarks/notebooks/) | Model-loading examples, synthetic data generation and analysis notebooks. |
| [benchmarks/checkpoints/](benchmarks/checkpoints/) | Local storage for downloaded or trained checkpoints. |
| [benchmarks/output/](benchmarks/output/) | Generated experiment results, figures and tables. |
| [benchmarks/download_checkpoints.py](benchmarks/download_checkpoints.py) | Download the registered checkpoints into per-model directories. |
| [benchmarks/run_experiment.sh](benchmarks/run_experiment.sh) | Run the configured benchmark experiments. |
| [data/](data/) | DAGHAR download and preparation scripts, including the combined TS-LDM VAE dataset. |
| [.devcontainer/](.devcontainer/) | Docker and Visual Studio Code Dev Container configuration. |
| [hubconf.py](hubconf.py) | Torch Hub entrypoints for generators, encoders and classifiers. |
| [test_hubconf.ipynb](test_hubconf.ipynb) | Main runnable Torch Hub examples: generator, custom encoder and classifier with or without its head. |
| [diffusion-model-adapter-loading-examples.ipynb](benchmarks/notebooks/diffusion-model-adapter-loading-examples.ipynb) | Advanced loading through the adapter, including local checkpoints and custom YAML configurations. |
| [diffusion-synthetic-data-generation.ipynb](benchmarks/notebooks/diffusion-synthetic-data-generation.ipynb) | Generate synthetic signals with the four diffusion models, preview them and save `.npy` files. |
| [install.sh](install.sh) | Install dependencies in the project Conda environment or the current Python environment. |
| [requirements.txt](requirements.txt) | Python dependencies for the benchmark. |
| [CITATION.cff](CITATION.cff) | Machine-readable citation metadata. |
| [graphical_abstract.png](graphical_abstract.png) | Visual overview of the method. |
| [LICENSE](LICENSE) | MIT license. |

## Dependencies / Requirements

- **Linux and Bash** for the supplied experiment and installation scripts.
- **Git** to clone the repository.
- **Conda** for the default installer, which creates a Python **3.10** environment.
  An existing Python environment can be used with `--current-env`.
- **Minerva 0.3.11b0 or later** for Torch Hub model loading. The benchmark
  [requirements](requirements.txt) pin `minerva==0.3.11b0` and install the other
  Python dependencies through pip.
- **An NVIDIA GPU**, a compatible NVIDIA driver, and a CUDA-enabled PyTorch build
  for the supplied training pipelines. Dataset preparation, checkpoint downloads,
  and CPU model loading do not require a GPU.
- **wget and unzip** to download and extract the DAGHAR datasets.

For the optional Dev Container workflow, install Docker with NVIDIA GPU support
and the Visual Studio Code Dev Containers extension.

## Installation / Usage

### Installation and datasets

Clone the project, then run the remaining commands from its root directory.

#### Set up the environment

```bash
git clone https://github.com/H-IAAC/HAR-Diffusion-Representations.git
cd HAR-Diffusion-Representations
```

With Conda installed and available in your shell, run:

```bash
bash install.sh
conda activate har_diff_env
```

[install.sh](install.sh) removes `har_diff_env` if present, creates it again with
Python 3.10 and pip, and installs [requirements.txt](requirements.txt). **Each
default run replaces the existing environment and its installed packages.** The
script upgrades pip and verifies the Minerva and orchestration dependency imports.

The activation inside `bash install.sh` only affects the installer process.
Activate `har_diff_env` in your terminal before running subsequent commands.

To install into your current Python environment instead, use:

```bash
bash install.sh --current-env
```

This skips Conda removal, creation, and activation while keeping the same
dependency installation steps. It can also be used in an existing container or
virtual environment.

You can open the included [.devcontainer](.devcontainer/) configuration in Visual
Studio Code with **Dev Containers: Reopen in Container**. Its
[post-start script](.devcontainer/post_start.sh) provisions the container separately;
use `--current-env` when invoking the installer there.

To check CUDA availability in the active environment:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

#### Download and prepare the datasets

With `wget`, `unzip`, and the Python environment available, run:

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

Each individual dataset also contains training, validation, and test CSVs.
`All` combines the corresponding partitions from the six datasets and records
the source in `original_dataset`. Training, validation, and test rows remain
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
The Dev Container also mounts the repository's `data/` directory at `/workspaces/data`.

### Load models with Torch Hub

**Torch Hub is the recommended interface for loading and using the published
models.** Use `DiffusionModelAdapter` directly for local checkpoints or custom YAML
architectures; experiment training continues to use the benchmark scripts.

From the repository root, list the available model/dataset IDs and load a
pretrained generator:

```python
import torch

model_ids = torch.hub.load(".", "list_models", source="local")

generator = torch.hub.load(
    ".", "biodiffusion-ms", source="local", stage="generator"
)
```

To load from GitHub, replace `"."` with
`"H-IAAC/HAR-Diffusion-Representations"`, set `source="github"`, and add
`trust_repo=True`. For a private repository, clone it using your GitHub access and
use local loading.

`source="local"` selects the local repository code. Checkpoints are reused from
`<torch.hub.get_dir()>/checkpoints/<model>/` or downloaded from their registered
sources. Pass `output_dir="/path/to/checkpoints"` to select another checkpoint
directory, or `pretrained=False` to instantiate a model without loading weights.

To create an encoder from the pretrained generator, pass its extraction settings:

```python
encoder = torch.hub.load(
    ".",
    "biodiffusion-ms",
    source="local",
    stage="generator",
    custom_encoder={
        "diffusion_timestep": 0,
        "encoder_depth": "50%",
        "pass_strategy": "single",
    },
)
```

`encoder_depth` accepts a native block index as an integer or numeric string,
or one of `"25%"`, `"50%"`, `"75%"`, and `"100%"`. Percentages use the per-model
mapping in [constants.py](benchmarks/scripts/config/constants.py); `"50%"` selects
block 2 for BioDiffusion. The timestep must be an integer from 0 to 999, and the
pass strategy must be `"single"` or `"double"`.

To load a trained classifier:

```python
classifier = torch.hub.load(
    ".", "biodiffusion-ms", source="local", stage="classifier", head=True
)
```

| Stage | Option | Returned object |
| --- | --- | --- |
| `generator` | `custom_encoder=None` (default) | Full pretrained generator. |
| `generator` | `custom_encoder={...}` | Encoder using the requested extraction settings. |
| `classifier` | `head=True` | Finetuned encoder and classification head. |
| `classifier` | `head=False` (default) | Finetuned encoder with its saved extraction settings. |

The registry contains **25 generator-stage checkpoints**, including the shared
TS-LDM VAE, and **24 classifiers**, one for each diffusion model/dataset pair.
The standalone VAE uses its native `encode()` method. For complete examples, see
[test_hubconf.ipynb](test_hubconf.ipynb), the main runnable Torch Hub notebook.
The [extended guide](benchmarks/notebooks/diffusion-model-loading-examples.ipynb)
also covers input layouts and the shared VAE.
For custom files, see the [advanced adapter notebook](benchmarks/notebooks/diffusion-model-adapter-examples.ipynb).
Checkpoint IDs, configuration paths, and
download URLs are recorded in [models.yaml](benchmarks/scripts/config/models.yaml).

### Generate synthetic data

The [synthetic data generation notebook](benchmarks/notebooks/diffusion-synthetic-data-generation.ipynb)
provides one section each for DiffWave, BioDiffusion, DiffusionTS and TS-LDM,
using generators loaded through Torch Hub and the sampling settings from the FID
pipelines. It covers native output layouts, signal previews and NumPy export.

### Training, reproduction, and checkpoint utilities

- [Benchmark guide](benchmarks/README.md): train from scratch, fine-tune downloaded
  checkpoints, run the Bash scripts or individual commands, and collect results.
- [Checkpoint and model utilities](benchmarks/scripts/README.md): download
  checkpoints, use Torch Hub for registered models, and use
  `DiffusionModelAdapter` for advanced loading.
- [Analysis notebooks](benchmarks/notebooks/): inspect representation quality,
  latent spaces, VAE behavior, and computational performance.

To download every registered checkpoint into `benchmarks/checkpoints/`, run:

```bash
python benchmarks/download_checkpoints.py
```

Set another output root with `--output-dir /absolute/path/to/checkpoints`.
The downloader creates a subdirectory for each model. See `--help` for the
registry and progress options.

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

## Citation

Please cite the repository when using this software:

<!--CITATION START-->
```bibtex
@software{vilca2026har_diffusion_representations,
  author={Vilca, César Ernesto Achahui},
  title={{HAR-Diffusion-Representations}},
  year={2026},
  url={https://github.com/H-IAAC/HAR-Diffusion-Representations}
}
```
<!--CITATION END-->

For the associated research, also cite:

```bibtex
@article{vilca2026self,
  title={Self-Supervised Diffusion Model Representations for Smartphone Human Activity Recognition},
  author={Vilca, César Ernesto Achahui and Soto, Darlinne Hubert Palo and Reis, Marcelo da Silva and Rocha, Anderson and Boccato, Levy and Borin, Edson},
  journal={Preprint submitted to Elsevier / Hub for Artificial Intelligence and Cognitive Architectures (H.IAAC)},
  year={2026}
}
```

## Authors

- **César Ernesto Achahui Vilca**: M.Sc. student in Computer Science,
  H.IAAC, University of Campinas (UNICAMP).
- **Darlinne Hubert Palo Soto**: Ph.D. student,
  H.IAAC, University of Campinas (UNICAMP).
- **Marcelo da Silva Reis**: Professor,
  H.IAAC, University of Campinas (UNICAMP).
- **Anderson Rocha**: Professor,
  H.IAAC, University of Campinas (UNICAMP).
- **Levy Boccato**: Professor,
  H.IAAC, University of Campinas (UNICAMP).
- **Edson Borin**: Professor,
  H.IAAC, University of Campinas (UNICAMP).

## Acknowledgements

Project supported by the brazilian Ministry of Science, Technology and Innovations, with resources from Law No. 8,248, of October 23, 1991

The MCTI support was provided through the Priority National Innovation Program
administered by Softex (PPI-Softex) under Grant 01245.003479/2024-10.

The authors also thank the Brazilian National Research Council (CNPq)
(Grants 315399/2023-6 and 302458/2022-0), and the São Paulo Research Foundation
(FAPESP) (Grants 2023/14427-8 and 2023/12865-8) for their financial support.

## License

This project is distributed under the [MIT License](LICENSE).
