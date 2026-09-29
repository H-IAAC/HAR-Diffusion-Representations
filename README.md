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

| Dataset | Top Model | Adaptation Strategy | Depth | Best $t$ | Peak Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **KuHAR** | DiffWave | Freeze (Single Pass) | 75% | $t = 0$ | **$83.10\%$** |
| **MotionSense** | BioDiffusion | Full FT (Double Pass) | 50% | $t = 0$ | **$96.40\%$** |
| **RealWorld-Thigh** | BioDiffusion | Full FT (Single Pass) | 75% | $t = 0$ | **$83.20\%$** |
| **RealWorld-Waist** | Latent Diffusion | Full FT (Double Pass) | 50% | $t = 999$ | **$82.80\%$** |
| **UCI-HAR** | BioDiffusion | Full FT (Single Pass) | 25% | $t = 299$ | **$97.60\%$** |
| **WISDM** | BioDiffusion | Full FT (Double Pass) | 100% | $t = 0$ | **$89.80\%$** |

## Reproducing the Experiments

The workflow is organized into four stages: **prepare the datasets → configure the experiment → train and evaluate → collect the results**. The execution script runs one model family on one dataset with one seed. Its experiment configuration can expand into multiple representation and downstream training settings.

Run the commands below from the repository root. The supplied execution script targets a Linux machine with an NVIDIA GPU; it can also run within a Slurm GPU allocation.

### 1. Set Up the Environment

You can also run the project with Docker in Visual Studio Code: install the **Dev Containers** extension, open the repository, and select **Dev Containers: Reopen in Container** to use the included [.devcontainer](.devcontainer/) configuration.

Create and activate the Conda environment using [environment.yaml](environment.yaml). Python dependencies are installed from [requirements.txt](requirements.txt).

```bash
conda env create -f environment.yaml
conda activate har_diff_env
bash install.sh
```

Keep this environment active for downloading, training, and summarizing. The download script also requires `wget` and `unzip`. Before training, verify that the installed PyTorch build can access the GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

#### Use the same data path in Conda and containers

All base data-module configurations use the absolute path **`/workspaces/data/`**
(with a leading slash). It points to this repository's `data/` directory and
works independently of Python's current working directory or Conda environment.

For local Linux/Conda execution, run once from the repository root:

```bash
bash data/setup_data_path.sh
```

The script creates a symbolic link; it may request `sudo` to create it under
`/workspaces`. It accepts an existing matching link and refuses to overwrite
another directory or link. Run it on each host where you execute Python. If you
move the repository, inspect and update the link to its new location.

The included Dev Container mounts `${localWorkspaceFolder}/data` at
`/workspaces/data` automatically. Run **Dev Containers: Rebuild Container** after
changing the container configuration. For a container started manually, add
`--mount "type=bind,source=$(pwd)/data,target=/workspaces/data"` to `docker run`
when running from the repository root.

Verify from either environment:

```python
from pathlib import Path

data = Path("/workspaces/data")
assert data.is_dir(), f"Data path is missing: {data}"
print(data.resolve())
# After downloading:
assert (data / "daghar/standardized_view/KuHar/train.csv").is_file()
```

This mapping is at the filesystem level, so it also works in notebooks and
third-party Python code without special imports. `workspaces/data` without the
leading slash is a relative path and does not provide this guarantee.

### 2. Download and Prepare the Datasets

Run [data/download_data.sh](data/download_data.sh):

```bash
bash data/download_data.sh
```

The script downloads the standardized DAGHAR archive from Zenodo, extracts it under the repository's `data/` directory, and runs [prepare_lts_dm_vae_data.py](data/prepare_lts_dm_vae_data.py) to build the combined `All` dataset.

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

Each individual dataset also contains its training, validation, and test CSVs. `All` combines the corresponding partitions from the six datasets and records each row's source in `original_dataset`. **The partitions remain separate:** training rows are combined only with training rows, and likewise for validation and test.

The combined dataset is intended for training the **TS-LDM variational autoencoder (VAE)**, which provides the latent representation used by the latent diffusion model. Creating `All` prepares its inputs; it does not train the autoencoder. Dataset-specific HAR experiments use the individual dataset folders.

To use a different storage location:

```bash
bash data/download_data.sh /absolute/path/to/data
```

For local execution, pass the same existing directory to `bash data/setup_data_path.sh /absolute/path/to/data` before creating the link. For containers, change the data bind mount source to that directory. Alternatively, update the data-module paths directly. If the expected datasets are already present, the script skips downloading and rebuilds `All`.

### 3. Configure the Experiment

[benchmarks/base_configs/](benchmarks/base_configs/) contains the reusable YAML configurations. Experiment-specific CSVs in [benchmarks/experiments/](benchmarks/experiments/) select these configurations and apply overrides. The [best_models experiment](benchmarks/experiments/best_models/) runs the six selected model/dataset combinations using pretrained checkpoints; [full_benchmark/](benchmarks/experiments/full_benchmark/) contains the model-family and dataset experiments. See [the benchmark execution guide](benchmarks/README.md) to run either layout. The model-family examples below use `full_benchmark`.

| Configuration | Purpose |
| --- | --- |
| [models/](benchmarks/base_configs/models/) | Model definitions shared by the experiment configurations. |
| [models/train/](benchmarks/base_configs/models/train/) | Unsupervised diffusion training and generation: BioDiffusion, DiffWave, Diffusion-TS, and TS-LDM. Also includes `ts_ldm_vae.yaml` for autoencoder training. |
| [models/finetune/](benchmarks/base_configs/models/finetune/) | Supervised downstream HAR models: pretrained backbones, representation extraction, classification heads, losses, and metrics. Settings include diffusion timestep, extraction depth, and whether to freeze or fine-tune the backbone. |
| [data_modules/](benchmarks/base_configs/data_modules/) | Dataset paths, sensor channels, labels, input layout, batch sizes, transforms, and data selection. Includes separate configurations for pretraining, downstream evaluation, and the VAE's `All` dataset. |
| [pipelines/](benchmarks/base_configs/pipelines/) | Lightning trainer settings, GPU allocation, training duration, logging, checkpoint callbacks, and evaluation. The HAR pipelines are under `pipelines/har/`. |

The base data modules use the shared path configured above. For example:

```yaml
init_args:
  data_path: "/workspaces/data/daghar/standardized_view/KuHar/"
```

Pretrained checkpoint paths and experiment overrides may still refer to the original execution environment. Review them before running; the shared data path only covers dataset locations. Also check training limits (`max_steps`, `max_epochs`), batch sizes, and GPU settings against the resources available on your machine. Keep seeds and data partitions fixed when comparing results.

#### Experiment Definitions and Overrides

A dataset-specific experiment directory has the following structure:

```text
benchmarks/experiments/full_benchmark/<model-family>-representations-seed-<seed>/
└── seed-<seed>-<dataset>-finetunings/
    └── configs/
        ├── experiments.csv
        └── overrides/
            ├── models.csv
            ├── data_modules.csv
            └── pipelines.csv
```

`experiments.csv` defines the training and evaluation stages and their checkpoint dependencies. The override CSVs specify the settings to explore, such as representation timestep, encoder depth, frozen versus fine-tuned backbones, labeled samples per class, and training duration. The planner expands these combinations into executable commands.

The `model/name` and `pipeline/name` selectors must match the corresponding YAML filenames without their extensions.

#### Generative Pretraining and FID Checkpoint Selection

The generative pipelines are `train_biodiffusion.yaml`, `train_diffwave.yaml`, `train_diffusionts.yaml`, and `train_ts_ldm.yaml`. They configure checkpoint saving together with synthetic-data evaluation.

The repository's [SyntheticDataFIDCallback](diffusion/utils/synthetic_data_fid_callback.py) periodically generates synthetic time series and compares them with real training data using FID in a TS2Vec feature space. It repeats the evaluation with independently trained encoders, records the mean score and uncertainty in `synthetic_data_quality.csv`, and can produce a score plot. **Lower mean FID is better:** the checkpoint with the lowest `FID_score_mean` is copied to `checkpoints/best.ckpt` for use by subsequent stages.

The checkpoint-saving callback must run before FID evaluation and save the checkpoints at the evaluated steps. Keep their step schedules aligned; Diffusion-TS also uses `step_var_name: step_counter` in both callbacks. For training-only FID evaluation, keep validation and test data out of the training loader (`use_val_with_train=False`).

The supplied pipeline YAMLs currently reference `minerva.callback.synthetic_data_fid_callback.SyntheticDataFIDCallback`. To select the implementation included in this repository, use this callback class path in the relevant pipeline:

```yaml
class_path: diffusion.utils.synthetic_data_fid_callback.SyntheticDataFIDCallback
```

The downstream supervised pipeline, [train.yaml](benchmarks/base_configs/pipelines/har/train.yaml), monitors `val_loss`. FID selection applies to the diffusion pretraining stage.

#### TS-LDM Prerequisite: Train and Reuse the VAE

**Before running any dataset-specific TS-LDM experiment, train the VAE on `All` and configure its checkpoint in every TS-LDM experiment that will use it.** The trained autoencoder is shared across all six datasets; it does not need to be trained again for each dataset. This prerequisite applies to TS-LDM.

The VAE uses [train_ts_ldm_vae.yaml](benchmarks/base_configs/pipelines/har/train_ts_ldm_vae.yaml), which selects its best checkpoint by **validation reconstruction loss (`val_rec_loss`)**.

Use [benchmarks/train_ts_ldm_vae.sh](benchmarks/train_ts_ldm_vae.sh) to generate and execute the dedicated autoencoder plan. Before running it, update its `BASE_DIR` to the current experiment location:

```bash
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark/$BASE_EXP"
```

```bash
conda activate har_diff_env
bash benchmarks/train_ts_ldm_vae.sh
```

The script uses seed `42`, the `ts_ldm-representations-seed-42/seed-42-autoencoder-train` experiment, and one Ray worker with a full GPU. Check the dataset path in [the All data module](benchmarks/base_configs/data_modules/ts_ldm/for_autoencoder/all/train/config_0.yaml) before running. The selected checkpoint is saved at:

```text
benchmarks/experiments/full_benchmark/ts_ldm-representations-seed-42/
└── seed-42-autoencoder-train/logs/<execution-uid>/final/checkpoints/best.ckpt
```

After training finishes, edit **`configs/overrides/models.csv` in each dataset-specific TS-LDM experiment**. For example, the KuHAR configuration is [seed-42-KH-finetunings/configs/overrides/models.csv](benchmarks/experiments/full_benchmark/ts_ldm-representations-seed-42/seed-42-KH-finetunings/configs/overrides/models.csv).

Update the existing `ts_ldm,train,ts_ldm` row using this format, keeping the other override rows unchanged:

```csv
override_id,config,name,overrides
ts_ldm,train,ts_ldm,first_stage_model.ckpt_path='/absolute/path/to/repository/benchmarks/experiments/full_benchmark/ts_ldm-representations-seed-42/seed-42-autoencoder-train/logs/<execution-uid>/final/checkpoints/best.ckpt'
```

Replace the example path and `<execution-uid>` with the actual checkpoint produced by your VAE run. **`first_stage_model.ckpt_path` receives the filesystem path to the autoencoder checkpoint that TS-LDM loads for latent diffusion training.** Use the same checkpoint path in the `models.csv` files for `KH`, `MS`, `RW-thigh`, `RW-waist`, `UCI`, and `WISDM`, and in any separate TS-LDM pretraining experiment you execute. The VAE training script does not update these files automatically.

Once these paths are configured, run the dataset-specific experiments with `execute_experiment.sh` as described below, using `BASE_EXP="ts_ldm-representations-seed-${SEED}"`.

### 4. Execute One Model, Dataset, and Seed

[benchmarks/execute_experiment.sh](benchmarks/execute_experiment.sh) is an editable example. Set its experiment variables before running it:

```bash
SEED=42
DATASET="KH"
BASE_EXP="diffusionts-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark/$BASE_EXP"
```

| Variable | Meaning |
| --- | --- |
| `SEED` | Random seed passed to the planner and used in experiment directory names. The supplied experiment directories currently use seed `42`. |
| `DATASET` | Dataset to process: `KH`, `MS`, `RW-thigh`, `RW-waist`, `UCI`, or `WISDM`. |
| `BASE_EXP` | Model-family directory for the selected seed. Prefixes are `biodiffusion`, `diffwave-base`, `diffusionts`, and `ts_ldm`, followed by `-representations-seed-${SEED}`. |
| `SCRIPT_DIR` | Automatically resolved location of `benchmarks/`. |
| `BASE_DIR` | Path to `benchmarks/experiments/full_benchmark/${BASE_EXP}` for model-family experiments. |
| `PATH_EXP` | Derived path to the selected `seed-${SEED}-${DATASET}-finetunings` directory. |
| `NODE_IP`, `RAY_PORT` | Address of the local Ray head; the execution script currently uses port `6383`. |
| `RAY_TMP` | Temporary Ray directory under `/tmp`, named using the Slurm job ID or shell process ID. |

These are variables inside the script, not command-line arguments. Changing `SEED` requires a matching experiment directory and configuration files; the script does not create new experiment definitions.

With the environment active, run:

```bash
bash benchmarks/execute_experiment.sh
```

The script performs the following sequence:

1. Calls [execution_planner.py](benchmarks/scripts/execution_planner.py) with the selected experiment CSV, base configurations, and overrides. It writes `configs/generated_executions.csv` and sets the log version to `final`.
2. Starts a local Ray head with one GPU and `${SLURM_CPUS_PER_TASK:-32}` CPUs.
3. Calls [submit_it.py](benchmarks/scripts/submit_it.py) to execute the generated plan in checkpoint-dependency order. The example uses `-w 8`, reserving one eighth of the GPU per experiment; adjust this value to fit GPU memory.
4. Stops Ray and removes its temporary directory when the script exits.

For the default settings, the plan and run artifacts are stored under:

```text
benchmarks/experiments/full_benchmark/diffusionts-representations-seed-42/
└── seed-42-KH-finetunings/
    ├── configs/generated_executions.csv
    └── logs/<execution-uid>/final/
        ├── log.txt
        ├── checkpoints/
        └── ...
```

The plan can include diffusion pretraining, multiple supervised fine-tuning settings, and their evaluations. Preparing `All` does not automatically add VAE training to this dataset-specific plan; configure and run that prerequisite separately for TS-LDM. Each invocation regenerates `generated_executions.csv`, so preserve previous plans and results before rerunning the same configuration.

Repeat the execution step for each dataset and seed you want to compare.

### 5. Summarize and Collect the Results

After the dataset runs have finished, edit [benchmarks/summarize_experiments.sh](benchmarks/summarize_experiments.sh) so that `SEED`, `BASE_EXP`, and `BASE_DIR` match the experiments you executed. Its default dataset list covers all six datasets for that model family and seed. Update the old `BASE_DIR` in the script to include the experiment group, preserving the trailing slash:

```bash
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark/${BASE_EXP}/"
```

For the single `best_models` experiment, use the summarizer command in [the benchmark execution guide](benchmarks/README.md).

```bash
bash benchmarks/summarize_experiments.sh
```

The script first runs [summarizer.py](benchmarks/scripts/summarizer.py) on each dataset's `configs/generated_executions.csv`, reads the metric files from the run directories, and writes `configs/summary.csv`. It then calls [collect_results.py](benchmarks/scripts/collect_results.py) to consolidate those summaries into a single CSV.

Results are saved in a timestamped subdirectory of **`benchmarks/output/`**, created automatically. For DiffWave with seed 42, the result is:

```text
benchmarks/output/<YYYY-MM-DD_HH-MM-SS>/diffwave-base-representations-seed-42-results.csv
```

The collected table includes the model family, dataset, fine-tuning strategy, labeled-data setting, representation settings, and evaluation metric with its aggregated standard deviation. Each output file summarizes one model family and one seed across the six datasets. Run all six dataset plans before using this collection script.

## Citation

```bibtex
@article{vilca2026self,
  title={Self-Supervised Diffusion Model Representations for Smartphone Human Activity Recognition},
  author={Vilca, César Ernesto Achahui and Soto, Darlinne Hubert Palo and Reis, Marcelo da Silva and Rocha, Anderson and Boccato, Levy and Borin, Edson},
  journal={Preprint submitted to Elsevier / Hub for Artificial Intelligence and Cognitive Architectures (H.IAAC)},
  year={2026}
}
```
