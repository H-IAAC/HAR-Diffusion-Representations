# Training and reproducing benchmark results

Complete the [environment and dataset setup](../README.md#installation-and-datasets)
first. This guide covers training, fine-tuning, evaluation and result collection.
For checkpoint downloads or Python model/encoder access, use the
[checkpoint and model utilities guide](scripts/README.md).

- [Before running](#before-running)
- [Run the Bash scripts](#run-the-bash-scripts)
- [Train TS-LDM's shared VAE](#train-ts-ldms-shared-vae)
- [Fine-tune downloaded checkpoints](#fine-tune-downloaded-checkpoints)
- [Run each stage manually](#run-each-stage-manually)
- [Checkpoint selection and outputs](#checkpoint-selection-and-outputs)

## Before running

The experiment CSV selects the workflow:

| Experiment | Workflow |
| --- | --- |
| [full_benchmark/](experiments/full_benchmark/) dataset experiments | Diffusion pretraining from scratch, downstream fine-tuning and evaluation. |
| [TS-LDM autoencoder experiment](experiments/full_benchmark/ts_ldm-representations-seed-42/seed-42-autoencoder-train/) | Train one VAE on the combined `All` dataset. |
| [best_models/](experiments/best_models/) | Six selected model/dataset fine-tunings and six evaluations from existing pretrained checkpoints. |

Each experiment has a `configs/experiments.csv` and `configs/overrides/`:

| Configuration | Purpose |
| --- | --- |
| `experiments.csv` | Stages, model/data/pipeline selectors and checkpoint dependencies. |
| `overrides/models.csv` | Encoder settings, frozen versus full fine-tuning, classifier sizes and fixed checkpoint paths. |
| `overrides/data_modules.csv` | Batch sizes, sample selection, data seeds and workers. |
| `overrides/pipelines.csv` | Training limits and other pipeline overrides. |
| [base_configs/models/train/](base_configs/models/train/) | Generative architectures and the TS-LDM VAE. |
| [base_configs/models/finetune/](base_configs/models/finetune/) | Encoders with supervised HAR heads, losses and metrics. |
| [base_configs/data_modules/](base_configs/data_modules/) | Dataset locations, input layout and transformations. |
| [base_configs/pipelines/har/](base_configs/pipelines/har/) | Lightning trainer, callbacks, logging and evaluation. |

Selectors such as `model/name` and `pipeline/name` match YAML filenames without
their extensions. The planner expands matching override rows into runs.

**Set the data paths before execution.** Current data-module YAMLs contain
absolute paths from the original workstation. Update `init_args.data_path` in
the configurations used by your experiment, for example:

```yaml
init_args:
  data_path: "/absolute/path/to/data/daghar/standardized_view/KuHar/"
```

For the included Dev Container, use `/workspaces/data/daghar/standardized_view/`
as the dataset root. Data download does not update these configurations.
The VAE data module must point to `All/`.

Review checkpoint paths, epochs/steps, batch sizes and GPU memory requirements.
The supplied pipelines request a GPU. Keep data partitions and seeds fixed;
the planner's `--seed` does not replace explicit seeds in the data override CSVs.
The supplied experiment directories use seed `42`; other seeds require matching
experiment definitions.

## Run the Bash scripts

Run these commands from the repository root with the environment active:

```bash
conda activate har_diff_env
```

The Bash scripts change into `benchmarks/` themselves. Their experiment settings
are editable variables inside each script, not command-line arguments.

### Train and evaluate one model and dataset

Edit [run_experiment.sh](run_experiment.sh) to select a model family and dataset:

```bash
SEED=42
DATASET="KH"
BASE_EXP="diffwave-base-representations-seed-${SEED}"
```

| Setting | Choices |
| --- | --- |
| Model-family prefix | `diffwave-base`, `biodiffusion`, `diffusionts`, `ts_ldm` |
| Dataset directory code | `KH`, `MS`, `RW-thigh`, `RW-waist`, `UCI`, `WISDM` |

The default script selects DiffusionTS/KH/42. Its `BASE_DIR` points to
`experiments/full_benchmark/$BASE_EXP`, and `PATH_EXP` selects
`seed-${SEED}-${DATASET}-finetunings`.

```bash
bash benchmarks/run_experiment.sh
```

The script generates `configs/generated_executions.csv`, starts a local Ray head
on port `6383` with one GPU and `${SLURM_CPUS_PER_TASK:-32}` CPUs, then submits
the plan with `-w 8`. Each task requests one eighth of a GPU. Adjust the worker
count for available memory. Set `CUDA_VISIBLE_DEVICES` before launching the
script if you need to select a particular GPU; keep an existing Slurm allocation's
device selection when applicable.

It stops Ray and removes its temporary Ray directory on exit. The script manages
a local Ray session; use the manual commands to connect to an existing cluster.

Run the VAE prerequisite below before TS-LDM pretraining. Repeat the dataset
script for every dataset/model family you want to reproduce.

For the single `best_models` experiment, first configure the
[downloaded checkpoint paths](#fine-tune-downloaded-checkpoints), then change
these two lines in `run_experiment.sh`:

```bash
BASE_DIR="$SCRIPT_DIR/experiments/best_models"
PATH_EXP="$BASE_DIR"
```

Run the same Bash command. This selects the combined experiment instead of a
dataset subdirectory; `DATASET` and `BASE_EXP` no longer select its contents.
The manual workflow below also supports this experiment without editing a runner.

### Collect the full benchmark results

After all six dataset runs for a model family finish, edit
[run_summarize_experiments.sh](run_summarize_experiments.sh) to match their
`SEED` and `BASE_EXP`, then run:

```bash
bash benchmarks/run_summarize_experiments.sh
```

This script writes each dataset's `configs/summary.csv` and combines all six
summaries into:

```text
benchmarks/output/<YYYY-MM-DD_HH-MM-SS>.<random-suffix>/<BASE_EXP>-results.csv
```

It defaults to the DiffWave family and seed 42, so align it with the training
script if you ran another model. It expects the six dataset directories in
`full_benchmark`; summarize `best_models` with the manual summarizer command.

## Train TS-LDM's shared VAE

Before training TS-LDM from scratch, train the VAE once on `All`:

```bash
bash benchmarks/run_train_ts_ldm_vae.sh
```

[run_train_ts_ldm_vae.sh](run_train_ts_ldm_vae.sh) uses the dedicated
`ts_ldm-representations-seed-42/seed-42-autoencoder-train` experiment under
`full_benchmark`. It starts a local Ray head on port `6379` and trains with
one worker requesting the full GPU. Review the
[All data module](base_configs/data_modules/ts_ldm/for_autoencoder/all/train/config_0.yaml)
first.

The [VAE pipeline](base_configs/pipelines/har/train_ts_ldm_vae.yaml) selects its
best checkpoint by validation reconstruction loss, `val_rec_loss`:

```text
benchmarks/experiments/full_benchmark/ts_ldm-representations-seed-42/
└── seed-42-autoencoder-train/logs/<execution-uid>/final/checkpoints/best.ckpt
```

Set this checkpoint in every dataset-specific TS-LDM
`configs/overrides/models.csv`, updating the existing `ts_ldm,train,ts_ldm` row:

```csv
override_id,config,name,overrides
ts_ldm,train,ts_ldm,first_stage_model.ckpt_path='/absolute/path/to/vae/best.ckpt'
```

See the [KH overrides](experiments/full_benchmark/ts_ldm-representations-seed-42/seed-42-KH-finetunings/configs/overrides/models.csv)
for the current row. Reuse the same VAE for KH, MS, RW-thigh, RW-waist, UCI and
WISDM. The script does not update those CSVs automatically. A downloaded VAE can
also supply this path.

This prerequisite applies to latent diffusion pretraining. Fine-tuning an
already trained TS-LDM checkpoint that includes the VAE weights does not require
training another autoencoder.

## Use downloaded checkpoints

Use the [checkpoint download command](scripts/README.md#download-all-checkpoints-from-the-command-line)
or the `CheckpointManager` API documented there. The command saves weights in
`benchmarks/checkpoints/<model>/<checkpoint_id>.ckpt`.
URLs in the default registry are currently `null`; populate them or provide
existing local weights before running pretrained experiments.

[best_models/configs/overrides/models.csv](experiments/best_models/configs/overrides/models.csv)
currently uses flat checkpoint paths. **Update its six `backbone.ckpt_path`
values to the actual files.** For the downloader's default layout, use the
following paths relative to `benchmarks/`:

| Dataset | Model | `backbone.ckpt_path` |
| --- | --- | --- |
| KuHAR | DiffWave | `checkpoints/diffwave/diffwave-base-kh-pretrained.ckpt` |
| MotionSense | BioDiffusion | `checkpoints/biodiffusion/biodiffusion-ms-pretrained.ckpt` |
| RealWorld-Thigh | BioDiffusion | `checkpoints/biodiffusion/biodiffusion-rw-thigh-pretrained.ckpt` |
| RealWorld-Waist | TS-LDM | `checkpoints/ts_ldm/ts_ldm-rw-waist-pretrained.ckpt` |
| UCI-HAR | BioDiffusion | `checkpoints/biodiffusion/biodiffusion-uci-pretrained.ckpt` |
| WISDM | BioDiffusion | `checkpoints/biodiffusion/biodiffusion-wisdm-pretrained.ckpt` |

For example, preserve the other overrides in the MotionSense row and replace
its path with:

```text
backbone.ckpt_path=checkpoints/biodiffusion/biodiffusion-ms-pretrained.ckpt
```

Absolute checkpoint paths also work. The override parser requires paths without
spaces or `=` characters. Keep input checkpoints outside run log directories,
because the submitter manages their output checkpoint directories.

For fixed pretrained inputs, the fine-tuning row has empty
`backbone/load_from_id` and `ckpt/resume=false`. Evaluation rows reference the
matching fine-tuning execution with `ckpt/resume=true`; keep the original
pretrained files available because model initialization happens before restoring
the evaluation checkpoint.

To adapt a `full_benchmark` experiment to existing weights, remove its pretraining
row, clear the fine-tuning row's `backbone/load_from_id`, set
`ckpt/resume=false`, and supply `backbone.ckpt_path` in each applicable model
override. Preserve the evaluation dependencies and regenerate the execution plan.
Merely setting a fixed path while retaining a pretraining dependency does not
skip pretraining.

The supplied BioDiffusion double-pass configurations require a working native
encoder in Minerva. The tested installation has a `get_init_config()` issue;
see [encoder limitations](scripts/README.md#models-and-encoders). Use a Minerva
version with that issue resolved to reproduce those configurations.

## Run each stage manually

Start from the repository root, then keep subsequent commands in `benchmarks/`:

```bash
conda activate har_diff_env
cd benchmarks
export PYTHONPATH="$PWD:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
SEED=42

# Existing pretrained weights: six fine-tunings and six evaluations.
EXPERIMENT_DIR="experiments/best_models"
```

For pretraining from scratch, choose a dataset experiment instead:

```bash
EXPERIMENT_DIR="experiments/full_benchmark/diffwave-base-representations-seed-42/seed-42-KH-finetunings"
```

For the shared TS-LDM VAE alone, choose:

```bash
EXPERIMENT_DIR="experiments/full_benchmark/ts_ldm-representations-seed-42/seed-42-autoencoder-train"
```

Choose one `EXPERIMENT_DIR` and use it throughout the steps below.

### Generate the execution plan

```bash
python scripts/execution_planner.py \
    --executions_path "$EXPERIMENT_DIR/configs/experiments.csv" \
    --base_configs_path base_configs/ \
    --overrides_path "$EXPERIMENT_DIR/configs/overrides/" \
    --db_file "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    --log_dir "$EXPERIMENT_DIR/logs/" \
    --seed "$SEED" \
    --version_name final
```

Planning expands the CSVs and dependencies without starting training. Inspect
the generated commands and run count. The planner does not verify that fixed
checkpoint files exist or match the architecture. Regenerate after configuration
changes; preserve previous plans and results first because generation resets
recorded execution statuses.

### Execute the plan

```bash
python scripts/submit_it.py "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    -w 1 --use-ray
```

The submitter requires `--use-ray`. Its default address calls `ray.init()`;
use `--ray-address <address>` for a specific existing cluster. With `-w 1`,
each task requests one GPU. More workers divide one GPU among concurrent tasks.
Executions run by dependency depth; completed executions are skipped unless
`--force` is passed.

### Summarize and collect

Summarize the selected plan after its evaluations finish:

```bash
python scripts/summarizer.py "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    --output_csv "$EXPERIMENT_DIR/configs/summary.csv"
```

For `best_models`, this is the summary for all six model/dataset selections.
For a full model family, first produce a summary for each of its six datasets,
then collect them (keep the trailing slash in `BASE_DIR`):

```bash
BASE_EXP="diffwave-base-representations-seed-${SEED}"
BASE_DIR="experiments/full_benchmark/${BASE_EXP}/"
mkdir -p output
OUTPUT_DIR=$(mktemp -d "output/$(date +%Y-%m-%d_%H-%M-%S).XXXXXX")

python scripts/collect_results.py \
    --base_dir "$BASE_DIR" \
    --output_path "$OUTPUT_DIR/${BASE_EXP}-results.csv" \
    --seed "$SEED"
```

The collector expects six dataset subdirectories and is not the collector for
the single `best_models` layout. Its output includes model, dataset, adaptation
settings and aggregated metrics.

## Checkpoint selection and outputs

Run artifacts are stored under the selected experiment:

```text
<EXPERIMENT_DIR>/
├── configs/
│   ├── generated_executions.csv
│   └── summary.csv
└── logs/<execution-uid>/final/
    ├── log.txt
    └── checkpoints/
        └── best.ckpt
```

The diffusion pipelines use Minerva's
`minerva.callback.synthetic_data_fid_callback.SyntheticDataFIDCallback` to
evaluate generated time series in a TS2Vec feature space. It records
`synthetic_data_quality.csv` and selects the lowest `FID_score_mean` as
`checkpoints/best.ckpt`. Keep checkpoint-saving callbacks before FID evaluation
and align their step schedules. DiffusionTS uses `step_var_name: step_counter`.
Training-only FID requires `use_val_with_train=False`.

The supervised [training pipeline](base_configs/pipelines/har/train.yaml)
selects by `val_loss`; the VAE selects by `val_rec_loss`. Checkpoint files are
outputs of the selected stages, not part of dataset preparation.
