# Training and reproducing benchmark results

Complete the [environment and dataset setup](../README.md#installation-and-datasets)
first. This guide covers training, fine-tuning, evaluation and result collection.
For model loading and feature extraction, **start with Torch Hub** in the
[main loading notebook, test_hubconf.ipynb](../test_hubconf.ipynb).
The [extended Hub guide](notebooks/diffusion-model-loading-examples.ipynb)
provides additional model-loading details.
For local checkpoint files and custom YAMLs, use the
[advanced adapter notebook](notebooks/diffusion-model-adapter-examples.ipynb).
Checkpoint downloads are documented in the
[checkpoint and model utilities guide](scripts/README.md).
Torch Hub loads models; the scripts in this guide still handle training and evaluation.

For synthetic signal generation with the four Hub-loaded models, see the
[generation notebook](notebooks/diffusion-synthetic-data-generation.ipynb).
Its sampler arguments follow the FID callbacks in `base_configs/pipelines/har/`.

The experiments are provided as two **seed-42 base configurations**:

| Experiment | Purpose |
| --- | --- |
| [full_benchmark-seed-42/](experiments/full_benchmark-seed-42/) | Run the complete benchmark: diffusion pretraining, representation extraction configurations, downstream fine-tuning and evaluation across the four models and six datasets. Includes the shared TS-LDM VAE experiment. |
| [best-models-seed-42/](experiments/best-models-seed-42/) | Run only the selected configurations found during the benchmark, using existing pretrained checkpoints. Includes one fine-tuning and evaluation pair for each model/dataset combination. |

The experiments reported in the paper were repeated with **three different
seeds: 42, 43 and 44**, as described in the
[main README](../README.md#summary-of-peak-results). The selected configurations
were identified from those experiments. These folders provide the configuration
base for one seed; reproducing the three-seed results requires separate runs for
all three seeds, following the steps below.

- [Before running](#before-running)
- [Reproduce the three seeds](#reproduce-the-three-seeds)
- [Run the Bash scripts](#run-the-bash-scripts)
- [Train TS-LDM's shared VAE](#train-ts-ldms-shared-vae)
- [Fine-tune downloaded checkpoints](#fine-tune-downloaded-checkpoints)
- [Run each stage manually](#run-each-stage-manually)
- [Checkpoint selection and outputs](#checkpoint-selection-and-outputs)

## Before running

Each dataset experiment under `full_benchmark-seed-42/`, and the combined
`best-models-seed-42/` experiment, has a `configs/experiments.csv` and
`configs/overrides/`:

| Configuration | Purpose |
| --- | --- |
| `experiments.csv` | Stages, model/data/pipeline selectors and checkpoint dependencies. |
| `overrides/models.csv` | Encoder settings, frozen versus full fine-tuning, classifier sizes and checkpoint paths. |
| `overrides/data_modules.csv` | Batch sizes, sample selection, data seeds and workers. |
| `overrides/pipelines.csv` | Training limits and other pipeline overrides. |
| [base_configs/models/train/](base_configs/models/train/) | Generative architectures and the TS-LDM VAE. |
| [base_configs/models/finetune/](base_configs/models/finetune/) | Encoders with supervised HAR heads, losses and metrics. |
| [base_configs/data_modules/](base_configs/data_modules/) | Dataset locations, input layout and transformations. |
| [base_configs/pipelines/har/](base_configs/pipelines/har/) | Lightning trainer, callbacks, logging and evaluation. |

Selectors such as `model/name` and `pipeline/name` match YAML filenames without
their extensions. The planner expands matching override rows into runs.

**Set the data paths before execution.** Update `init_args.data_path` in the
base data-module YAMLs used by your experiment, for example:

```yaml
init_args:
  data_path: "/absolute/path/to/data/daghar/standardized_view/KuHar/"
```

For the included Dev Container, use `/workspaces/HAR-Diffusion-Representations/data/daghar/standardized_view/`
as the dataset root. Data download does not update these configurations.
The VAE data module must point to `All/`.

Review checkpoint paths, epochs/steps, batch sizes and GPU memory requirements.
The supplied pipelines request a GPU. The selected model overrides contain
absolute checkpoint paths from the original environment; replace them with the
corresponding files in your environment before generating the execution plan.
A seed-42 configuration can reference a pretrained checkpoint selected from
another seed. Review the checkpoint metadata rather than assuming its training
seed from the experiment folder name.

## Reproduce the three seeds

Use the supplied folders for seed **42**. For seeds **43** and **44**, prepare a
separate copy of the chosen base configuration so each run retains its own
configuration, execution plan and results.

For each seed:

1. Set the intended seed in **all applicable
   `configs/overrides/data_modules.csv` rows**. For example, replace `seed=42`
   with `seed=43`, preserving the other overrides. In the full benchmark,
   update each selected dataset experiment, including its pretraining rows
   and the VAE data overrides when training the VAE.
2. Set `SEED` to the same value in the runner, or pass that value to the
   execution planner through `--seed`. **The planner's `--seed` does not
   replace explicit data-module seeds in the CSV files.**
3. Point the runner to that seed's configuration copy. The Bash examples below
   construct directory names from `SEED`; when using them for 43 or 44, rename
   the copied experiment, model-family and dataset directories accordingly.
4. **Regenerate `configs/generated_executions.csv` with the matching `--seed`
   before execution.** Inspect its commands to confirm both the execution seed
   and the data-module seed. Submit this newly generated plan, then summarize
   its results separately from the other seeds.

Changing only the folder name, only `SEED`, or only `data_modules.csv` is not
sufficient. Keep the three seeds' plans and logs separate; generating a new plan
in an existing location can overwrite its recorded execution statuses. Combine
the three runs when reporting mean and sample standard deviation, as in the
main README.

## Run the Bash scripts

Run these commands from the repository root with the environment active:

```bash
conda activate har_diff_env
```

The Bash scripts change into `benchmarks/` themselves. Their settings are
editable variables inside each script, not command-line arguments. Review and
set the variables below before running; existing script defaults may point to
other local paths or seeds.

### Run the full benchmark

In [run_experiment.sh](run_experiment.sh), select a model family, dataset and
seed, and set the base path to the corresponding full-benchmark configuration:

```bash
SEED=42
DATASET="KH"
BASE_EXP="diffwave-base-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark-seed-${SEED}/$BASE_EXP"
PATH_EXP="$BASE_DIR/seed-${SEED}-${DATASET}-finetunings"
```

| Setting | Choices |
| --- | --- |
| Model-family prefix | `diffwave-base`, `biodiffusion`, `diffusionts`, `ts_ldm` |
| Dataset directory code | `KH`, `MS`, `RW-thigh`, `RW-waist`, `UCI`, `WISDM` |

```bash
bash benchmarks/run_experiment.sh
```

The script generates `configs/generated_executions.csv`, starts a local Ray head
on port `6383` with one GPU and `${SLURM_CPUS_PER_TASK:-32}` CPUs, then submits
the plan with `-w 8`. Each task requests one eighth of a GPU. Adjust the worker
count for available memory. It stops Ray and removes its temporary Ray directory
on exit; use the manual commands below to connect to an existing cluster.

Run the VAE prerequisite below before TS-LDM pretraining. Repeat for the selected
model families, datasets and all three seeds to reproduce the complete benchmark.

### Run only the selected configurations

In [run_best_finetune_experiment.sh](run_best_finetune_experiment.sh), set:

```bash
SEED=42
BASE_DIR="$SCRIPT_DIR/experiments"
PATH_EXP="$BASE_DIR/best-models-seed-${SEED}"
```

Update the selected checkpoint paths first, then run:

```bash
bash benchmarks/run_best_finetune_experiment.sh
```

This uses the combined experiment for all four models and six datasets: 24
fine-tuning configurations and their 24 evaluations. It skips diffusion
pretraining and uses the settings in `configs/overrides/models.csv`.

### Collect results

For the full benchmark, set these variables in
[run_summarize_experiments.sh](run_summarize_experiments.sh) to match the runs:

```bash
SEED=42
BASE_EXP="diffwave-base-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark-seed-${SEED}/${BASE_EXP}/"
```

After all six datasets finish, run:

```bash
bash benchmarks/run_summarize_experiments.sh
```

For the selected configurations, set the same `SEED` in
[run_summarize_best_finetune_exp.sh](run_summarize_best_finetune_exp.sh) and run:

```bash
bash benchmarks/run_summarize_best_finetune_exp.sh
```

Both workflows produce per-experiment `configs/summary.csv` files and collected
results under `benchmarks/output/`. Summarize each seed's own execution plan.

## Train TS-LDM's shared VAE

Before training TS-LDM from scratch, train the VAE on the combined `All` dataset.
In [run_train_ts_ldm_vae.sh](run_train_ts_ldm_vae.sh), set the corresponding paths:

```bash
SEED=42
BASE_EXP="ts_ldm-representations-seed-${SEED}"
BASE_DIR="$SCRIPT_DIR/experiments/full_benchmark-seed-${SEED}/$BASE_EXP"
PATH_EXP="$BASE_DIR/seed-${SEED}-autoencoder-train"
```

Review its data-module seed and the
[All data module](base_configs/data_modules/ts_ldm/for_autoencoder/all/train/config_0.yaml),
then run:

```bash
bash benchmarks/run_train_ts_ldm_vae.sh
```

The script generates the VAE execution plan and starts a local Ray head on port
`6379`, using one worker requesting the full GPU. The
[VAE pipeline](base_configs/pipelines/har/train_ts_ldm_vae.yaml) selects its best
checkpoint by validation reconstruction loss, `val_rec_loss`.

Set that checkpoint in the `ts_ldm,train,ts_ldm` row of every dataset-specific
TS-LDM `configs/overrides/models.csv`:

```csv
override_id,config,name,overrides
ts_ldm,train,ts_ldm,first_stage_model.ckpt_path='/absolute/path/to/vae/best.ckpt'
```

Reuse the VAE across the six datasets for the corresponding run. The script does
not update those CSVs automatically. Fine-tuning an existing TS-LDM checkpoint
that already includes the VAE weights does not require training another VAE.

## Fine-tune downloaded checkpoints

Use the [checkpoint download command](scripts/README.md#download-all-checkpoints-from-the-command-line)
or the `CheckpointManager` API documented there. In
[the selected model overrides](experiments/best-models-seed-42/configs/overrides/models.csv),
replace each `backbone.ckpt_path` with the corresponding local pretrained file,
while preserving the selected encoder, adaptation and classifier settings.

For fixed pretrained inputs, the fine-tuning row has empty
`backbone/load_from_id` and `ckpt/resume=false`. Evaluation rows reference the
matching fine-tuning execution with `ckpt/resume=true`. Keep the original
pretrained files available because model initialization happens before restoring
the evaluation checkpoint. The override parser requires paths without spaces
or `=` characters.

The selected configurations use existing pretrained checkpoints. To repeat
pretraining as well, use `full_benchmark-seed-42/` as the base instead. Keep each
seed's pretrained and fine-tuned outputs identifiable when comparing runs.

## Run each stage manually

Start from the repository root, then keep subsequent commands in `benchmarks/`:

```bash
conda activate har_diff_env
cd benchmarks
export PYTHONPATH="$PWD:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
SEED=42

# Selected configurations with existing pretrained checkpoints.
EXPERIMENT_DIR="experiments/best-models-seed-42"
```

For the full benchmark, choose a model/dataset experiment instead:

```bash
EXPERIMENT_DIR="experiments/full_benchmark-seed-42/diffwave-base-representations-seed-42/seed-42-KH-finetunings"
```

For the shared TS-LDM VAE alone:

```bash
EXPERIMENT_DIR="experiments/full_benchmark-seed-42/ts_ldm-representations-seed-42/seed-42-autoencoder-train"
```

For seeds 43 or 44, select the prepared configuration copy and set `SEED` to the
matching value. Confirm its `data_modules.csv` seeds before planning.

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

Planning expands configurations and dependencies without starting training.
Inspect the generated commands and run count. Regenerate the plan after changing
seeds, overrides or paths. The planner does not verify that fixed checkpoint
files exist or match the architecture.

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

After evaluations finish:

```bash
python scripts/summarizer.py "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    --output_csv "$EXPERIMENT_DIR/configs/summary.csv"

mkdir -p output/results
python scripts/collect_results.py \
    --exp_path "$EXPERIMENT_DIR" \
    --output_path "output/results/selected-experiment-seed-${SEED}.csv"
```

This collects one experiment's summary. For a complete model family, first
summarize each of its six datasets, then collect them with:

```bash
BASE_EXP="diffwave-base-representations-seed-${SEED}"
BASE_DIR="experiments/full_benchmark-seed-${SEED}/${BASE_EXP}/"

python scripts/collect_results.py \
    --base_dir "$BASE_DIR" \
    --output_path "output/results/${BASE_EXP}-results.csv" \
    --seed "$SEED"
```

Keep the trailing slash in `BASE_DIR`. Here the collector's `--seed` selects
dataset directory names; it does not change the seed of recorded executions.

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
selects by `val_loss`; the VAE selects by `val_rec_loss`. Keep each seed's
configurations, generated plan, summaries and checkpoints with its results.
