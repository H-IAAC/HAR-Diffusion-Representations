# Running benchmark experiments

Use the existing planner, Ray submitter, and summarizer to run any experiment directory containing `configs/experiments.csv` and `configs/overrides/`. The [main README](../README.md) covers environment installation and dataset preparation.

## Choose an experiment

Activate `har_diff_env` and run the following from the repository root:

```bash
conda activate har_diff_env
cd benchmarks
export PYTHONPATH="$PWD:$PWD/../diffusion:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"

EXPERIMENT_DIR="experiments/best_models"
SEED=42
```

Set `EXPERIMENT_DIR` to the directory containing the experiment's `configs/` folder. For example, to select one dataset experiment from the full benchmark:

```bash
EXPERIMENT_DIR="experiments/full_benchmark/biodiffusion-representations-seed-42/seed-42-MS-finetunings"
```

Keep all subsequent commands in `benchmarks/`. Match `SEED` with the experiment's configuration, including any explicit seeds in data overrides; the planner's `--seed` does not rewrite those CSV values.

## Review the configuration

Each experiment uses the following files:

| File | Purpose |
| --- | --- |
| `configs/experiments.csv` | Selects models, datasets, stages, and checkpoint dependencies. |
| `configs/overrides/models.csv` | Sets representation parameters, fine-tuning strategy, and fixed checkpoint paths when used. |
| `configs/overrides/data_modules.csv` | Sets data selection, batch sizes, workers, and data seeds. |
| `configs/overrides/pipelines.csv` | Overrides trainer settings such as epoch limits. |

The CSV selectors refer to YAML files under [base_configs/](base_configs/). Review dataset paths, checkpoint paths, and GPU requirements before execution. A plan may include pretraining, fine-tuning, evaluation, or other stages; the selected CSV defines the workflow.

For an existing pretrained backbone, set its path directly in the corresponding `models.csv` override:

```text
backbone.ckpt_path=checkpoints/biodiffusion-ms-pretrained.ckpt
```

Change this value to the correct file for that model and dataset. Relative paths are resolved from the execution working directory (`benchmarks/` in this guide); absolute paths also work. The current override parser requires paths without spaces or `=` characters. For fixed-checkpoint fine-tuning, leave `backbone/load_from_id` empty and `ckpt/resume` false. A dependency in `backbone/load_from_id` instead tells the planner to obtain a checkpoint from another execution.

Evaluations can restore their corresponding fine-tuned checkpoint through `backbone/load_from_id` with `ckpt/resume=true`. Keep fixed pretrained inputs available for evaluation too: the model is initialized before the evaluation checkpoint is restored. Store those inputs outside the execution log directories managed by the submitter.

## Generate the execution plan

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

This expands the configurations and checkpoint dependencies into executable commands without starting training. Review `configs/generated_executions.csv` and the reported number of executions. The planner does not check that fixed checkpoint files exist or that their weights are compatible; model loading performs those checks.

Regenerate the plan after changing configurations or checkpoint paths. Preserve previous plans and results first: generation resets the recorded execution statuses.

## Execute the plan

```bash
python scripts/submit_it.py "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    -w 1 --use-ray
```

The current submitter requires `--use-ray`. With the default address it calls `ray.init()`; add `--ray-address <address>` to connect to a specific existing cluster. With `-w 1`, each task requests one GPU. Increasing the worker count divides one GPU among concurrent tasks, so choose a value that fits GPU memory.

Executions are scheduled by dependency depth. Completed executions are skipped unless `--force` is supplied. Logs and output checkpoints are stored under:

```text
<EXPERIMENT_DIR>/logs/<execution-uid>/final/
├── log.txt
└── checkpoints/
    └── best.ckpt
```

## Summarize the results

After execution, summarize the same plan:

```bash
python scripts/summarizer.py "$EXPERIMENT_DIR/configs/generated_executions.csv" \
    --output_csv "$EXPERIMENT_DIR/configs/summary.csv"
```

## Models in best_models

[experiments/best_models/](experiments/best_models/) contains one experiment with **six fine-tunings and six evaluations**, using pretrained checkpoints. Its selected models are **DiffWave, BioDiffusion, and TS-LDM (Latent Diffusion)**:

| Dataset | Model | Default checkpoint under `benchmarks/checkpoints/` |
| --- | --- | --- |
| KuHAR | DiffWave | `diffwave-kh-pretrained.ckpt` |
| MotionSense | BioDiffusion | `biodiffusion-ms-pretrained.ckpt` |
| RealWorld-Thigh | BioDiffusion | `biodiffusion-rw-thigh-pretrained.ckpt` |
| RealWorld-Waist | TS-LDM | `ts_ldm-rw-waist-pretrained.ckpt` |
| UCI-HAR | BioDiffusion | `biodiffusion-uci-pretrained.ckpt` |
| WISDM | BioDiffusion | `biodiffusion-wisdm-pretrained.ckpt` |

**Update each `backbone.ckpt_path` directly in [best_models/configs/overrides/models.csv](experiments/best_models/configs/overrides/models.csv) before running.** The TS-LDM checkpoint must include its autoencoder weights; this experiment does not train a separate VAE.

