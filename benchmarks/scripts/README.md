# Checkpoint and model utilities

Use [CheckpointManager](checkpoint_manager.py) to download checkpoint files and
[DiffusionModelAdapter](diffusion_model_adapter.py) to create models and encoders.

- [Published checkpoint selection](#published-checkpoint-selection)
- [Checkpoint catalog by model and stage](CHECKPOINTS.md)
- [Download all checkpoints from the command line](#download-all-checkpoints-from-the-command-line)
- [Download checkpoints from Python](#checkpoint-downloads)
- [Create models and encoders](#models-and-encoders)
- [Shared paths and plotting configuration](config/README.md)
- [Run benchmark experiments](../README.md)

Run the examples from the repository root with the repository available on
Python's import path. Checkpoint downloads require PyTorch and PyYAML; the model
adapter also requires the project's Minerva installation and its Lightning
and jsonargparse dependencies. For notebooks, see the
[import setup](config/README.md#imports-from-notebooks).

Use model and checkpoint IDs exactly as written in the registry, such as
`diffwave` and `diffwave-base-kh-pretrained`. Registered downloads need populated
URLs; local checkpoints and `pretrained=False` can be used without downloading.

## Published checkpoint selection

Checkpoints are published in [Zenodo record 23174382](https://zenodo.org/records/23174382):

- **25 pretrained checkpoints:** four diffusion techniques across six datasets,
  plus the shared TS-LDM VAE.
- **24 finetuned checkpoints in total:** six per technique, one per dataset, selected by the
  best individual downstream accuracy across all evaluated configurations and
  the three seeds **42, 43, and 44**. The selected seed can differ for each pair.

Finetuned checkpoint IDs encode encoder depth as a percentage, for example
`diffwave-rw-waist-t99-enc50-single-full-finetuned`. The `filename` field records
the remote filename, which may differ from the ID. Existing pretrained IDs are
preserved, such as `diffwave-base-kh-pretrained`.

See the [checkpoint catalog](CHECKPOINTS.md) for all currently registered IDs,
grouped by model and training stage, with their configuration and download links.

### Finetuning configuration fields

| Field | Meaning |
| --- | --- |
| `stage` | `pretrained` or `finetuned`; both frozen-encoder and full-finetuning checkpoints use `finetuned`. |
| `freeze_backbone` | `true` means the encoder parameters were frozen while training the classifier; `false` means full finetuning. |
| `timestep_label` | The timestep encoded in the filename, such as `99` in `t99`. |
| `diffusion_timestep` | Effective integer timestep from the source experiment override. |
| `encoder_depth_percent` | Relative encoder depth: 25, 50, 75, or 100. |
| `target_block` | Actual block index for the model, using the mapping below. |
| `pass_strategy` | `single` or `double`. |
| `fc_input_dim` | Classifier input width; the provided checkpoints use an MLP with dimensions `[fc_input_dim, 128, 6]`. |
| `flatten` | Whether to flatten the encoder features for the classifier. |

The `encN` token gives the encoder depth percentage; `target_block` uses the native block number.
Mappings come from [constants.py](config/constants.py):

| Model | enc25 (25%) | enc50 (50%) | enc75 (75%) | enc100 (100%) |
| --- | ---: | ---: | ---: | ---: |
| DiffWave | 7 | 14 | 22 | 29 |
| BioDiffusion | 1 | 2 | 3 | 4 |
| DiffusionTS | 1 | 2 | 3 | 4 |
| TS-LDM | 3 | 6 | 9 | 11 |

For example, `diffwave-rw-waist-t99-enc50-single-full-finetuned` specifies
`diffusion_timestep: 99`, `target_block: 14`, `pass_strategy: single`, and
`freeze_backbone: false`.

Some historical `t0` filenames represent an effective timestep of `1` in their
source overrides. The registry preserves both `timestep_label: 0` and
`diffusion_timestep: 1` for those entries instead of inferring the runtime value
solely from the name. Checkpoint state dictionaries do not store these settings.

`config_path` points to a **base YAML template**. `CheckpointManager` downloads
files and returns that path. `DiffusionModelAdapter` applies the registered
finetuning settings, builds the supervised model, and restores the full checkpoint
strictly. `get_encoder()` returns its backbone, preserving both trained passes
when `pass_strategy` is `double`, without returning the classifier.

## Download all checkpoints from the command line

From the repository root, with PyTorch and PyYAML available:

```bash
python benchmarks/download_checkpoints.py
```

[download_checkpoints.py](../download_checkpoints.py) uses `CheckpointManager`
to attempt every checkpoint in every registered model, including the TS-LDM
VAE. By default it writes to this repository's `benchmarks/checkpoints/`,
independently of the working directory:

```text
benchmarks/checkpoints/
├── diffwave/
│   ├── diffwave-base-kh-pretrained.ckpt
│   └── ...
├── biodiffusion/
├── diffusionts/
├── ts_ldm/
└── ts_ldm_vae/
    └── ts_ldm_vae-all-pretrained.ckpt
```

Use a different output root or registry:

```bash
python benchmarks/download_checkpoints.py \
    --output-dir /absolute/path/to/checkpoints \
    --registry-path benchmarks/scripts/config/models.yaml \
    --no-progress
```

`--output-dir` receives the parent directory; each model gets a subdirectory.
`--no-progress` hides progress bars. See all options with:

```bash
python benchmarks/download_checkpoints.py --help
```

The downloader reuses cached files, checks configured hashes and tries alternative
sources through the manager. It continues to other checkpoints after a failure,
reports each failed ID, and exits with status `1` if any checkpoint failed
(`0` when all succeeded). Rerunning reuses completed files.

This command explicitly uses `benchmarks/checkpoints/`; the Python manager
used without `output_dir` uses the Torch Hub cache instead. To reuse these
downloaded files with the adapter, set
`output_dir="benchmarks/checkpoints/diffwave"` for a DiffWave checkpoint ID,
or supply local configuration and checkpoint paths.

For training with these files, follow the
[benchmark checkpoint setup](../README.md#fine-tune-downloaded-checkpoints).
The downloader does not modify experiment CSVs.

## Checkpoint downloads

[config/models.yaml](config/models.yaml) groups checkpoints by model and checkpoint ID. Each checkpoint
defines its dataset, stage, availability, model configuration path, optional
SHA-256 hash, and ordered download sources. Finetuned entries additionally record
the settings described above. Relative configuration paths resolve from the
project root, including when using a custom registry.

```python
from benchmarks.scripts.checkpoint_manager import CheckpointManager

manager = CheckpointManager()  # Defaults to config/models.yaml.
# manager = CheckpointManager(registry_path="my_models.yaml", progress=False)

config_path, checkpoint_path = manager.download(
    "diffwave", "diffwave-base-kh-pretrained"
)
selected = manager.download_many(
    "diffwave",
    ["diffwave-base-kh-pretrained", "diffwave-base-ms-pretrained"],
)
all_paths = manager.download_all("diffwave", output_dir="checkpoints/diffwave")

# Finetuned checkpoint: downloads the weights and returns its base YAML path.
finetuned_paths = manager.download(
    "diffwave", "diffwave-rw-waist-t99-enc50-single-full-finetuned"
)
```

`download` returns `CheckpointPaths(config_path, checkpoint_path)`, containing
two absolute `Path` objects. `download_many` and `download_all` return dictionaries
mapping checkpoint IDs to those results.

Without `output_dir`, files are cached under
`<torch.hub.get_dir()>/checkpoints/<model>/<checkpoint_id>.ckpt`.
This is persistent cache storage; files are not automatically deleted.
An explicit output directory is used directly, relative to the current working
directory if needed. Existing checkpoints are reused; when `sha256` is set,
cached files are checked and corrupt files are downloaded again.

Downloads use `torch.hub.download_url_to_file`, skip empty URLs, and try sources
in registry order on download or hash failures. Missing URLs raise `ValueError`;
exhausted sources raise `RuntimeError` with the provider errors. Batch downloads
stop at the first failed checkpoint, preserving completed files for reuse.
The manager only downloads files; it does not load weights or instantiate models.

## Models and encoders

`DiffusionModelAdapter` builds the model class declared in a YAML configuration.
It uses Minerva's `instantiate_cls` for nested configurations and
`FromPretrained` for strict checkpoint loading. No Trainer is created.
Pretrained checkpoints build a generative model; finetuned checkpoints build the
supervised model and its head before the restored encoder can be extracted.

The following examples use pretrained generative checkpoints.

```python
from benchmarks.scripts.diffusion_model_adapter import DiffusionModelAdapter

# Registered checkpoint; requires a published URL in models.yaml.
adapter = DiffusionModelAdapter(
    "diffwave",
    checkpoint_id="diffwave-base-kh-pretrained",
    device="auto",
)
model = adapter.get_model()
encoder = adapter.get_encoder(
    diffusion_timestep=10, target_block=14, pass_strategy="single",
)

# Local configuration and weights.
adapter = DiffusionModelAdapter(
    "diffwave",
    config_path="benchmarks/base_configs/models/train/diffwave_base.yaml",
    checkpoint_path="/path/to/model.ckpt",
    device="cpu",
)

# Architecture only: no download or checkpoint loading.
adapter = DiffusionModelAdapter("diffusionts", pretrained=False)
model = adapter.get_model()
```

### Load an encoder by checkpoint ID

Provide the model name once and the checkpoint ID to `get_encoder()`:

```python
adapter = DiffusionModelAdapter("diffwave", device="auto")
encoder = adapter.get_encoder(
    checkpoint_id="diffwave-rw-waist-t99-enc50-single-full-finetuned"
)
# Uses registry settings: timestep=99, target_block=14, single pass.
```

With no constructor paths or ID and `pretrained=True`, model construction and
downloads are deferred until this call. An explicit `get_encoder(checkpoint_id=...)`
loads that checkpoint's weights, even if the adapter was initially constructed
with `pretrained=False`. It uses the adapter's registry, cache directory, device,
`eval_mode`, and `weights_only` settings. Selecting another ID does not replace
the adapter's original model; a deferred adapter has no `get_model()` result.

For a finetuned ID, omit timestep, block, and pass strategy to use the registered
values. You may explicitly supply matching values; a conflict raises `ValueError`
**before any download**. `None` means unspecified. For example:

```python
encoder = adapter.get_encoder(
    checkpoint_id="diffwave-rw-waist-t99-enc50-single-full-finetuned",
    diffusion_timestep=99,
    target_block=14,
    pass_strategy="single",
)
# target_block=2 or pass_strategy="double" would raise ValueError.
```

The ID must belong to the selected model. A historical filename containing `t0`
may register `diffusion_timestep: 1`; the effective registered value is authoritative.
Pretrained IDs generally have no fixed extraction settings, so custom values are
allowed; unspecified values retain defaults `0`, `None`, and `single`.

To retain both the complete supervised classifier and its encoder, pass the
finetuned ID to the constructor instead:

```python
adapter = DiffusionModelAdapter(
    "diffwave", checkpoint_id="diffwave-rw-waist-t99-enc50-single-full-finetuned"
)
classifier = adapter.get_model()
```

The constructor accepts these optional controls:

| Parameter | Behavior |
| --- | --- |
| `pretrained=True` | Loads constructor-specified weights strictly, or defers loading when no paths/ID are supplied. `False` builds the architecture without weights; an explicit later `get_encoder(checkpoint_id=...)` loads the requested weights. |
| `device="cpu"` | Any PyTorch device such as `"cuda:0"`; `"auto"` selects CUDA when available, otherwise CPU. Inputs must be on the same device. |
| `eval_mode=True` | Calls `eval()` for inference. Set to `False` to retain constructor training modes. Gradients are not disabled or frozen. |
| `registry_path` | Defaults to `config/models.yaml`. Also supplies model type metadata for encoder eligibility. |
| `output_dir=None` | Passed to `CheckpointManager` for registered downloads. |
| `weights_only=True` | Passed to Minerva's loader. Set to `False` only for trusted legacy checkpoints that require non-weight pickle objects. |

Use either `checkpoint_id` or local paths. With `pretrained=False`, an ID only
selects its YAML; supplied checkpoint paths are ignored. With `pretrained=False` and neither a YAML nor an
ID, the first checkpoint entry supplies the model's fixed configuration.
Local relative paths resolve from the working directory; registry configuration
paths resolve from the project root.

`get_model()` returns the same YAML-defined PyTorch/Lightning instance on every
call, and raises `ValueError` if construction was deferred. A complete checkpoint must match that architecture, including nested
modules such as TS-LDM's VAE. Nested `FromPretrained` wrappers are unwrapped during
construction so an unrelated VAE path cannot override or block loading the
selected full checkpoint. Both Lightning `state_dict` checkpoints and raw state
dictionaries are accepted by Minerva. Missing or incompatible weights raise
`ValueError` with the original loading details.

`get_encoder()` supports registered models of type `diffusion` with known
DiffWave, BioDiffusion, DiffusionTS or TS-LDM architectures. Unsupported types
(including `ts_ldm_vae`) and incompatible architectures raise
`NotImplementedError`. The returned object is the native Minerva encoder,
with no classifier and no extra flattening. `target_block` uses native indexing;
`pass_strategy` accepts `"single"` or `"double"`.

For pretrained models, DiffWave, BioDiffusion and TS-LDM encoders share the model's backbone, so training
or changing that backbone also affects `get_model()`. DiffusionTS is constructed
from the YAML Transformer's parameters and receives a separate copy of its
current weights. For double pass, its additional layers are copied after loading
weights. These are the Transformer's `model.*` weights, as in the finetuning YAML,
not the EMA shadow weights.

