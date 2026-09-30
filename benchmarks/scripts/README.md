# Checkpoint and model utilities

Use [CheckpointManager](checkpoint_manager.py) to download checkpoint files and
[DiffusionModelAdapter](diffusion_model_adapter.py) to create models and encoders.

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

**The default registry currently contains `null` URLs.** Populate real direct
download URLs, or pass a populated registry, before downloading. Missing URLs
are reported as failures rather than silently skipped.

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
defines its dataset, stage, model configuration path, optional SHA-256 hash,
and ordered download sources. URLs are currently `null`; add direct file URLs
before downloading. Relative configuration paths resolve from the project root,
including when using a custom registry.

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
`FromPretrained` for checkpoint loading. No Trainer or supervised head is created.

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

The constructor accepts these optional controls:

| Parameter | Behavior |
| --- | --- |
| `pretrained=True` | Requires an ID or checkpoint path and loads weights strictly. Set to `False` to skip all weight loading, including nested YAML loaders. |
| `device="cpu"` | Any PyTorch device such as `"cuda:0"`; `"auto"` selects CUDA when available, otherwise CPU. Inputs must be on the same device. |
| `eval_mode=True` | Calls `eval()` for inference. Set to `False` to retain constructor training modes. Gradients are not disabled or frozen. |
| `registry_path` | Defaults to `config/models.yaml`. Also supplies model type metadata for encoder eligibility. |
| `output_dir=None` | Passed to `CheckpointManager` for registered downloads. |
| `weights_only=True` | Passed to Minerva's loader. Set to `False` only for trusted legacy checkpoints that require non-weight pickle objects. |

Use either `checkpoint_id` or local paths. With `pretrained=False`, an ID only
selects its YAML; supplied checkpoint paths are ignored. If neither a YAML nor an
ID is provided, the first checkpoint entry supplies the model's fixed configuration.
Local relative paths resolve from the working directory; registry configuration
paths resolve from the project root.

`get_model()` returns the same YAML-defined PyTorch/Lightning instance on every
call. A complete checkpoint must match that architecture, including nested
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

DiffWave, BioDiffusion and TS-LDM encoders share the model's backbone, so training
or changing that backbone also affects `get_model()`. DiffusionTS is constructed
from the YAML Transformer's parameters and receives a separate copy of its
current weights. For double pass, its additional layers are copied after loading
weights. These are the Transformer's `model.*` weights, as in the finetuning YAML,
not the EMA shadow weights.

In the currently tested Minerva installation, BioDiffusion double pass fails
because `Unet1D_cls_free.get_init_config()` accesses a missing `dim` attribute.
The adapter reports this as `NotImplementedError`; single pass works. DiffWave,
DiffusionTS and TS-LDM were exercised in both modes on CPU.

Run the checkpoint and adapter tests in an environment with the project's Minerva
and Lightning dependencies:

```bash
python -m unittest discover -s benchmarks/tests -v
```

