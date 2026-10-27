# Checkpoint and model utilities

**Torch Hub is the recommended interface for published model loading.**
Start with [test_hubconf.ipynb](../../test_hubconf.ipynb), the main runnable examples.
Use [CheckpointManager](checkpoint_manager.py) to download files and
[DiffusionModelAdapter](diffusion_model_adapter.py) for advanced loading with
[local checkpoints or custom YAMLs](../notebooks/diffusion-model-adapter-examples.ipynb).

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
`diffwave` and `diffwave-kh-generator`. Registered downloads need populated
URLs; local checkpoints and `pretrained=False` can be used without downloading.

## Published checkpoint selection

Checkpoints are published in [Zenodo record 23174382](https://zenodo.org/records/23174382):

- **25 pretrained checkpoints:** four diffusion techniques across six datasets,
  plus the shared TS-LDM VAE.
- **24 finetuned checkpoints in total:** six per technique, one per dataset, selected by the
  best individual downstream accuracy across all evaluated configurations and
  the three seeds **42, 43, and 44**. The selected seed can differ for each pair.

Checkpoint IDs use `<model>-<dataset>-generator` or
`<model>-<dataset>-classifier`. Torch Hub takes the shorter model/dataset ID and
a separate `stage` argument. `CheckpointManager` and `DiffusionModelAdapter`
accept the full checkpoint ID. The `filename` and URL fields retain the published
Zenodo filenames.

See the [checkpoint catalog](CHECKPOINTS.md) for the registered IDs and settings.

### Finetuning configuration fields

| Field | Meaning |
| --- | --- |
| `stage` | `generator` or `classifier`; both frozen-encoder and full-finetuning checkpoints use `classifier`. |
| `freeze_backbone` | `true` means the encoder parameters were frozen while training the classifier; `false` means full finetuning. |
| `diffusion_timestep` | Effective integer timestep from the source experiment override. |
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

For example, `diffwave-rw-waist-classifier` registers timestep 99, block 14,
single pass and full finetuning. These settings are metadata, not inferred from the ID.
Some historical `t0` filenames have an effective timestep of 1; the registry stores
the effective runtime value.

`config_path` points to a base YAML. The adapter applies classifier metadata before
strict loading. For classifier features, Torch Hub returns the saved backbone with
`head=False`; direct adapter users can access `adapter.get_model().backbone`.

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
│   ├── diffwave-kh-generator.ckpt
│   └── ...
├── biodiffusion/
├── diffusionts/
├── ts_ldm/
└── ts_ldm_vae/
    └── ts_ldm_vae-all-generator.ckpt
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
    "diffwave", "diffwave-kh-generator"
)
selected = manager.download_many(
    "diffwave",
    ["diffwave-kh-generator", "diffwave-ms-generator"],
)
all_paths = manager.download_all("diffwave", output_dir="checkpoints/diffwave")

# Finetuned checkpoint: downloads the weights and returns its base YAML path.
finetuned_paths = manager.download(
    "diffwave", "diffwave-rw-waist-classifier"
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

**Use Torch Hub for registered generators, encoders and classifiers.**
The main [test_hubconf.ipynb](../../test_hubconf.ipynb) covers the three loading
cases. The [extended guide](../notebooks/diffusion-model-loading-examples.ipynb)
also covers input layouts and the shared VAE. Returns are native modules.

```python
import torch

model_ids = torch.hub.load(".", "list_models", source="local")
generator = torch.hub.load(".", "biodiffusion-ms", source="local", stage="generator")
encoder = torch.hub.load(
    ".", "biodiffusion-ms", source="local", stage="generator",
    custom_encoder={"diffusion_timestep": 0, "encoder_depth": "50%", "pass_strategy": "single"},
)
classifier = torch.hub.load(".", "diffusionts-kh", source="local", stage="classifier", head=True)
backbone = torch.hub.load(".", "diffusionts-kh", source="local", stage="classifier", head=False)
```

Run local examples from the repository root. For loading from GitHub, use
`"H-IAAC/HAR-Diffusion-Representations"` instead of `"."`, set `source="github"`
and pass `trust_repo=True`. Private repositories can be cloned with your GitHub
access and loaded locally.

`encoder_depth` accepts integer block indices, numeric strings, or exactly
`"25%"`, `"50%"`, `"75%"`, `"100%"` through the mappings above.
`diffusion_timestep` accepts integers 0–999; `pass_strategy` is `"single"` or `"double"`.
`custom_encoder=None` returns the generator. Classifiers use their registered
extraction settings: `head=True` includes the head; `head=False` returns the backbone.
The VAE uses `encode()` and does not support `custom_encoder`.

### Advanced adapter loading

Use [DiffusionModelAdapter](diffusion_model_adapter.py) when working with local
weights, custom YAMLs or the separate model and encoder instances. It is also the
loading implementation used internally by Torch Hub; it remains supported.
See the [advanced notebook](../notebooks/diffusion-model-adapter-examples.ipynb).

```python
from benchmarks.scripts.diffusion_model_adapter import DiffusionModelAdapter

# Local paths: replace the checkpoint path with your own compatible weights.
adapter = DiffusionModelAdapter(
    "diffwave",
    config_path="benchmarks/base_configs/models/train/diffwave_base.yaml",
    checkpoint_path="/path/to/model.ckpt",
    device="cpu",
)
model = adapter.get_model()
encoder = adapter.get_encoder(diffusion_timestep=0, target_block=14, pass_strategy="single")

# For registered checkpoints, supply the full ID to the constructor.
adapter = DiffusionModelAdapter("diffwave", checkpoint_id="diffwave-kh-classifier")
classifier = adapter.get_model()
backbone = classifier.backbone
```

`get_encoder()` creates encoders from generative models and takes native block
indices through `target_block`. Percentages are a Torch Hub convenience.
Pass the checkpoint ID to the constructor, not to `get_encoder()`.
For a classifier, retrieve its existing backbone rather than creating another encoder.

| Parameter | Behavior |
| --- | --- |
| `pretrained=True` | Load specified weights strictly. Supply an ID or local checkpoint. `False` instantiates without loading weights. |
| `device="cpu"` | PyTorch device; `"auto"` selects CUDA when available, otherwise CPU. |
| `eval_mode=True` | Prepare for inference using `eval()`; gradients are still available. |
| `registry_path` | Select another checkpoint registry. |
| `output_dir=None` | Use the Torch Hub cache; an explicit path selects the checkpoint folder. |
| `weights_only=True` | Forwarded to the checkpoint loader. |

Use either `checkpoint_id` or local configuration/checkpoint paths. A local YAML
without weights requires `pretrained=False`. The full architecture must match the
checkpoint, including nested modules such as the TS-LDM VAE. Both Lightning
`state_dict` checkpoints and raw state dictionaries are supported.
