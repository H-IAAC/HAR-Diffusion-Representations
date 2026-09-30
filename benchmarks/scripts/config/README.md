# Shared benchmark configuration

All reusable configuration lives here. Importing the package does not download
checkpoints, create directories, load models or change plotting settings.

| File | Edit here |
| --- | --- |
| `constants.py` | Paths, dataset/model names and ordering, MLP dimensions, reference baselines |
| `theme.py` | Technique/dataset colors, markers, typography and figure sizes |
| `models.yaml` | Checkpoint configurations, hashes and sources by model and ID |
| `../checkpoint_manager.py` | Checkpoint downloads and cache management |
| `../diffusion_model_adapter.py` | YAML model creation, weight loading and diffusion encoders |

Use YAML for editable download locations and Python for constants and helpers.
Architecture/training definitions remain in `benchmarks/base_configs/models/`;
this registry does not replace or automatically update those files.

## Paths and MLP dimensions

From the repository root:

```python
from benchmarks.scripts.config.constants import dataset_path, mlp_layer_sizes

data_dir = dataset_path("RW-thigh")
layers = mlp_layer_sizes("BioDiffusion", block=3)  # [896, 128, 6]
ldm_layers = mlp_layer_sizes("ts_ldm", block=9)    # [384, 128, 6]
```

Paths are ordinary constants in `constants.py`, built from `PROJECT_ROOT`:

```python
BENCHMARKS_ROOT = PROJECT_ROOT / "benchmarks"
OUTPUT_ROOT = BENCHMARKS_ROOT / "output"
DAGHAR_ROOT = PROJECT_ROOT / "data" / "daghar" / "standardized_view"
CHECKPOINT_ROOT = BENCHMARKS_ROOT / "checkpoints"
```

`PROJECT_ROOT` is located from the configuration file, independently of the
working directory. Edit these constants directly to change the locations.
They do not read environment variables or expand `~`. To use another dataset
directory for one call, pass `dataset_path("KH", root="/path/to/standardized_view")`.
The directory does not need to exist when constructing its path.

Dimensions describe the existing six-channel, 60-sample configurations. Keys
are actual block/layer indices: DiffWave 7/14/22/29, BioDiffusion 1/2/3/4,
and LDM 3/6/9/11. DiffusionTS exposes only the fixed input size 720 declared in
`diffusionts_decoder.yaml`; per-block dimensions are deliberately not inferred.
These constants do not change existing training configurations automatically.

## Checkpoint downloads

`models.yaml` groups checkpoints by model and checkpoint ID. Each checkpoint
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

## Plotting from scripts or notebooks

```python
import matplotlib.pyplot as plt
from benchmarks.scripts.config.theme import (
    plot_style, technique_palette, dataset_palette,
)

colors = technique_palette(overrides={"DiffWave": "#C85A32"})
dataset_colors = dataset_palette(overrides={"KH": "#E63946"})
freeze_colors = technique_palette(finetuning="Freeze")

with plot_style("ieee", use_tex=False):
    fig, ax = plt.subplots()
    ax.plot([25, 50, 75, 100], [0.7, 0.75, 0.8, 0.82],
            color=colors["DiffWave"], label="DiffWave")
    ax.set(xlabel="Encoder depth (%)", ylabel="Accuracy")
    ax.legend()
    fig.savefig("accuracy.pdf")
    plt.show()
```

Palette helpers return copies: per-figure overrides do not modify defaults.
Edit `TECHNIQUE_COLORS`, `FREEZE_COLORS` and `DATASET_COLORS` to change defaults.
The palette preserves the main/final notebook colors, including the lighter
Freeze variants. `plot_style` restores the previous rcParams when it exits.

The default native Matplotlib preset preserves the notebooks' serif/Computer
Modern typography without requiring external LaTeX or SciencePlots. Set
`scienceplots=True` to load the original `science`, `ieee`, `no-latex` sheets
(requires `SciencePlots`). Set `use_tex=True` to enable external LaTeX instead
of mathtext (requires an installed LaTeX toolchain). Use `profile="notebook"`
for larger figures or `overrides={"figure.figsize": (7, 3)}` for a specific plot.
Create and save the figure inside the context, especially when using LaTeX.

## Reference baselines

`constants.py` contains `DAGHAR_BASELINE` and `CURRENT_BASELINE`, copied from
`baseline` and `current_baseline` in `diffusion-performance-analysis.ipynb`.
Both map dataset codes to accuracy in [0, 1]. `CURRENT_BASELINE` is the reference
recorded in that notebook; it does not automatically track new experiments.
Their colors, labels and line styles are in `theme.py`.

```python
from benchmarks.scripts.config.constants import DAGHAR_BASELINE, CURRENT_BASELINE
from benchmarks.scripts.config.theme import (
    BASELINE_COLORS, BASELINE_LABELS, BASELINE_LINESTYLES,
)

# Inside the plot_style context, after creating ax:
for name, values in (("daghar", DAGHAR_BASELINE), ("current", CURRENT_BASELINE)):
    ax.axhline(values["KH"], color=BASELINE_COLORS[name],
               linestyle=BASELINE_LINESTYLES[name], label=BASELINE_LABELS[name])
ax.legend()
```

Multiply the reference values by 100 if the plot uses accuracy in percent.

## Imports from notebooks

For a notebook kernel started in `benchmarks/notebooks`, make the repository
importable once before using the same imports:

```python
import sys
from pathlib import Path

repo_root = Path.cwd().resolve()
while not (repo_root / "benchmarks/scripts/config").is_dir():
    if repo_root == repo_root.parent:
        raise RuntimeError("Start the kernel inside the project directory")
    repo_root = repo_root.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
```

Scripts run directly from `benchmarks/scripts/` can instead import
`from config.constants import dataset_path` and `from config.theme import plot_style`.
The current notebooks are reference sources; their cells have not been rewritten.
