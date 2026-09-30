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

See [CheckpointManager usage](../README.md#checkpoint-downloads) for single,
selected and full-model downloads, return values, caching and source fallback.

## Models and encoders

See [DiffusionModelAdapter usage](../README.md#models-and-encoders) for registered
or local checkpoints, random initialization, device selection and encoder support.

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
