"""Shared benchmark constants; importing this module performs no I/O.

MLP sizes describe the current six-channel, 60-sample DAGHAR configurations.
Recalculate them if the backbone, input shape or pooling strategy changes.
"""

from pathlib import Path

# Project directory, located from this file so paths also work in notebooks.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

BENCHMARKS_ROOT = PROJECT_ROOT / "benchmarks"

OUTPUT_ROOT = BENCHMARKS_ROOT / "output"

# DAGHAR_ROOT points directly to standardized_view, not its parent directory.
DAGHAR_ROOT = PROJECT_ROOT / "data" / "daghar" / "standardized_view"

CHECKPOINT_ROOT = BENCHMARKS_ROOT / "checkpoints"

DATASET_DIRECTORIES = {
    "KH": "KuHar", "MS": "MotionSense", "RW-Thigh": "RealWorld_thigh",
    "RW-Waist": "RealWorld_waist", "UCI": "UCI", "WISDM": "WISDM",
}

DATASET_LABELS = {
    "KH": "KuHar", "MS": "Motion Sense", "RW-Thigh": "Real World Thigh",
    "RW-Waist": "Real World Waist", "UCI": "UCI", "WISDM": "WISDM",
}

DATASET_ORDER = tuple(DATASET_DIRECTORIES)

# Reference accuracies copied from diffusion-performance-analysis.ipynb,
# "Styles, colors, constans" cell (baseline and current_baseline).
# Values are fractions in [0, 1]. CURRENT_BASELINE is the notebook's recorded
# reference, not a value recomputed from the latest experiment results.
DAGHAR_BASELINE = {
    "KH": 0.826, "MS": 0.958, "RW-Thigh": 0.741,
    "RW-Waist": 0.806, "UCI": 0.969, "WISDM": 0.903,
}

CURRENT_BASELINE = {
    "KH": 0.721, "MS": 0.932, "RW-Thigh": 0.788,
    "RW-Waist": 0.754, "UCI": 0.968, "WISDM": 0.903,
}

MODEL_LABELS = {
    "diffusionts": "DiffusionTS", "diffwave": "DiffWave",
    "biodiffusion": "BioDiffusion", "ts_ldm": "LatentDiffusion",
}

TECHNIQUE_ORDER = tuple(MODEL_LABELS.values())

ENCODER_ORDER = ("25%", "50%", "75%", "100%")
# Percentage -> native target_block for the benchmark architectures.
# Update these selections if a custom architecture changes its block layout.

ENCODER_BLOCKS = {
    "diffwave": {25: 7, 50: 14, 75: 22, 100: 29},
    "biodiffusion": {25: 1, 50: 2, 75: 3, 100: 4},
    "diffusionts": {25: 1, 50: 2, 75: 3, 100: 4},
    "ts_ldm": {25: 3, 50: 6, 75: 9, 100: 11},
}

SAMPLE_ORDER = ("1", "5", "10", "25", "50", "100", "200", "100%")

FINETUNING_ORDER = ("Freeze", "Full Finetune")

PASS_ORDER = ("SINGLE", "DOUBLE")

NUM_CHANNELS = 6

SEQUENCE_LENGTH = 60

NUM_CLASSES = 6

MLP_HIDDEN_DIM = 128

# Actual block/layer indices, not percentages. Sources: the computational
# notebook and base_configs/models/finetune/*.yaml / experiment overrides.
MLP_INPUT_DIMS = {
    "diffwave": {7: 64, 14: 64, 22: 64, 29: 64},
    "biodiffusion": {1: 960, 2: 960, 3: 896, 4: 1792},
    "ts_ldm": {3: 512, 6: 512, 9: 384, 11: 512},
    "diffusionts": {1: 5760, 2: 5760, 3: 5760, 4: 5760},
}

# The current DiffusionTSEncoder returns [batch, 60, 96] at every depth.
DIFFUSIONTS_MLP_INPUT_DIM = SEQUENCE_LENGTH * 96


def model_id(name: str) -> str:
    """Resolve model IDs and display names to the YAML registry keys."""
    key = name.strip().casefold()
    aliases = {label.casefold(): model for model, label in MODEL_LABELS.items()}
    aliases.update({model: model for model in MODEL_LABELS})
    aliases.update({"ldm": "ts_ldm", "ts_ldm_vae": "ts_ldm_vae",
                    "vae_ldm": "ts_ldm_vae", "diffwave-base": "diffwave"})
    try:
        return aliases[key]
    except KeyError:
        raise ValueError(f"Unknown model: {name!r}") from None


def dataset_id(name: str) -> str:
    """Accept CSV codes, directory names and display labels."""
    def normalize(value):
        return value.strip().casefold().replace("_", "-").replace(" ", "")

    for code in DATASET_ORDER:
        names = (code, DATASET_DIRECTORIES[code], DATASET_LABELS[code])
        if normalize(name) in {normalize(value) for value in names}:
            return code
    if normalize(name) == "kuhar":
        return "KH"
    if normalize(name) in ("rw-thigh", "rw-waist"):
        return {"rw-thigh": "RW-Thigh", "rw-waist": "RW-Waist"}[normalize(name)]
    raise ValueError(f"Unknown dataset: {name!r}")


def dataset_path(dataset: str, root=None) -> Path:
    """Return a dataset directory without creating or requiring it to exist."""
    base = DAGHAR_ROOT if root is None else Path(root)
    return base / DATASET_DIRECTORIES[dataset_id(dataset)]


def mlp_layer_sizes(model: str, block: int | None = None) -> list[int]:
    """Return a fresh [input, hidden, output] list for the current configs."""
    key = model_id(model)
    if key == "diffusionts":
        block = 4 if block is None else block
    if key not in MLP_INPUT_DIMS:
        raise ValueError(f"No classification MLP dimensions are defined for {key}")
    try:
        input_dim = MLP_INPUT_DIMS[key][block]
    except KeyError:
        raise ValueError(
            f"Choose a block for {key}: {tuple(MLP_INPUT_DIMS[key])}"
        ) from None
    return [input_dim, MLP_HIDDEN_DIM, NUM_CLASSES]
