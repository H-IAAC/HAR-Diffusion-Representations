"""Notebook palettes and publication typography, applied only on request."""

from contextlib import contextmanager
from copy import deepcopy

from .constants import dataset_id, model_id, MODEL_LABELS

# Main palettes from diffusion-performance-analysis.ipynb and the final
# Science/IEEE figures in computational-performance.ipynb.
TECHNIQUE_COLORS = {
    "BioDiffusion": "#2B827A", "DiffWave": "#C85A32",
    "DiffusionTS": "#366899", "LatentDiffusion": "#754C78",
    "VAE_LDM": "#131313",
}

FREEZE_COLORS = {
    "BioDiffusion": "#86C5BA", "DiffWave": "#F2B08B",
    "DiffusionTS": "#93B3D5", "LatentDiffusion": "#C7A9C7",
    "VAE_LDM": "#706F72",
}

DATASET_COLORS = {
    "KH": "#E63946", "MS": "#2A9D8F", "RW-Thigh": "#E76F51",
    "RW-Waist": "#9C89B8", "UCI": "#1D3557", "WISDM": "#F4A261",
}

BASELINE_COLORS = {"daghar": "#111827", "current": "#C53030"}
BASELINE_LABELS = {"daghar": "DAGHAR Baseline (Paper)", "current": "Current Baseline"}
BASELINE_LINESTYLES = {"daghar": "--", "current": "-."}
STRATEGY_COLORS = {"SINGLE": "#0F172A", "DOUBLE": "#FF7519"}
STRATEGY_MARKERS = {"SINGLE": "o", "DOUBLE": "^"}
STRATEGY_LINESTYLES = {"SINGLE": "--", "DOUBLE": "-"}
STRATEGY_DASHES = {"SINGLE": (3, 2), "DOUBLE": ""}  # Seaborn convention
ENCODER_MARKERS = {25: "o", 50: "s", 75: "^", 100: "D"}

# Native Matplotlib preset matching the notebooks' serif/Computer Modern
# typography. For the original SciencePlots style sheets, pass scienceplots=True.
BASE_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.linestyle": "-",
    "grid.alpha": 0.3,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

PROFILES = {
    "ieee": {
        "figure.figsize": (3.5, 2.5), "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "lines.linewidth": 0.9, "lines.markersize": 4,
    },
    "notebook": {
        "figure.figsize": (9, 6.5), "font.size": 11,
        "axes.titlesize": 12.5, "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "legend.fontsize": 11, "lines.linewidth": 2.5, "lines.markersize": 9,
    },
}


def technique_palette(*, finetuning="Full Finetune", overrides=None) -> dict:
    """Return colors keyed by display name; accept model IDs in overrides."""
    if finetuning not in ("Freeze", "Full Finetune"):
        raise ValueError("finetuning must be 'Freeze' or 'Full Finetune'")
    colors = dict(FREEZE_COLORS if finetuning == "Freeze" else TECHNIQUE_COLORS)
    for name, color in (overrides or {}).items():
        key = model_id(name)
        label = "VAE_LDM" if key == "ts_ldm_vae" else MODEL_LABELS[key]
        colors[label] = color
    return colors


def dataset_palette(*, overrides=None) -> dict:
    """Return a fresh dataset palette, normalizing override keys to CSV codes."""
    colors = dict(DATASET_COLORS)
    for name, color in (overrides or {}).items():
        colors[dataset_id(name)] = color
    return colors


@contextmanager
def plot_style(profile="ieee", *, use_tex=False, scienceplots=False, overrides=None):
    """Apply a local style for creating AND saving figures inside the context.

    use_tex=False uses Matplotlib mathtext, as the notebooks' 'no-latex' style
    does. True requires a working external LaTeX installation. scienceplots=True
    requires SciencePlots and loads the original ['science', 'ieee'] sheets.
    Overrides are Matplotlib rcParams and take precedence over the preset.
    """
    import matplotlib as mpl
    import matplotlib.style as mplstyle

    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose {tuple(PROFILES)}")
    styles = []
    if scienceplots:
        import scienceplots as _scienceplots  # noqa: F401 — registers style sheets

        styles = ["science", "ieee"]
        if not use_tex:
            styles.append("no-latex")
    rc = deepcopy(BASE_RC)
    rc.update(deepcopy(PROFILES[profile]))
    rc["text.usetex"] = use_tex
    rc.update(overrides or {})
    with mplstyle.context(styles), mpl.rc_context(rc=rc):
        yield
