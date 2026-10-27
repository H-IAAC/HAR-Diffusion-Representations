"""Load generators, encoders and classifiers through Torch Hub."""

from pathlib import Path as _Path

dependencies = ["torch", "yaml", "minerva"]

_REGISTRY_PATH = _Path(__file__).parent / "benchmarks/scripts/config/models.yaml"


def _load_models(registry_path=_REGISTRY_PATH):
    import yaml

    with _Path(registry_path).expanduser().open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)["models"]


def list_models(registry_path=_REGISTRY_PATH):
    """Return model/dataset IDs; select their role with stage."""
    return sorted({
        checkpoint_id.rsplit("-", 1)[0]
        for model_config in _load_models(registry_path).values()
        for checkpoint_id in model_config["checkpoints"]
    })


def _encoder_options(model_name, custom_encoder):
    from benchmarks.scripts.config.constants import ENCODER_BLOCKS

    timestep = custom_encoder.get("diffusion_timestep", 0)
    if not isinstance(timestep, int) or not 0 <= timestep <= 999:
        raise ValueError("diffusion_timestep must be an integer from 0 to 999.")
    strategy = custom_encoder.get("pass_strategy", "single")
    if strategy not in ("single", "double"):
        raise ValueError("pass_strategy must be 'single' or 'double'.")

    depth = custom_encoder.get("encoder_depth")
    if isinstance(depth, str):
        depth = depth.strip()
        if depth.endswith("%"):
            if depth not in ("25%", "50%", "75%", "100%"):
                raise ValueError("encoder_depth percentages must be 25%, 50%, 75% or 100%.")
            depth = ENCODER_BLOCKS[model_name][int(depth[:-1])]
        else:
            depth = int(depth)
    if depth is not None and not isinstance(depth, int):
        raise ValueError("encoder_depth must be an integer block index or a supported percentage.")
    return {"diffusion_timestep": timestep, "target_block": depth, "pass_strategy": strategy}


def _print_model_config(model_id, stage, head, adapter, model, encoder_options):
    from benchmarks.scripts.config.constants import ENCODER_BLOCKS

    config = {
        "model_id": model_id,
        "stage": stage,
        "returned": type(model).__name__,
        "weights": "checkpoint" if adapter.checkpoint_path is not None else "random initialization",
        "device": str(adapter.device),
        "mode": "train" if model.training else "eval",
    }
    if stage == "classifier":
        config["head"] = head
    if encoder_options is not None:
        depth = encoder_options["target_block"]
        percentage = next((
            percent for percent, block in ENCODER_BLOCKS.get(adapter.model_name, {}).items()
            if block == depth
        ), None)
        depth_label = "native default" if depth is None else f"block {depth}"
        if percentage is not None:
            depth_label = f"{percentage}% ({depth_label})"
        config.update({
            "diffusion_timestep": encoder_options["diffusion_timestep"],
            "encoder_depth": depth_label,
            "pass_strategy": encoder_options["pass_strategy"],
        })

    label_width = max(map(len, config))
    rows = [f"{key:<{label_width}} : {value}" for key, value in config.items()]
    width = max(len("Model configuration"), *(len(row) for row in rows))
    border = "+" + "-" * (width + 2) + "+"
    lines = [border, f"| {'Model configuration':<{width}} |", border]
    lines.extend(f"| {row:<{width}} |" for row in rows)
    print("\n".join([*lines, border]))


def get_model(model_id: str, stage="generator", head=False, custom_encoder=None, **kwargs):
    """Return a native model or encoder; extra kwargs configure DiffusionModelAdapter."""
    import sys
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    if stage not in ("generator", "classifier"):
        raise ValueError("stage must be 'generator' or 'classifier'.")
    if stage == "generator" and head:
        raise ValueError("head is only supported for stage='classifier'.")
    if stage == "classifier" and custom_encoder is not None:
        raise ValueError("custom_encoder is only supported for stage='generator'.")

    checkpoint_id = f"{model_id}-{stage}"
    models = _load_models(kwargs.get("registry_path", _REGISTRY_PATH))
    for model_name, model_config in models.items():
        if checkpoint_id in model_config["checkpoints"]:
            break
    else:
        raise KeyError(
            f"No checkpoint for {model_id!r} with stage={stage!r}. "
            "Use torch.hub.load(repo, 'list_models') to see the available model IDs."
        )
    encoder_options = (
        _encoder_options(model_name, custom_encoder) if custom_encoder is not None else None
    )

    try:
        minerva_version = version("minerva")
    except PackageNotFoundError:
        minerva_version = "0"

    if Version(minerva_version) < Version("0.3.11b0"):
        raise ImportError(
            "Minerva 0.3.11b0 or later is required. "
            "Install with: pip install 'minerva>=0.3.11b0'"
        )

    from benchmarks.scripts.diffusion_model_adapter import DiffusionModelAdapter

    # Supervised YAML configs import classes from scripts.utils.
    sys.path.insert(0, str(_Path(__file__).resolve().parent / "benchmarks"))
    adapter = DiffusionModelAdapter(model_name, checkpoint_id=checkpoint_id, **kwargs)
    if stage == "classifier":
        model = adapter.get_model()
        model = model if head else model.backbone
        entry = model_config["checkpoints"][checkpoint_id]
        encoder_options = {
            key: entry[key] for key in ("diffusion_timestep", "target_block", "pass_strategy")
        }
    elif encoder_options is not None:
        model = adapter.get_encoder(**encoder_options)
    else:
        model = adapter.get_model()
    _print_model_config(model_id, stage, head, adapter, model, encoder_options)
    return model


def _make_entrypoint(model_id):
    def entrypoint(stage="generator", head=False, custom_encoder=None, **kwargs):
        return get_model(model_id, stage=stage, head=head, custom_encoder=custom_encoder, **kwargs)

    entrypoint.__name__ = model_id
    entrypoint.__doc__ = (
        f"Load {model_id} and return the native model or encoder.\n\n"
        "stage='generator' (default): return the pretrained diffusion model.\n"
        "    custom_encoder=None returns the generator; a dictionary creates its encoder:\n"
        "    custom_encoder={'diffusion_timestep': 0, 'encoder_depth': '50%',\n"
        "                    'pass_strategy': 'single'}\n"
        "    diffusion_timestep: integer from 0 to 999.\n"
        "    encoder_depth: block index (integer or numeric string), or one of\n"
        "        '25%', '50%', '75%', '100%' mapped through ENCODER_BLOCKS.\n"
        "    pass_strategy: 'single' or 'double'.\n\n"
        "stage='classifier': load the trained classifier and its saved encoder settings.\n"
        "    head=False (default) returns its backbone; head=True includes the classifier head.\n"
        "    custom_encoder is only supported for stage='generator'.\n\n"
        "Extra kwargs (e.g. device, output_dir, pretrained=False) configure the adapter.\n"
        "A configuration summary is printed before returning the model.\n"
    )
    return entrypoint


def _register_entrypoints():
    for model_id in list_models():
        globals()[model_id] = _make_entrypoint(model_id)


_register_entrypoints()
