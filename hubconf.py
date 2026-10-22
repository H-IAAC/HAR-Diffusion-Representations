"""Load a DiffusionModelAdapter by its registered checkpoint ID."""

from pathlib import Path as _Path

dependencies = ["torch", "yaml", "minerva>=0.3.11b0"]

_REGISTRY_PATH = _Path(__file__).parent / "benchmarks/scripts/config/models.yaml"


def _load_models(registry_path=_REGISTRY_PATH):
    import yaml

    with _Path(registry_path).expanduser().open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)["models"]


def list_models(registry_path=_REGISTRY_PATH):
    """Return the available checkpoint IDs."""
    return [
        checkpoint_id
        for model_config in _load_models(registry_path).values()
        for checkpoint_id in model_config["checkpoints"]
    ]


def get_model(checkpoint_id: str, **kwargs):
    """Return an adapter; kwargs are passed to DiffusionModelAdapter."""
    import sys
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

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
    models = _load_models(kwargs.get("registry_path", _REGISTRY_PATH))
    for model_name, model_config in models.items():
        if checkpoint_id in model_config["checkpoints"]:
            return DiffusionModelAdapter(model_name, checkpoint_id=checkpoint_id, **kwargs)

    raise KeyError(
        f"Unknown checkpoint_id: {checkpoint_id!r}. "
        "Use torch.hub.load(repo, 'list_models') to see the available checkpoint IDs."
    )


def _make_entrypoint(checkpoint_id):
    def entrypoint(**kwargs):
        return get_model(checkpoint_id, **kwargs)

    entrypoint.__name__ = checkpoint_id
    entrypoint.__doc__ = (
        f"Return a DiffusionModelAdapter for {checkpoint_id}.\n\n"
        "Pretrained diffusion checkpoint:\n"
        "    model = adapter.get_model()  # Full diffusion model with pretrained weights.\n"
        "    encoder = adapter.get_encoder(\n"
        "        diffusion_timestep=0,\n"
        "        target_block=2,  # BioDiffusion example; block indices depend on the model.\n"
        "        pass_strategy='single',\n"
        "    )\n\n"
        "Finetuned checkpoint:\n"
        "    classifier = adapter.get_model()  # Trained encoder and classification head.\n"
        "    encoder = classifier.backbone  # Encoder with finetuned weights and saved settings.\n"
    )
    return entrypoint


def _register_entrypoints():
    for entry in _load_models().values():
        for checkpoint_id in entry["checkpoints"]:
            globals()[checkpoint_id] = _make_entrypoint(checkpoint_id)


_register_entrypoints()
