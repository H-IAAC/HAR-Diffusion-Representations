"""Read the checkpoint URL registry without loading models or downloading files."""

from pathlib import Path
from urllib.parse import urlparse

from .constants import dataset_id, model_id

MODELS_FILE = Path(__file__).with_name("models.yaml")


def load_models(path=None) -> dict:
    """Read a fresh registry, so edits in a notebook session are visible."""
    import yaml

    source = MODELS_FILE if path is None else Path(path)
    with source.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ValueError(f"{source} must contain a 'models' mapping.")
    for name, entry in config["models"].items():
        if name != model_id(name):
            raise ValueError(f"Use the canonical model ID in {source}: {name!r}")
        if not isinstance(entry, dict) or not isinstance(entry.get("checkpoint_urls"), dict):
            raise ValueError(f"{name}: expected a 'checkpoint_urls' mapping.")
        for dataset, seeds in entry["checkpoint_urls"].items():
            if dataset != dataset_id(dataset) or not isinstance(seeds, dict):
                raise ValueError(f"{name}: use a canonical dataset code and a seed mapping.")
            for seed, url in seeds.items():
                if type(seed) is not int or seed < 0:
                    raise ValueError(f"{name}/{dataset}: seeds must be nonnegative YAML integers.")
                if url is not None:
                    parsed = urlparse(url) if isinstance(url, str) else None
                    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.netloc:
                        raise ValueError(f"Invalid checkpoint URL for {name}/{dataset}/{seed}.")
    return config["models"]


def checkpoint_url(model: str, dataset: str, seed: int, *, path=None) -> str:
    """Resolve an explicit model/dataset/seed URL; never guess missing weights."""
    key, code = model_id(model), dataset_id(dataset)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    models = load_models(path)
    url = models.get(key, {}).get("checkpoint_urls", {}).get(code, {}).get(seed)
    if url is None:
        raise ValueError(f"Configure a checkpoint URL for {key}/{code}/seed-{seed} in models.yaml.")
    if "RECORD_ID" in url:
        raise ValueError(f"Replace the Zenodo mock URL for {key}/{code}/seed-{seed} in models.yaml.")
    return url
