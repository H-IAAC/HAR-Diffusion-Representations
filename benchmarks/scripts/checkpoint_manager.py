"""Download registered checkpoints without loading models or weights."""

import hashlib
from collections.abc import Sequence
from http.client import HTTPException
from pathlib import Path
from typing import NamedTuple
import torch.hub
import yaml

from .config.constants import PROJECT_ROOT


DEFAULT_REGISTRY_PATH = Path(__file__).parent / "config" / "models.yaml"


class CheckpointPaths(NamedTuple):
    """Absolute paths to the model configuration and downloaded checkpoint."""

    config_path: Path
    checkpoint_path: Path


class CheckpointManager:
    """Download checkpoints from a YAML registry, trying sources in order.

    Relative config paths in the registry are resolved from PROJECT_ROOT.
    Downloads default to <torch.hub.get_dir()>/checkpoints/<model>.
    An explicit output_dir is used as-is. Existing files are reused, with
    SHA-256 verification when the registry provides a hash.
    """

    def __init__(
        self,
        registry_path: str | Path = DEFAULT_REGISTRY_PATH,
        *,
        progress: bool = True,
    ):
        with Path(registry_path).expanduser().open(encoding="utf-8") as stream:
            self.models = yaml.safe_load(stream)["models"]
        self.progress = progress

    def download(
        self,
        model: str,
        checkpoint_id: str,
        output_dir: str | Path | None = None,
    ) -> CheckpointPaths:
        """Download one checkpoint and return its config and checkpoint paths.

        Model and checkpoint IDs must match registry keys. Raise ValueError
        when no URLs are configured, or RuntimeError if every source fails.
        """
        entry = self.models[model]["checkpoints"][checkpoint_id]
        directory = (
            Path(output_dir).expanduser()
            if output_dir is not None
            else Path(torch.hub.get_dir()) / "checkpoints" / model
        )
        checkpoint_path = directory.resolve() / f"{checkpoint_id}.ckpt"
        config_path = (PROJECT_ROOT / Path(entry["config_path"]).expanduser()).resolve()
        paths = CheckpointPaths(config_path, checkpoint_path)
        sha256 = entry.get("sha256")
        if sha256:
            sha256 = sha256.lower()

        if checkpoint_path.is_file() and (sha256 is None or self._sha256(checkpoint_path) == sha256):
            return paths

        sources = [source for source in entry["sources"] if source.get("url")]
        if not sources:
            raise ValueError(f"No download URLs configured for {model}/{checkpoint_id}.")

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        failures = []
        for source in sources:
            try:
                torch.hub.download_url_to_file(
                    source["url"],
                    str(checkpoint_path),
                    hash_prefix=sha256,
                    progress=self.progress,
                )
                return paths
            except (OSError, RuntimeError, HTTPException, ValueError) as error:
                failures.append(f"{source['provider']}: {error}")

        raise RuntimeError(
            f"All sources failed for {model}/{checkpoint_id}: " + "; ".join(failures)
        )

    def download_many(
        self,
        model: str,
        checkpoint_ids: Sequence[str],
        output_dir: str | Path | None = None,
    ) -> dict[str, CheckpointPaths]:
        """Download selected checkpoints, returning paths keyed by ID.

        Stop on the first failed checkpoint; completed downloads stay cached.
        """
        return {
            checkpoint_id: self.download(model, checkpoint_id, output_dir)
            for checkpoint_id in checkpoint_ids
        }

    def download_all(
        self,
        model: str,
        output_dir: str | Path | None = None,
    ) -> dict[str, CheckpointPaths]:
        """Download every checkpoint registered for a model."""
        checkpoint_ids = list(self.models[model]["checkpoints"])
        return self.download_many(model, checkpoint_ids, output_dir)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
