"""Build configured models and diffusion encoders from registered or local weights."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path

import torch
from torch import nn
import yaml
from minerva.models.loaders import FromPretrained
from minerva.utils.instantiators import instantiate_cls

from .checkpoint_manager import CheckpointManager, DEFAULT_REGISTRY_PATH, CheckpointPaths
from .config.constants import PROJECT_ROOT


# Only these generative architectures have encoder adapters.
_ENCODERS = {
    "diffwave": (
        "minerva.models.ssl.diffwave.DiffWave",
        "minerva.models.nets.time_series.diffwave.diffwave_encoder.DiffWaveEncoder",
    ),
    "biodiffusion": (
        "minerva.models.ssl.biodiffusion.BioDiffusion",
        "minerva.models.nets.time_series.biodiffusion.biodiffusion_encoder.BioDiffusionEncoder",
    ),
    "diffusionts": (
        "minerva.models.ssl.diffusionts.DiffusionTS",
        "minerva.models.nets.time_series.diffusionts.DiffusionTSEncoder",
    ),
    "ts_ldm": (
        "minerva.models.ssl.ts_ldm.TSLatentDiffusion",
        "minerva.models.nets.time_series.ts_ldm.ts_ldm_encoder.TSLatentDiffusionEncoder",
    ),
}


def _import_class(class_path: str):
    module, name = class_path.rsplit(".", 1)
    return getattr(import_module(module), name)


def _architecture_config(value):
    """Unwrap nested loaders; the adapter controls all checkpoint loading."""
    if isinstance(value, dict):
        if value.get("class_path") == "minerva.models.loaders.FromPretrained":
            return _architecture_config(value["init_args"]["model"])
        return {key: _architecture_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_architecture_config(item) for item in value]
    return value


class DiffusionModelAdapter:
    """Instantiate a YAML model, optionally loading weights through FromPretrained.

    Use checkpoint_id for registered weights, or config_path and checkpoint_path
    for local files. With pretrained=False, no checkpoints are downloaded or
    loaded, including nested loaders in the YAML. Without config_path, the
    registry supplies the configuration (the first entry if no ID is given).

    device accepts PyTorch device names or "auto" (CUDA when available, else CPU).
    eval_mode=True prepares models for inference without disabling gradients.
    """

    def __init__(
        self,
        model: str,
        *,
        checkpoint_id: str | None = None,        
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        pretrained: bool = True,
        device: str | torch.device = "cpu",
        eval_mode: bool = True,
        registry_path: str | Path = DEFAULT_REGISTRY_PATH,
        output_dir: str | Path | None = None,
        weights_only: bool = True,
    ):
        if checkpoint_id is not None and (
            config_path is not None or checkpoint_path is not None
        ):
            raise ValueError("Use checkpoint_id or local paths, not both.")
        if pretrained and checkpoint_id is None and checkpoint_path is None:
            raise ValueError("Provide checkpoint_id or checkpoint_path, or set pretrained=False.")

        self.model_name = model
        self.pretrained = pretrained
        self.eval_mode = eval_mode
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        manager = CheckpointManager(registry_path)
        model_entry = manager.models.get(model, {})
        self.model_type = model_entry.get("type")
        checkpoint_entry = (
            model_entry["checkpoints"][checkpoint_id]
            if checkpoint_id is not None else {}
        )
        if checkpoint_id is not None and pretrained:
            checkpoint_paths = manager.download(model, checkpoint_id, output_dir)
            config_path = checkpoint_paths.config_path
            checkpoint_path = checkpoint_paths.checkpoint_path
        elif config_path is None:
            entries = manager.models[model]["checkpoints"]
            entry = (
                entries[checkpoint_id]
                if checkpoint_id is not None else next(iter(entries.values()))
            )
            config_path = PROJECT_ROOT / entry["config_path"]

        self.config_path = Path(config_path).expanduser().resolve()
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser().resolve()
            if pretrained and checkpoint_path is not None else None
        )
        with self.config_path.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)

        # Full checkpoints include nested modules such as TS-LDM's VAE.
        # Build those modules without loading separate, possibly stale weights.
        architecture = _architecture_config(self.config)
        if checkpoint_entry.get("stage") == "classifier":
            args = architecture["init_args"]
            args["freeze_backbone"] = checkpoint_entry["freeze_backbone"]
            args["flatten"] = checkpoint_entry["flatten"]
            args["fc"]["init_args"]["layer_sizes"][0] = checkpoint_entry["fc_input_dim"]
            encoder_options = {
                key: checkpoint_entry[key]
                for key in ("diffusion_timestep", "target_block", "pass_strategy")
            }
            if model == "diffusionts":
                args["backbone"]["init_args"].update(encoder_options)
            else:
                args.update(encoder_options, fc_input_dim=checkpoint_entry["fc_input_dim"])
        self._model = instantiate_cls(nn.Module, architecture)
        if model == "diffusionts":
            self._model.configure_model()
        if self.checkpoint_path is not None:
            load_options = {}
            if model == "biodiffusion" and checkpoint_entry.get("stage") == "classifier":
                # Older classifiers saved the same BioDiffusion under these aliases.
                load_options["keys_to_rename"] = {
                    r"^diffusion_backbone\.": "backbone.",
                    r"^backbone\.model\.": "backbone.backbone.model.",
                }
            elif model == "diffwave" and checkpoint_entry.get("stage") == "classifier":
                # Legacy classifiers saved a duplicate bare backbone alongside the encoder.
                load_options["filter_keys"] = [
                    r"^(?!backbone\.(init_conv|residual_layer|final_conv|global_emb)\.)"
                ]
                load_options["keys_to_rename"] = {r"^diffusion_backbone\.": "backbone."}
            elif model == "ts_ldm" and checkpoint_entry.get("stage") == "classifier":
                # Keep the encoder's backbone and backbone2, dropping the old unwrapped copy.
                load_options["filter_keys"] = [r"^(?!backbone\.(?!backbone2?\.))"]
                load_options["keys_to_rename"] = {r"^diffusion_backbone\.": "backbone."}
            try:
                FromPretrained(
                    model=self._model,
                    ckpt_path=self.checkpoint_path,
                    strict=True,
                    error_on_missing_keys=True,
                    ckpt_load_weights_only=weights_only,
                    **load_options,
                )
            except (RuntimeError, ValueError) as error:
                raise ValueError(
                    f"Checkpoint {self.checkpoint_path} is incompatible with "
                    f"the architecture in {self.config_path}: {error}"
                ) from error
        self._prepare(self._model)

    def get_model(self) -> nn.Module:
        """Return the original YAML-defined instance, not a loader proxy."""
        return self._model

    def get_encoder(
        self,
        *,
        diffusion_timestep: int = 0,
        target_block: int | None = None,
        pass_strategy: str = "single",
    ) -> nn.Module:
        """Create a native encoder for one of the four supported diffusion models.

        target_block follows the native encoder's indexing convention.
        DiffWave, BioDiffusion and TS-LDM share the model's backbone;
        DiffusionTS receives a separate copy of the Transformer's weights.
        Native output shapes are preserved; no classifier is added.
        """
        if self.model_type != "diffusion" or self.model_name not in _ENCODERS:
            raise NotImplementedError(
                f"Encoder extraction is not supported for {self.model_name!r}; "
                f"supported diffusion models: {', '.join(_ENCODERS)}."
            )
        if pass_strategy not in ("single", "double"):
            raise ValueError("pass_strategy must be 'single' or 'double'.")

        model_class, encoder_class = map(_import_class, _ENCODERS[self.model_name])
        if not isinstance(self._model, model_class):
            raise NotImplementedError(
                f"{self.model_name} encoder requires {model_class.__name__}, "
                f"but the YAML created {type(self._model).__name__}."
            )

        options = {
            "diffusion_timestep": diffusion_timestep,
            "target_block": target_block,
            "pass_strategy": pass_strategy,
        }
        try:
            if self.model_name == "diffusionts":
                encoder = self._diffusionts_encoder(encoder_class, options)
            else:
                encoder = encoder_class(backbone=self._model, **options)
        except (RuntimeError, TypeError, AttributeError) as error:
            raise NotImplementedError(
                f"Encoder extraction is not supported for this {self.model_name} "
                f"architecture: {error}"
            ) from error
        return self._prepare(encoder)

    def _diffusionts_encoder(self, encoder_class, options: dict) -> nn.Module:
        transformer_config = self.config["init_args"]["model"]["init_args"]
        encoder = encoder_class(**transformer_config, **options)
        return encoder

    def _prepare(self, module: nn.Module) -> nn.Module:
        module.to(self.device)
        if self.eval_mode:
            module.eval()
        return module
