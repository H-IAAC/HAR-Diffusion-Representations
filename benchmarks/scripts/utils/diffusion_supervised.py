import math
import torch
from torch import nn
import copy
from typing import Optional
from minerva.models.nets.base import SimpleSupervisedModel
from minerva.models.nets.mlp import MLP

from minerva.models.ssl.diffwave import DiffWave
from minerva.models.ssl.biodiffusion import BioDiffusion
from minerva.models.ssl.ts_ldm import TSLatentDiffusion

from minerva.models.nets.time_series.diffwave.diffwave_encoder import DiffWaveEncoder
from minerva.models.nets.time_series.biodiffusion.biodiffusion_encoder import BioDiffusionEncoder
from minerva.models.nets.time_series.ts_ldm.ts_ldm_encoder import TSLatentDiffusionEncoder

class DiffusionSupervisedModel(SimpleSupervisedModel):
    """
    Supervised training wrapper around a diffusion-based feature extractor.

    This model adapts a DiffWave encoder to a standard
    supervised classification/regression setting. It exposes configuration
    parameters for feature extraction — `diffusion_timestep`, `target_block`,
    and `pass_strategy` — and integrates them into the forward
    pass of the backbone. The extracted embedding is optionally flattened,
    passed through an adapter MLP, and finally projected by a fully-connected
    classification head.

    Parameters
    ----------
    *args, **kwargs :
        Standard arguments passed to `SimpleSupervisedModel`. These typically
        include:
          - `backbone`: the DiffWaveEncoder or equivalent module
          - `fc`: final classification/regression head
          - `adapter`: optional MLP placed between encoder and fc
          - `flatten`: bool, whether to flatten encoder outputs
          - loss function and metric configs
    diffusion_timestep : int, optional
        Diffusion timestep t forwarded to the backbone. Controls which
        denoising depth the representation is extracted from. Default is 0
        (cleanest representation).
    target_block : int or None, optional
        Encoder layer or block to extract. If None, uses the native encoder
        default. Block numbering depends on the diffusion architecture.
    pass_strategy : str, optional
        Strategy for forward processing iterations. Values of "double" trigger a
        double-pass mechanism (full denoising followed by timestep 0 feature extraction).
        Default is "single".
    flatten : bool, optional,
        If True, the encoder output is flattened before being passed to the adapter
        or classification head. Default is False.
    fc_input_dim : int, optional
        Input dimension for the MLP. When supplied, only its first linear layer
        is resized; the hidden and output layers remain as defined in the YAML.
    """
    def __init__(
        self,
        *args,
        diffusion_timestep: int = 0,
        target_block: Optional[int] = None,
        pass_strategy: str = "single",
        flatten: bool = False,
        fc_input_dim: Optional[int] = None,
        **kwargs,
    ):
        super(DiffusionSupervisedModel, self).__init__(*args, **kwargs)
        self.diffusion_timestep = diffusion_timestep
        self.target_block = target_block
        self.pass_strategy = pass_strategy
        self.flatten = flatten
        # Preserve the YAML's hidden/output layers while adapting the input width.
        if fc_input_dim is not None and isinstance(self.fc, MLP):
            first = self.fc[0]
            if first.in_features != fc_input_dim:
                self.fc[0] = nn.Linear(fc_input_dim, first.out_features, bias=first.bias is not None)
        if isinstance(self.backbone, DiffWave):
            self.backbone: DiffWaveEncoder  = DiffWaveEncoder(
                backbone=self.backbone,
                diffusion_timestep=diffusion_timestep,
                target_block=target_block,
                pass_strategy=pass_strategy,
                flatten=flatten
            )      
        elif isinstance(self.backbone, BioDiffusion):
            self.backbone = BioDiffusionEncoder(
                backbone=self.backbone,
                diffusion_timestep=self.diffusion_timestep,
                target_block=self.target_block,
                pass_strategy=self.pass_strategy,
                flatten=self.flatten
            )
    
        elif isinstance(self.backbone, TSLatentDiffusion):
            self.backbone = TSLatentDiffusionEncoder(
                backbone=self.backbone,
                diffusion_timestep=self.diffusion_timestep,
                target_block=self.target_block,
                pass_strategy=self.pass_strategy,
                flatten=self.flatten
            )
    
        else:
            raise ValueError(f"Unsupported backbone type: {type(self.backbone)}")
        
        self._set_trainable_params()
        
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        if self.flatten:
            x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        return x

    def _single_step(
        self, batch: torch.Tensor, batch_idx: int, step_name: str
    ) -> torch.Tensor:

        x, y = batch
        y_hat = self.forward(x)
        loss = self._loss_func(y_hat, y)

        self.log(
            f"{step_name}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,  # Add sync_dist parameter and set always true
        )

        metrics = self._compute_metrics(y_hat, y, step_name)
        for metric_name, metric_value in metrics.items():
            self.log(
                metric_name,
                metric_value,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True,  # Add sync_dist parameter and set always true
            )

        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        x, y = batch
        y_hat = self.forward(x)
        return y_hat
