# Checkpoint catalog

[Back to loading and download instructions](README.md)

The published selection contains **25 pretrained checkpoints**, including the
shared TS-LDM VAE, and **24 finetuned checkpoints in total**: six datasets for
each of the four techniques. Finetuned checkpoints are selected by the best
downstream accuracy per technique and dataset across evaluated configurations and seeds
**42, 43, and 44**. See the [publication summary](README.md#published-checkpoint-selection).

The tables group the checkpoint IDs in [models.yaml](config/models.yaml) by model
and training stage. Linked IDs point to their download URLs.

## Reading the tables

- Pass the exact checkpoint ID to `DiffusionModelAdapter` or `CheckpointManager`.
- `enc25`, `enc50`, `enc75`, and `enc100` indicate encoder depth percentages.
- `target_block` is the actual model-specific block index.
- `diffusion_timestep` is the registered runtime value; some IDs contain `t0`
  while the runtime value is `1`.
- `freeze_backbone=true` means the backbone was frozen during finetuning;
  `false` means full finetuning.
- `—` denotes an unspecified value. Remote filenames may differ from IDs.

## Models

- [DiffWave](#diffwave)
- [BioDiffusion](#biodiffusion)
- [DiffusionTS](#diffusionts)
- [TS-LDM](#ts-ldm)
- [TS-LDM VAE](#ts-ldm-vae)

## DiffWave

Model name: `diffwave`.

### Pretrained

Base configuration: [diffwave_base.yaml](../base_configs/models/train/diffwave_base.yaml).

| Dataset | Checkpoint ID |
| --- | --- |
| KH | [`diffwave-base-kh-pretrained`](https://zenodo.org/records/23174382/files/diffwave-kh-pretrained.ckpt) |
| MS | [`diffwave-base-ms-pretrained`](https://zenodo.org/records/23174382/files/diffwave-ms-pretrained.ckpt) |
| RW-Thigh | [`diffwave-base-rw-thigh-pretrained`](https://zenodo.org/records/23174382/files/diffwave-rw-thigh-pretrained.ckpt) |
| RW-Waist | [`diffwave-base-rw-waist-pretrained`](https://zenodo.org/records/23174382/files/diffwave-rw-waist-pretrained.ckpt) |
| UCI | [`diffwave-base-uci-pretrained`](https://zenodo.org/records/23174382/files/diffwave-uci-pretrained.ckpt) |
| WISDM | [`diffwave-base-wisdm-pretrained`](https://zenodo.org/records/23174382/files/diffwave-wisdm-pretrained.ckpt) |

### Finetuned

Base configuration: [diffwave_base_encoder.yaml](../base_configs/models/finetune/diffwave_base_encoder.yaml).

| Dataset | Checkpoint ID | `diffusion_timestep` | `target_block` | `pass_strategy` | `freeze_backbone` | `fc_input_dim` | `flatten` |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| KH | [`diffwave-kh-t299-enc75-double-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffwave-kh-t299-enc3-double-freeze-finetuned.ckpt) | 299 | 22 | double | true | 64 | false |
| MS | [`diffwave-ms-t0-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffwave-ms-t0-enc4-double-full-finetuned.ckpt) | 0 | 29 | double | false | 64 | false |
| RW-Thigh | [`diffwave-rw-thigh-t0-enc50-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffwave-rw-thigh-t0-enc50-single-freeze-finetuned.ckpt) | 0 | 14 | single | true | 64 | false |
| RW-Waist | [`diffwave-rw-waist-t99-enc50-single-full-finetuned`](https://zenodo.org/records/23174382/files/diffwave-rw-waist-t99-enc2-single-full-finetuned.ckpt) | 99 | 14 | single | false | 64 | false |
| UCI | [`diffwave-uci-t299-enc75-single-full-finetuned`](https://zenodo.org/records/23174382/files/diffwave-uci-t299-enc3-single-full-finetuned.ckpt) | 299 | 22 | single | false | 64 | false |
| WISDM | [`diffwave-wisdm-t0-enc100-single-full-finetuned`](https://zenodo.org/records/23174382/files/diffwave-wisdm-t0-enc4-single-full-finetuned.ckpt) | 0 | 29 | single | false | 64 | false |

## BioDiffusion

Model name: `biodiffusion`.

### Pretrained

Base configuration: [biodiffusion.yaml](../base_configs/models/train/biodiffusion.yaml).

| Dataset | Checkpoint ID |
| --- | --- |
| KH | [`biodiffusion-kh-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-kh-pretrained.ckpt) |
| MS | [`biodiffusion-ms-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-ms-pretrained.ckpt) |
| RW-Thigh | [`biodiffusion-rw-thigh-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-rw-thigh-pretrained.ckpt) |
| RW-Waist | [`biodiffusion-rw-waist-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-rw-waist-pretrained.ckpt) |
| UCI | [`biodiffusion-uci-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-uci-pretrained.ckpt) |
| WISDM | [`biodiffusion-wisdm-pretrained`](https://zenodo.org/records/23174382/files/biodiffusion-wisdm-pretrained.ckpt) |

### Finetuned

Base configuration: [biodiffusion_encoder.yaml](../base_configs/models/finetune/biodiffusion_encoder.yaml).

| Dataset | Checkpoint ID | `diffusion_timestep` | `target_block` | `pass_strategy` | `freeze_backbone` | `fc_input_dim` | `flatten` |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| KH | [`biodiffusion-kh-t0-enc75-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-kh-t0-enc3-single-freeze-finetuned.ckpt) | 1 | 3 | single | true | 896 | true |
| MS | [`biodiffusion-ms-t599-enc100-single-full-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-ms-t599-enc4-single-full-finetuned.ckpt) | 599 | 4 | single | false | 1792 | true |
| RW-Thigh | [`biodiffusion-rw-thigh-t0-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-rw-thigh-t0-enc4-double-full-finetuned.ckpt) | 1 | 4 | double | false | 1792 | true |
| RW-Waist | [`biodiffusion-rw-waist-t99-enc75-single-full-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-rw-waist-t99-enc3-single-full-finetuned.ckpt) | 99 | 3 | single | false | 896 | true |
| UCI | [`biodiffusion-uci-t899-enc50-single-full-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-uci-t899-enc2-single-full-finetuned.ckpt) | 899 | 2 | single | false | 960 | true |
| WISDM | [`biodiffusion-wisdm-t399-enc100-single-full-finetuned`](https://zenodo.org/records/23174382/files/biodiffusion-wisdm-t399-enc4-single-full-finetuned.ckpt) | 399 | 4 | single | false | 1792 | true |

## DiffusionTS

Model name: `diffusionts`.

### Pretrained

Base configuration: [diffusionts.yaml](../base_configs/models/train/diffusionts.yaml).

| Dataset | Checkpoint ID |
| --- | --- |
| KH | [`diffusionts-kh-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-kh-pretrained.ckpt) |
| MS | [`diffusionts-ms-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-ms-pretrained.ckpt) |
| RW-Thigh | [`diffusionts-rw-thigh-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-rw-thigh-pretrained.ckpt) |
| RW-Waist | [`diffusionts-rw-waist-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-rw-waist-pretrained.ckpt) |
| UCI | [`diffusionts-uci-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-uci-pretrained.ckpt) |
| WISDM | [`diffusionts-wisdm-pretrained`](https://zenodo.org/records/23174382/files/diffusionts-wisdm-pretrained.ckpt) |

### Finetuned

Base configuration: [diffusionts_encoder.yaml](../base_configs/models/finetune/diffusionts_encoder.yaml).

| Dataset | Checkpoint ID | `diffusion_timestep` | `target_block` | `pass_strategy` | `freeze_backbone` | `fc_input_dim` | `flatten` |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| KH | [`diffusionts-kh-t99-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-kh-t99-enc4-double-full-finetuned.ckpt) | 99 | 4 | double | false | 5760 | true |
| KH | [`diffusionts-kh-t99-enc100-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-kh-t99-enc4-single-freeze-finetuned.ckpt) | 99 | 4 | single | true | 5760 | true |
| MS | [`diffusionts-ms-t299-enc50-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-ms-t299-enc2-single-freeze-finetuned.ckpt) | 299 | 2 | single | true | 5760 | true |
| MS | [`diffusionts-ms-t299-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-ms-t299-enc4-double-full-finetuned.ckpt) | 299 | 4 | double | false | 5760 | true |
| RW-Thigh | [`diffusionts-rw-thigh-t499-enc100-double-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-rw-thigh-t499-enc4-double-freeze-finetuned.ckpt) | 499 | 4 | double | true | 5760 | true |
| RW-Thigh | [`diffusionts-rw-thigh-t899-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-rw-thigh-t899-enc4-double-full-finetuned.ckpt) | 899 | 4 | double | false | 5760 | true |
| RW-Waist | [`diffusionts-rw-waist-t0-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-rw-waist-t0-enc4-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |
| RW-Waist | [`diffusionts-rw-waist-t599-enc100-double-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-rw-waist-t599-enc4-double-freeze-finetuned.ckpt) | 599 | 4 | double | true | 5760 | true |
| UCI | [`diffusionts-uci-t0-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-uci-t0-enc4-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |
| UCI | [`diffusionts-uci-t99-enc75-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-uci-t99-enc3-single-freeze-finetuned.ckpt) | 99 | 3 | single | true | 5760 | true |
| WISDM | [`diffusionts-wisdm-t0-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-wisdm-t0-enc4-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |
| WISDM | [`diffusionts-wisdm-t99-enc50-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/diffusionts-wisdm-t99-enc2-single-freeze-finetuned.ckpt) | 99 | 2 | single | true | 5760 | true |

## TS-LDM

Model name: `ts_ldm`.

### Pretrained

Base configuration: [ts_ldm.yaml](../base_configs/models/train/ts_ldm.yaml).

| Dataset | Checkpoint ID |
| --- | --- |
| KH | [`ts_ldm-kh-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-kh-pretrained.ckpt) |
| MS | [`ts_ldm-ms-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-ms-pretrained.ckpt) |
| RW-Thigh | [`ts_ldm-rw-thigh-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-rw-thigh-pretrained.ckpt) |
| RW-Waist | [`ts_ldm-rw-waist-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-rw-waist-pretrained.ckpt) |
| UCI | [`ts_ldm-uci-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-uci-pretrained.ckpt) |
| WISDM | [`ts_ldm-wisdm-pretrained`](https://zenodo.org/records/23174382/files/ts_ldm-wisdm-pretrained.ckpt) |

### Finetuned

Base configuration: [ts_ldm_encoder.yaml](../base_configs/models/finetune/ts_ldm_encoder.yaml).

| Dataset | Checkpoint ID | `diffusion_timestep` | `target_block` | `pass_strategy` | `freeze_backbone` | `fc_input_dim` | `flatten` |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| KH | [`ts_ldm-kh-t0-enc75-single-freeze-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-kh-t0-enc3-single-freeze-finetuned.ckpt) | 0 | 9 | single | true | 384 | true |
| MS | [`ts_ldm-ms-t0-enc75-double-full-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-ms-t0-enc3-double-full-finetuned.ckpt) | 1 | 9 | double | false | 384 | true |
| RW-Thigh | [`ts_ldm-rw-thigh-t0-enc50-single-full-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-rw-thigh-t0-enc2-single-full-finetuned.ckpt) | 1 | 6 | single | false | 512 | true |
| RW-Waist | [`ts_ldm-rw-waist-t0-enc50-single-full-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-rw-waist-t0-enc2-single-full-finetuned.ckpt) | 1 | 6 | single | false | 512 | true |
| UCI | [`ts_ldm-uci-t899-enc50-double-full-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-uci-t899-enc2-double-full-finetuned.ckpt) | 899 | 6 | double | false | 512 | true |
| WISDM | [`ts_ldm-wisdm-t699-enc100-double-full-finetuned`](https://zenodo.org/records/23174382/files/ts_ldm-wisdm-t699-enc4-double-full-finetuned.ckpt) | 699 | 11 | double | false | 512 | true |

## TS-LDM VAE

Model name: `ts_ldm_vae`.

### Pretrained

Base configuration: [ts_ldm_vae.yaml](../base_configs/models/train/ts_ldm_vae.yaml).

| Dataset | Checkpoint ID |
| --- | --- |
| All | `ts_ldm_vae-all-pretrained` |
