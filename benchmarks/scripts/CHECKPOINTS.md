# Checkpoint catalog

[Back to loading and download instructions](README.md)

Use Torch Hub with the model/dataset ID and a separate `stage`.
The full checkpoint ID is for `CheckpointManager` and `DiffusionModelAdapter`.
Settings and download links below come from [models.yaml](config/models.yaml).

The published selection has 25 generator checkpoints (including the VAE) and
24 classifiers selected across seeds 42, 43 and 44. See the
[publication summary](README.md#published-checkpoint-selection).

## DiffWave

Configurations: [generator YAML](../base_configs/models/train/diffwave_base.yaml) · [classifier YAML](../base_configs/models/finetune/diffwave_base_encoder.yaml).

| Hub ID | Stage | Checkpoint ID / download | Timestep | Block | Pass | Frozen | FC input | Flatten |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `diffwave-kh` | `generator` | [`diffwave-kh-generator`](https://zenodo.org/records/23174382/files/diffwave-kh-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-ms` | `generator` | [`diffwave-ms-generator`](https://zenodo.org/records/23174382/files/diffwave-ms-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-rw-thigh` | `generator` | [`diffwave-rw-thigh-generator`](https://zenodo.org/records/23174382/files/diffwave-rw-thigh-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-rw-waist` | `generator` | [`diffwave-rw-waist-generator`](https://zenodo.org/records/23174382/files/diffwave-rw-waist-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-uci` | `generator` | [`diffwave-uci-generator`](https://zenodo.org/records/23174382/files/diffwave-uci-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-wisdm` | `generator` | [`diffwave-wisdm-generator`](https://zenodo.org/records/23174382/files/diffwave-wisdm-pretrained.ckpt) | — | — | — | — | — | — |
| `diffwave-kh` | `classifier` | [`diffwave-kh-classifier`](https://zenodo.org/records/23174382/files/diffwave-kh-t299-enc75-double-freeze-finetuned.ckpt) | 299 | 22 | double | true | 64 | false |
| `diffwave-ms` | `classifier` | [`diffwave-ms-classifier`](https://zenodo.org/records/23174382/files/diffwave-ms-t0-enc100-double-full-finetuned.ckpt) | 0 | 29 | double | false | 64 | false |
| `diffwave-rw-thigh` | `classifier` | [`diffwave-rw-thigh-classifier`](https://zenodo.org/records/23174382/files/diffwave-rw-thigh-t0-enc50-single-freeze-finetuned.ckpt) | 0 | 14 | single | true | 64 | false |
| `diffwave-rw-waist` | `classifier` | [`diffwave-rw-waist-classifier`](https://zenodo.org/records/23174382/files/diffwave-rw-waist-t99-enc50-single-full-finetuned.ckpt) | 99 | 14 | single | false | 64 | false |
| `diffwave-uci` | `classifier` | [`diffwave-uci-classifier`](https://zenodo.org/records/23174382/files/diffwave-uci-t299-enc75-single-full-finetuned.ckpt) | 299 | 22 | single | false | 64 | false |
| `diffwave-wisdm` | `classifier` | [`diffwave-wisdm-classifier`](https://zenodo.org/records/23174382/files/diffwave-wisdm-t0-enc100-single-full-finetuned.ckpt) | 0 | 29 | single | false | 64 | false |

## BioDiffusion

Configurations: [generator YAML](../base_configs/models/train/biodiffusion.yaml) · [classifier YAML](../base_configs/models/finetune/biodiffusion_encoder.yaml).

| Hub ID | Stage | Checkpoint ID / download | Timestep | Block | Pass | Frozen | FC input | Flatten |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `biodiffusion-kh` | `generator` | [`biodiffusion-kh-generator`](https://zenodo.org/records/23174382/files/biodiffusion-kh-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-ms` | `generator` | [`biodiffusion-ms-generator`](https://zenodo.org/records/23174382/files/biodiffusion-ms-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-rw-thigh` | `generator` | [`biodiffusion-rw-thigh-generator`](https://zenodo.org/records/23174382/files/biodiffusion-rw-thigh-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-rw-waist` | `generator` | [`biodiffusion-rw-waist-generator`](https://zenodo.org/records/23174382/files/biodiffusion-rw-waist-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-uci` | `generator` | [`biodiffusion-uci-generator`](https://zenodo.org/records/23174382/files/biodiffusion-uci-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-wisdm` | `generator` | [`biodiffusion-wisdm-generator`](https://zenodo.org/records/23174382/files/biodiffusion-wisdm-pretrained.ckpt) | — | — | — | — | — | — |
| `biodiffusion-kh` | `classifier` | [`biodiffusion-kh-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-kh-t0-enc75-single-freeze-finetuned.ckpt) | 1 | 3 | single | true | 896 | true |
| `biodiffusion-ms` | `classifier` | [`biodiffusion-ms-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-ms-t599-enc100-single-full-finetuned.ckpt) | 599 | 4 | single | false | 1792 | true |
| `biodiffusion-rw-thigh` | `classifier` | [`biodiffusion-rw-thigh-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-rw-thigh-t0-enc100-double-full-finetuned.ckpt) | 1 | 4 | double | false | 1792 | true |
| `biodiffusion-rw-waist` | `classifier` | [`biodiffusion-rw-waist-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-rw-waist-t99-enc75-single-full-finetuned.ckpt) | 99 | 3 | single | false | 896 | true |
| `biodiffusion-uci` | `classifier` | [`biodiffusion-uci-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-uci-t899-enc50-single-full-finetuned.ckpt) | 899 | 2 | single | false | 960 | true |
| `biodiffusion-wisdm` | `classifier` | [`biodiffusion-wisdm-classifier`](https://zenodo.org/records/23174382/files/biodiffusion-wisdm-t399-enc100-single-full-finetuned.ckpt) | 399 | 4 | single | false | 1792 | true |

## DiffusionTS

Configurations: [generator YAML](../base_configs/models/train/diffusionts.yaml) · [classifier YAML](../base_configs/models/finetune/diffusionts_encoder.yaml).

| Hub ID | Stage | Checkpoint ID / download | Timestep | Block | Pass | Frozen | FC input | Flatten |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `diffusionts-kh` | `generator` | [`diffusionts-kh-generator`](https://zenodo.org/records/23174382/files/diffusionts-kh-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-ms` | `generator` | [`diffusionts-ms-generator`](https://zenodo.org/records/23174382/files/diffusionts-ms-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-rw-thigh` | `generator` | [`diffusionts-rw-thigh-generator`](https://zenodo.org/records/23174382/files/diffusionts-rw-thigh-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-rw-waist` | `generator` | [`diffusionts-rw-waist-generator`](https://zenodo.org/records/23174382/files/diffusionts-rw-waist-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-uci` | `generator` | [`diffusionts-uci-generator`](https://zenodo.org/records/23174382/files/diffusionts-uci-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-wisdm` | `generator` | [`diffusionts-wisdm-generator`](https://zenodo.org/records/23174382/files/diffusionts-wisdm-pretrained.ckpt) | — | — | — | — | — | — |
| `diffusionts-kh` | `classifier` | [`diffusionts-kh-classifier`](https://zenodo.org/records/23174382/files/diffusionts-kh-t99-enc100-single-freeze-finetuned.ckpt) | 99 | 4 | single | true | 5760 | true |
| `diffusionts-ms` | `classifier` | [`diffusionts-ms-classifier`](https://zenodo.org/records/23174382/files/diffusionts-ms-t299-enc100-double-full-finetuned.ckpt) | 299 | 4 | double | false | 5760 | true |
| `diffusionts-rw-thigh` | `classifier` | [`diffusionts-rw-thigh-classifier`](https://zenodo.org/records/23174382/files/diffusionts-rw-thigh-t899-enc100-double-full-finetuned.ckpt) | 899 | 4 | double | false | 5760 | true |
| `diffusionts-rw-waist` | `classifier` | [`diffusionts-rw-waist-classifier`](https://zenodo.org/records/23174382/files/diffusionts-rw-waist-t0-enc100-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |
| `diffusionts-uci` | `classifier` | [`diffusionts-uci-classifier`](https://zenodo.org/records/23174382/files/diffusionts-uci-t0-enc100-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |
| `diffusionts-wisdm` | `classifier` | [`diffusionts-wisdm-classifier`](https://zenodo.org/records/23174382/files/diffusionts-wisdm-t0-enc100-double-full-finetuned.ckpt) | 1 | 4 | double | false | 5760 | true |

## TS-LDM

Configurations: [generator YAML](../base_configs/models/train/ts_ldm.yaml) · [classifier YAML](../base_configs/models/finetune/ts_ldm_encoder.yaml).

| Hub ID | Stage | Checkpoint ID / download | Timestep | Block | Pass | Frozen | FC input | Flatten |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `ts_ldm-kh` | `generator` | [`ts_ldm-kh-generator`](https://zenodo.org/records/23174382/files/ts_ldm-kh-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-ms` | `generator` | [`ts_ldm-ms-generator`](https://zenodo.org/records/23174382/files/ts_ldm-ms-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-rw-thigh` | `generator` | [`ts_ldm-rw-thigh-generator`](https://zenodo.org/records/23174382/files/ts_ldm-rw-thigh-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-rw-waist` | `generator` | [`ts_ldm-rw-waist-generator`](https://zenodo.org/records/23174382/files/ts_ldm-rw-waist-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-uci` | `generator` | [`ts_ldm-uci-generator`](https://zenodo.org/records/23174382/files/ts_ldm-uci-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-wisdm` | `generator` | [`ts_ldm-wisdm-generator`](https://zenodo.org/records/23174382/files/ts_ldm-wisdm-pretrained.ckpt) | — | — | — | — | — | — |
| `ts_ldm-kh` | `classifier` | [`ts_ldm-kh-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-kh-t0-enc75-single-freeze-finetuned.ckpt) | 0 | 9 | single | true | 384 | true |
| `ts_ldm-ms` | `classifier` | [`ts_ldm-ms-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-ms-t0-enc75-double-full-finetuned.ckpt) | 1 | 9 | double | false | 384 | true |
| `ts_ldm-rw-thigh` | `classifier` | [`ts_ldm-rw-thigh-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-rw-thigh-t0-enc50-single-full-finetuned.ckpt) | 1 | 6 | single | false | 512 | true |
| `ts_ldm-rw-waist` | `classifier` | [`ts_ldm-rw-waist-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-rw-waist-t0-enc50-single-full-finetuned.ckpt) | 1 | 6 | single | false | 512 | true |
| `ts_ldm-uci` | `classifier` | [`ts_ldm-uci-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-uci-t899-enc50-double-full-finetuned.ckpt) | 899 | 6 | double | false | 512 | true |
| `ts_ldm-wisdm` | `classifier` | [`ts_ldm-wisdm-classifier`](https://zenodo.org/records/23174382/files/ts_ldm-wisdm-t699-enc100-double-full-finetuned.ckpt) | 699 | 11 | double | false | 512 | true |

## TS-LDM VAE

Configurations: [generator YAML](../base_configs/models/train/ts_ldm_vae.yaml).

| Hub ID | Stage | Checkpoint ID / download | Timestep | Block | Pass | Frozen | FC input | Flatten |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `ts_ldm_vae-all` | `generator` | [`ts_ldm_vae-all-generator`](https://zenodo.org/records/23174382/files/ts_ldm_vae-all-pretrained.ckpt) | — | — | — | — | — | — |
