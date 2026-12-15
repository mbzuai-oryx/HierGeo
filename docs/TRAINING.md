# Training

[`hiergeo/train.py`](../hiergeo/train.py) fine-tunes a Hugging Face CLIP or SigLIP2 checkpoint with the multi-positive contrastive loss of the paper, in the native form of the model: softmax for CLIP (`--loss softmax`) and sigmoid for SigLIP2 (`--loss sigmoid`).

## Objective

For a local batch of image–caption pairs, let:

- $v_i$ and $u_j$ be the L2-normalised image and text embeddings;
- $t$ and $b$ be the model's learnable temperature and bias (CLIP has no bias).

Then:

```
logits[i, j] = exp(t) * <v_i, u_j> + b
target[i, j] = 1 if pair i and pair j belong to the same group, else 0
```

`--loss sigmoid` (SigLIP2) trains every image–caption combination with a binary cross-entropy:

```
loss = BCEWithLogits(logits, target)
```

`--loss softmax` (CLIP) keeps the softmax contrastive loss and averages the log-likelihood over all positive captions of an image and, symmetrically, over all positive images of a caption:

```
row[i] = -sum_j target[i, j] * log_softmax(logits, dim=1)[i, j] / sum_j target[i, j]
col[j] = -sum_i target[i, j] * log_softmax(logits, dim=0)[i, j] / sum_i target[i, j]
loss   = 0.5 * (mean(row) + mean(col))
```

How groups are formed:

- **`--grouping image`:** a group is one image with all of its captions.
- **`--grouping scene`:** a group is every patch cut from the same Core-Five scene. Patch file names follow `<scene>_y<row>_x<col>.png`.

Negatives come from the local per-GPU batch.

## Input

The trainer reads two TSV files, one for training and one for validation, each with lines `<image_path>\t<caption>`.

- **Image paths:** relative paths are resolved against `--image_root`.
- **Captions:** lower-cased.
- **Repeated paths:** an image that appears on several lines is grouped with all of its captions.

## Paper settings (Tab. 10)

| | CLIP-(Ours) | SigLIP2-(Ours) |
| --- | --- | --- |
| Initialisation | `openai/clip-vit-large-patch14` | `google/siglip2-large-patch16-512` |
| Resolution | 224 | 512 |
| Pairs (HierGeo-Train training split) | 419,554 | 419,554 |
| HierGeo-Train caption text | raw training captions (`training_captions/` in HierGeo-Data) | raw training captions (`training_captions/` in HierGeo-Data) |
| Loss (`--loss`) | softmax | sigmoid |
| Grouping | scene | scene |
| LR / weight decay | 5e-6 / 0.05 | 5e-6 / 0.05 |
| Images per GPU × accumulation | 128 × 2 | 128 × 2 |
| Epochs run / selected | 4 / 3 | 4 / 3 |

Both models are trained on the HierGeo-Train training split only and share the same data, captions, grouping, learning rate, batch size and schedule. They differ only in the initial checkpoint, its native input resolution and the form of the loss. For each model, the checkpoint after the third epoch (`epoch_3/`) is used for every task.

Both runs used:

- AdamW with β = (0.9, 0.98) and ε = 1e-8;
- no weight decay on biases, norms and the logit scale and bias;
- cosine decay with 5% warm-up;
- bf16 autocast;
- gradient clipping at 1.0;
- no image augmentation. The trainer here never augments.

The launchers reproduce these settings:

```bash
bash scripts/train_siglip2.sh data/train.tsv data/val.tsv checkpoints/siglip2_ft data/images
bash scripts/train_clip.sh    data/train.tsv data/val.tsv checkpoints/clip_ft    data/images
```

Both launchers run four epochs on the cosine schedule of the paper runs (`--schedule_epochs 33`) and default to four processes (`NGPU=4`), which gives the same number of optimiser steps per epoch.

Each epoch is saved as `epoch_<n>/`, in Hugging Face format with the processor. Losses go to `metrics.csv`, and the epoch with the lowest validation loss is written to `best_epoch.txt`. The paper uses `epoch_3/` for both models.

## Paper checkpoints

Each checkpoint evaluated in the paper is a single-replica run: the two encoder towers were called directly, so each replica trained with an effective optimiser batch of 256 images. This trainer runs the joint forward pass through the `DistributedDataParallel` wrapper, so gradients are averaged across GPUs. Pass `--check_sync` to assert after every epoch that all ranks hold identical weights.

## Quick check

The following runs on two GPUs in under a minute and prints identical weight checksums on both ranks:

```bash
torchrun --standalone --nproc_per_node=2 -m hiergeo.train \
  --model_id google/siglip-base-patch16-224 --train_tsv small_train.tsv --val_tsv small_val.tsv \
  --out_dir /tmp/hiergeo_smoke --epochs 1 --per_gpu_batch 16 --grad_accum 2 --check_sync
```

## Troubleshooting

- **Training hangs while `DistributedDataParallel` starts.** On some multi-GPU machines, NCCL peer-to-peer transfers hang. Set `NCCL_P2P_DISABLE=1` before launching. We needed this for CLIP-L on our RTX A6000 server.
- **Not enough GPU memory.** Lower `--per_gpu_batch` and raise `--grad_accum`. The loss only sees the local batch, so this also changes the number of negatives.
