# Installation

## Environment

HierGeo needs Python ≥ 3.9 and PyTorch ≥ 2.1. SigLIP2 needs Transformers ≥ 4.49.

The code was tested with:

- Python 3.10
- PyTorch 2.6.0 (CUDA 12.4)
- Transformers 5.0.0
- OpenCLIP 3.2.0
- NVIDIA RTX A6000 GPUs

```bash
conda create -n hiergeo python=3.10 -y
conda activate hiergeo

pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"      # installs the `hiergeo` package and pytest
```

The `requirements.txt` above installs the default PyTorch build. If your system uses a different CUDA or ROCm version, first install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/), then run the commands above.

[FlashAttention-2](https://github.com/Dao-AILab/flash-attention) is optional. It can be enabled with `--attn flash_attention_2`. Every script defaults to PyTorch SDPA, which needs no extra install.

## Check the installation

Run this from the repository root:

```bash
python -c "import torch, transformers, open_clip, hiergeo; print(torch.__version__, transformers.__version__, hiergeo.__version__)"
pytest -q
```

The unit tests run on CPU in a few seconds. They cover:

- the place parser, including the 24 probe queries of App. A of the paper;
- the optional extended place parser;
- the ranking metrics and the paired bootstrap;
- the sharded search;
- the metadata baselines;
- the training loss.

## Model checkpoints

The scripts accept any Hugging Face id or local directory:

| Model | `--encoder` | `--model` |
| --- | --- | --- |
| CLIP ViT-L/14 (224 px) | `hf_clip` | `openai/clip-vit-large-patch14` |
| SigLIP-L/16 (384 px) | `hf_siglip` | `google/siglip-large-patch16-384` |
| SigLIP2-L/16 (512 px) | `hf_siglip` | `google/siglip2-large-patch16-512` |
| RemoteCLIP ViT-L/14 | `open_clip` | `ViT-L-14-quickgelu` with `--checkpoint RemoteCLIP-ViT-L-14.pt` ([download](https://huggingface.co/chendelong/RemoteCLIP)) |
| SkyCLIP-30 / SkyCLIP-50 / CLIP-laion-RS ViT-L/14 | `open_clip` | `ViT-L-14-quickgelu` with `--checkpoint <SkyCLIP .pt>` ([SkyScript](https://github.com/wangzhecheng/SkyScript)) |
| GeoRSCLIP ViT-L/14 | `open_clip` | `ViT-L-14-quickgelu` with `--checkpoint RS5M_ViT-L-14.pt` ([download](https://huggingface.co/Zilun/GeoRSCLIP)) |
| Git-RSCLIP L/16 (256 px) | `hf_siglip` | [`lcybuaa/Git-RSCLIP`](https://huggingface.co/lcybuaa/Git-RSCLIP) |

The OpenCLIP checkpoints above were initialised from the OpenAI CLIP weights and need the QuickGELU activation, so pass `ViT-L-14-quickgelu`. With plain `ViT-L-14`, recent OpenCLIP versions use a different activation without a warning, and these models score 3–5 points lower on the classification benchmarks.

Our fine-tuned checkpoints (the weights evaluated in the paper) are on Hugging Face and can be passed directly as `--model`:

| Fine-tuned model | `--encoder` | `--model` |
| --- | --- | --- |
| CLIP-(Ours), ViT-L/14 (224 px) | `hf_clip` | [`shubhampatle/HierGeo-CLIP-ViT-L-14`](https://huggingface.co/shubhampatle/HierGeo-CLIP-ViT-L-14) |
| SigLIP2-(Ours), L/16 (512 px) | `hf_siglip` | [`shubhampatle/HierGeo-SigLIP2-L-16-512`](https://huggingface.co/shubhampatle/HierGeo-SigLIP2-L-16-512) |

The in-browser search on the [project page](https://shubhamrpatle.github.io/HierGeo/#demo) uses the fine-tuned CLIP model and the [demo index](https://huggingface.co/datasets/shubhampatle/HierGeo-Demo); the scripts that build that index are in [`scripts/demo/`](scripts/demo).
