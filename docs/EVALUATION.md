# Evaluation

The commands below assume the data layout of [data/README.md](../data/README.md). Every script prints Markdown tables and writes JSON next to them.

## HierGeo-Bench

### 1. Build an image index

Embed every corpus patch once per model. Rows follow the order of `data/hiergeo_metadata.csv`.

```bash
# single GPU
python scripts/build_index.py --encoder hf_siglip --model google/siglip2-large-patch16-512 \
    --metadata data/hiergeo_metadata.csv --image-root data/images \
    --out indices/siglip2/image_embeddings.npy

# several GPUs (one shard per GPU, then merge)
GPUS=0,1,2,3 bash scripts/build_index.sh indices/siglip2/image_embeddings.npy \
    hf_siglip google/siglip2-large-patch16-512 --metadata data/hiergeo_metadata.csv --image-root data/images
```

How each model family is embedded:

| Model family | Weights | Precision | Image features |
| --- | --- | --- | --- |
| Hugging Face models | fp32 | bf16 autocast | Pooled vision output (SigLIP) or projected image features (CLIP) |
| OpenCLIP models | — | — | `encode_image` with the model's own preprocessing |

### 2. Rank, route and score

```bash
python scripts/evaluate_bench.py --encoder hf_siglip --model google/siglip2-large-patch16-512 \
    --embeddings indices/siglip2/image_embeddings.npy \
    --modes global country country_city --out results/bench/siglip2_pt
```

What the script does:

- **Inputs:** the query's `query_text` goes to the deterministic place parser ([hiergeo/routing.py](../hiergeo/routing.py)), and its `query_category_generic` is embedded with the text encoder. `--extended-parser` switches to the optional gazetteer-extended parser ([hiergeo/gazetteer.py](../hiergeo/gazetteer.py)); it is off by default and gives the same route on every scored benchmark query.
- **Routing modes:**
  - `global` searches all images;
  - `country` searches the named country;
  - `country_city` searches the named city when one is given, otherwise the country. This is the reference system.
- **Scoring:** top-10 metrics over the 4,454 queries with positives, overall and per stage.
- **Outputs:**
  - `per_query.jsonl`, with the route, candidate count, ranked ids and metrics of every query;
  - `summary.json`, which includes a per-country macro average.

**Text padding.** SigLIP and SigLIP2 are trained with text padded to 64 tokens and need the same padding at inference. The script uses it by default for `--encoder hf_siglip`. With `--text-padding longest`, nDCG@10 under country+city routing drops to 0.281–0.282 for both families, the level of random order within the shard (0.282). CLIP and OpenCLIP rankings do not depend on this option.

**Lower-casing.** SigLIP2 was trained on lower-cased text, and its tokenizer is case-sensitive (see the [Hugging Face documentation](https://huggingface.co/docs/transformers/en/model_doc/siglip2)). Capitalised place and category names such as "Brazil" or "Residential" therefore degrade its results. The encoder (`DualEncoder.lowercase_text` in [hiergeo/models.py](../hiergeo/models.py)) lower-cases SigLIP2 text automatically, so no option is needed. CLIP and SigLIP tokenizers lower-case internally, and their numbers do not depend on this. For SigLIP2 (pretrained/fine-tuned), nDCG@10 under country+city routing is 0.498/0.516 with padding and lower-cased text. The training code lower-cased captions, so the released checkpoints are unaffected.

### 3. Metadata baselines and significance

```bash
python scripts/run_metadata_baselines.py --out results/bench/metadata_baselines.json   # ten seeds
python scripts/compare_runs.py \
    --candidate results/bench/clip_ft/country_city/per_query.jsonl \
    --baseline  results/bench/clip_pt/country_city/per_query.jsonl
```

`compare_runs.py` reports the mean nDCG@10 difference with a 95% paired bootstrap interval: 5,000 resamples of queries, seed 20260726.

### Encoder arguments for the paper's models

| Row in Tab. 6 | Arguments |
| --- | --- |
| CLIP ViT-L/14 | `--encoder hf_clip --model openai/clip-vit-large-patch14` |
| RemoteCLIP ViT-L/14 | `--encoder open_clip --model ViT-L-14-quickgelu --checkpoint RemoteCLIP-ViT-L-14.pt` |
| SigLIP-L/16 | `--encoder hf_siglip --model google/siglip-large-patch16-384` |
| SigLIP2-L/16 | `--encoder hf_siglip --model google/siglip2-large-patch16-512` |
| Fine-tuned rows | the same `--encoder`, with `--model <fine-tuned checkpoint directory>` |

## External benchmarks

The external benchmarks are evaluated on the files released by [SkyScript](https://github.com/wangzhecheng/SkyScript).

Classification datasets:

- AID
- EuroSAT
- FMoW
- MillionAID
- NWPU-RESISC45
- PatternNet
- RSI-CB256

Retrieval datasets: RSICD and RSITMD.

Place them as follows:

```
benchmarks/classification/<name>/<name>/<csv>  +  classnames.txt     (name = aid, eurosat, fmow, ...)
benchmarks/retrieval/RSICD/RSICD/RSICD_img_txt_pairs_test.csv
benchmarks/retrieval/RSITMD/RSITMD/RSITMD_img_txt_pairs_test.csv
```

Image paths in the CSVs are relative to `benchmarks/classification/<name>/` and `benchmarks/retrieval/<NAME>/`. The CSV file name of each dataset is listed in [hiergeo/eval/classification.py](../hiergeo/eval/classification.py).

```bash
python scripts/evaluate_external.py --encoder hf_siglip --model google/siglip2-large-patch16-512 \
    --cls-root benchmarks/classification --ret-root benchmarks/retrieval --out results/external/siglip2_pt
```

The protocol is the same for every model:

| Setting | Value |
| --- | --- |
| Weights | bf16 |
| Resolution | native (224 / 384 / 512) |
| Classification prompt | `"a satellite image of {}"` |
| Retrieval captions | prefixed with `"a satellite image. "` (SkyScript protocol) |
| Duplicate captions | merged |
| Retrieval metric | Recall@1/5/10 in both directions |

Encoder arguments for the baseline rows of Tabs. 3 and 4 are listed in the [installation guide](../INSTALL.md#model-checkpoints). The OpenCLIP checkpoints (RemoteCLIP, SkyCLIP-30, SkyCLIP-50, CLIP-laion-RS, GeoRSCLIP) are loaded with `--model ViT-L-14-quickgelu`, and Git-RSCLIP with `--encoder hf_siglip`. MS-CLIP was evaluated with its own code under the same protocol.

## Reproducibility check

We re-ran the released code on the original artifacts (corpus metadata, benchmark files, image embeddings and checkpoints) and compared it with the numbers in the paper.

| What | Result |
| --- | --- |
| HierGeo-Bench rankings, 6 vision–language rankers × 3 routing modes | All metrics in Tabs. 6 and 7 are produced by `scripts/evaluate_bench.py`. For CLIP the top-10 lists are identical to those of the original evaluator on all 4,454 scored queries. |
| Paired bootstrap, Tab. 12 | All eight deltas and intervals match. |
| Metadata baselines, Tab. 6 | All match (10 seeds). |
| Place parser on the benchmark | Country extracted for 2,129 / 2,129 country-stage queries. All 714 country-stage queries that name a country absent from the corpus go to global search (3,735 over all stages). All 24 probe queries of App. A behave as stated (`pytest`). |
| Index building | Re-embedded patches agree with the archived embeddings (cosine ≥ 0.999). |
| External benchmarks, Tabs. 3 and 4 | Every row except MS-CLIP was produced with `scripts/evaluate_external.py`. Run on the same checkpoints, the original evaluation scripts give identical numbers in the same software environment. |

**Environment.** Tabs. 3 and 4 were generated with one environment: PyTorch 2.6.0 and Transformers 5.0.0. Results can differ with other library versions.

**Retrieval precision.** Retrieval recalls are computed from bf16 similarity scores, and their ties are broken by `torch.argsort`. Recalls can therefore move by a few tenths of a point across PyTorch and Transformers versions. HierGeo-Bench rankings use fp16 scores.
