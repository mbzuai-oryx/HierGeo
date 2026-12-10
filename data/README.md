# HierGeo data

> **Download:** [HierGeo-Train](https://huggingface.co/datasets/shubhampatle/HierGeo-Data) on Hugging Face (images, captions, metadata, benchmark queries and relevance judgments).
>
> ```bash
> hf download shubhampatle/HierGeo-Data --repo-type dataset --local-dir data
> ```

## What is released

The release contains:

- the 464,553 patches (512×512 RGB PNG), packed in 96 tar files under `images/` (about 186 GB);
- captions;
- geographic and category metadata;
- benchmark queries and relevance judgments.

To unpack the images into the layout below:

```bash
mkdir -p data/images && for t in data/images/batch_*/*.tar; do tar -xf "$t" -C data/images; done
```

`images/index.csv` maps every `image_path` to its tar file. The imagery comes from [Core-Five](https://huggingface.co/datasets/gajeshladhar/core-five) and is redistributed under its CC BY-NC 3.0 terms; the whole dataset is released under CC BY-NC 3.0; the scene id in each file name locates the patch in the source tiles.

The POI-derived fields come from [Foursquare Open Source Places](https://opensource.foursquare.com/os-places/) (Apache 2.0).

The optional extended place parser reads three files in `hiergeo/resources/`, built by `scripts/build_gazetteer.py`: `gazetteer.json.gz` from [GeoNames](https://www.geonames.org/) (CC BY 4.0), `demonyms.json` from [mledoze/countries](https://github.com/mledoze/countries) (ODbL 1.0) and `english_words.txt.gz` from [SCOWL](http://wordlist.aspell.net/). Each file carries its attribution.

## Expected layout

The scripts default to the following paths. Pass `--metadata`, `--queries`, `--qrels` and `--image-root` to use others.

```
data/
├── hiergeo_metadata.csv        # one row per patch; row order defines the image id
├── bench/
│   ├── queries.jsonl           # 23,470 HierGeo-Bench queries
│   └── qrels.jsonl             # relevance judgments (relevant image ids per query)
└── images/                     # 512x512 patches (images_batche_<n>/ after unpacking the tar files)
```

### `hiergeo_metadata.csv`

| Column | Example |
| --- | --- |
| `image_path` | `images_batche_1/00964b34_y1536_x1024.png` (`<scene>_y<row>_x<col>`: Core-Five scene id and pixel offset of the patch) |
| `caption` | `a satellite image of Residential with residential area and apartment building in Rio das Ostras, Brazil.` |
| `city`, `country` | `Rio das Ostras`, `Brazil` |
| `poi_type` | `Residential` (one of 10 scene categories) |
| `multi_labels` | `Residential, residential area, apartment building` |

Image ids used everywhere else (embedding rows, qrels, rankings) are the **0-based row numbers** of this file. The corpus has:

- 464,553 rows;
- 140 countries;
- 2,460 country–city pairs.

### `bench/queries.jsonl`

```json
{"query_id": "b3d52e4c...", "stage": "stage1_country", "query_text": "Transportation in Afghanistan",
 "query_category_generic": "Transportation", "country": "Afghanistan", "city": null}
```

The `stage` field takes one of three values:

| `stage` | Queries | With positives |
| --- | ---: | ---: |
| `stage1_country` | 2,129 | 1,281 |
| `stage2_city` | 19,502 | 1,815 |
| `stage3_specialized` | 1,839 | 1,358 |

Fields used by the code:

- **`query_text`:** the text the place parser reads.
- **`query_category_generic`:** the text the vision–language model embeds.
- **`country` and `city`:** used only by the metadata baselines and for per-country reporting.

### `bench/qrels.jsonl`

```json
{"query_id": "b3d52e4c...", "has_positive": true, "relevant_image_ids": [318143]}
```

Only queries with `has_positive = true` (4,454) are scored.

Two kinds of query never have positives:

- **714 country-stage queries** name a country that is absent from the corpus. One example is Côte d'Ivoire, which the corpus metadata spells "Ivory Coast". The place parser sends these queries to global search.
- **Some city-stage queries** name a city that has no matching patches.

## Training TSVs

[`hiergeo/train.py`](../hiergeo/train.py) reads TSV files with one `<image_path>\t<caption>` pair per line. Repeated image paths are grouped as positives. The paper trains on the HierGeo-Train training split only (419,554 image–caption pairs). Its training and validation splits are scene-disjoint: no Core-Five scene appears in both.
