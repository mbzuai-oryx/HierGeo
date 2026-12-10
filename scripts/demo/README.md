# Browser demo index

These scripts build the files behind the in-browser search on the project page
([demo index](https://huggingface.co/datasets/shubhampatle/HierGeo-Demo)).

1. `build_packs.py` writes, for every country, the per-dimension 8-bit image embeddings, 256 px JPEG
   previews, captions and byte offsets, with rows sorted by city so that a city is one byte range.
2. `build_global.py` adds the whole-corpus index used when a query names no supported country: a
   128-d PCA projection of all embeddings in 8 bits (about 60 MB). The page re-scores its best 100
   candidates with the full embeddings.
3. `export_text_onnx.py` exports the CLIP text tower to ONNX and pre-computes text embeddings for a
   list of query phrases.
4. `fp16_weights_onnx.py` stores the ONNX weights as float16 and casts them back to float32 at load
   time, which halves the download without changing the outputs.

```bash
python scripts/demo/build_packs.py --metadata data/hiergeo_metadata.csv \
    --embeddings indices/clip_ft/image_embeddings.npy --image-root data/images --out demo_index
python scripts/demo/build_global.py --embeddings indices/clip_ft/image_embeddings.npy --packs demo_index
python scripts/demo/export_text_onnx.py --model shubhampatle/HierGeo-CLIP-ViT-L-14 \
    --out demo_model --vocab phrases.txt --vocab-out demo_index
python scripts/demo/fp16_weights_onnx.py demo_model/onnx/text_model.onnx demo_model/onnx/text_model_fp16.onnx
```

Plain 8-bit dynamic quantisation of this text tower changes the rankings noticeably (top-10 overlap
with full precision of about 0.45 on our checks), which is why the demo uses float16-stored weights.
