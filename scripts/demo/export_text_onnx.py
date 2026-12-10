"""Export the CLIP text tower (with projection) to ONNX for transformers.js, then pre-compute text embeddings for a vocabulary of query phrases."""
import argparse, json, os, sys
import numpy as np, torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--vocab", required=True, help="text file, one phrase per line"); ap.add_argument("--vocab-out", required=True)
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "onnx"), exist_ok=True)
tok = CLIPTokenizerFast.from_pretrained(a.model)
model = CLIPTextModelWithProjection.from_pretrained(a.model).eval()

class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask):
        return s.m(input_ids=input_ids, attention_mask=attention_mask).text_embeds

ex = tok(["Industrial", "a satellite image of an airport"], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
fp32 = os.path.join(a.out, "onnx", "text_model.onnx")
torch.onnx.export(Wrap(model), (ex["input_ids"], ex["attention_mask"]), fp32, input_names=["input_ids", "attention_mask"],
                  output_names=["text_embeds"], dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "text_embeds": {0: "batch"}},
                  opset_version=14, do_constant_folding=True, dynamo=False)
phrases = [l.strip() for l in open(a.vocab, encoding="utf-8") if l.strip()]
with torch.no_grad():
    embs = []
    for i in range(0, len(phrases), 256):
        t = tok(phrases[i:i+256], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        e = model(**t).text_embeds; embs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
E = np.concatenate(embs).astype(np.float32)
os.makedirs(a.vocab_out, exist_ok=True)
E.tofile(os.path.join(a.vocab_out, "vocab.bin")); json.dump(phrases, open(os.path.join(a.vocab_out, "vocab.json"), "w"), ensure_ascii=False)
tok.save_pretrained(a.out)
