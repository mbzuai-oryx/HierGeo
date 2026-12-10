"""Build the whole-corpus index of the browser demo: a 128-d PCA projection of the image
embeddings, quantised to 8 bits (about 60 MB). The page ranks the corpus with it, then re-scores
the best candidates with the full embeddings of the per-country packs.

Rows follow the country order of manifest.json (each country's rows in pack order).
  global/pca128.bin  uint8 [n, 128]
  global/proj.bin    float32: projection [128, dim], then lo [128], then w [128]
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--embeddings", required=True); ap.add_argument("--packs", required=True); ap.add_argument("--dim", type=int, default=128)
a = ap.parse_args()
man = json.load(open(os.path.join(a.packs, "manifest.json")))
order = np.concatenate([np.fromfile(os.path.join(a.packs, "idx", c["slug"] + ".rows.bin"), dtype=np.uint32) for c in man["countries"].values()])
X = np.load(a.embeddings)[order]
n = len(X); mu = X.mean(0)
w, V = np.linalg.eigh(((X.T @ X) / n - np.outer(mu, mu)).astype(np.float64))
P = V[:, ::-1][:, :a.dim].astype(np.float32)                      # [dim_full, d]
Z = (X - mu) @ P
lo = np.percentile(Z[::20], 0.05, axis=0).astype(np.float32); hi = np.percentile(Z[::20], 99.95, axis=0).astype(np.float32)
wq = (hi - lo) / 255.0
os.makedirs(os.path.join(a.packs, "global"), exist_ok=True)
np.clip(np.rint((Z - lo) / wq), 0, 255).astype(np.uint8).tofile(os.path.join(a.packs, "global", f"pca{a.dim}.bin"))
np.concatenate([P.T.ravel(), lo, wq]).astype(np.float32).tofile(os.path.join(a.packs, "global", "proj.bin"))
man["global"] = {"dim": a.dim, "n": int(n), "emb": f"global/pca{a.dim}.bin", "proj": "global/proj.bin"}
json.dump(man, open(os.path.join(a.packs, "manifest.json"), "w"), ensure_ascii=False, separators=(",", ":"))
print("done", n, a.dim)
