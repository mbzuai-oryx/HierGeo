"""Build the browser-demo packs for the HierGeo project page.

Per country (rows sorted by city, so every city is a contiguous slice):
  emb/<slug>.bin    uint8 [n, dim]   per-dimension scalar-quantised image embeddings
  thumbs/<slug>.bin concatenated 256 px JPEG previews
  idx/<slug>.bin    uint32 [n+1] thumbnail offsets, then uint32 [n+1] caption offsets
  cap/<slug>.txt    concatenated UTF-8 captions
manifest.json       dim, quantisation ranges, countries -> slug, n, cities [name, start, count]
"""
import argparse, io, json, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image

def slugify(s): return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

def thumb(path):
    try:
        im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=80, optimize=True); return b.getvalue()
    except Exception as e:
        sys.stderr.write(f"FAIL {path} {e}\n"); return b""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True); ap.add_argument("--embeddings", required=True)
    ap.add_argument("--image-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--no-thumbs", action="store_true")
    a = ap.parse_args()
    SIZE = a.size
    df = pd.read_csv(a.metadata, keep_default_na=False)
    emb = np.load(a.embeddings, mmap_mode="r")
    assert len(df) == emb.shape[0], (len(df), emb.shape)
    n, dim = emb.shape
    # per-dimension quantisation range from a random sample
    rs = np.random.RandomState(0); samp = np.asarray(emb[np.sort(rs.choice(n, 60000, replace=False))], dtype=np.float32)
    lo = np.percentile(samp, 0.05, axis=0).astype(np.float32); hi = np.percentile(samp, 99.95, axis=0).astype(np.float32)
    w = (hi - lo) / 255.0
    for d in ("emb", "thumbs", "idx", "cap"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    df["row"] = np.arange(n)
    man = {"num_images": int(n), "dim": int(dim), "thumb_size": SIZE, "lo": [round(float(x), 6) for x in lo], "w": [round(float(x), 8) for x in w], "countries": {}}
    slugs = set()
    pool = None if a.no_thumbs else Pool(a.workers)
    for country, g in sorted(df.groupby("country", sort=True), key=lambda kv: -len(kv[1])):
        g = g.sort_values(["city", "row"], kind="stable")
        slug = slugify(country); assert slug and slug not in slugs, country; slugs.add(slug)
        rows = g["row"].to_numpy()
        e = np.asarray(emb[np.sort(rows)], dtype=np.float32)[np.argsort(np.argsort(rows))]
        q = np.clip(np.rint((e - lo) / w), 0, 255).astype(np.uint8)
        q.tofile(os.path.join(a.out, "emb", slug + ".bin"))
        caps = [c.encode("utf-8") for c in g["caption"]]
        coff = np.zeros(len(g) + 1, dtype=np.uint32); coff[1:] = np.cumsum([len(c) for c in caps])
        open(os.path.join(a.out, "cap", slug + ".txt"), "wb").write(b"".join(caps))
        toff = np.zeros(len(g) + 1, dtype=np.uint32)
        if pool:
            paths = [os.path.join(a.image_root, p) for p in g["image_path"]]
            pos = 0
            with open(os.path.join(a.out, "thumbs", slug + ".bin"), "wb") as f:
                for i, b in enumerate(pool.imap(thumb, paths, chunksize=64)):
                    f.write(b); pos += len(b); toff[i + 1] = pos
            assert pos < 2**32
        np.concatenate([toff, coff]).tofile(os.path.join(a.out, "idx", slug + ".bin"))
        cities = []; start = 0
        for city, cg in g.groupby("city", sort=False):
            cities.append([city, start, len(cg)]); start += len(cg)
        man["countries"][country] = {"slug": slug, "n": int(len(g)), "ids": None, "cities": cities}
        # original row ids (0-based rows of hiergeo_metadata.csv), for reference
        rows.astype(np.uint32).tofile(os.path.join(a.out, "idx", slug + ".rows.bin"))
        del man["countries"][country]["ids"]
        print(country, len(g), flush=True)
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    print("DONE")
