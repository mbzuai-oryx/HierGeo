// In-browser place-constrained image search for the HierGeo project page.
//
// The place parser picks a country or city shard; this module downloads only that shard's
// image embeddings from the Hugging Face demo index, embeds the query text, ranks the shard by
// cosine similarity and fetches the top thumbnails and captions with HTTP range requests.
// Works in the browser (window.HierGeoSearch) and in Node (module.exports) for testing.
(function (root) {
  'use strict';

  const DEFAULTS = {
    indexUrl: 'https://huggingface.co/datasets/shubhampatle/HierGeo-Demo/resolve/86fbffc8cbb10f44e421720d23a8a351146a73a2/',
    modelId: 'shubhampatle/HierGeo-CLIP-ViT-L-14',
    modelRevision: '100bbf4407c15bcd0a87fb52774e91b22e8ad93e',
    modelDtype: 'fp16',
    transformersUrl: 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2',
  };

  // "<category> in <place>" -> "<category>" (same rule as hiergeo/routing.py split_query)
  const splitQuery = (query) => {
    const i = query.lastIndexOf(' in ');
    return i < 0 ? query.trim() : query.slice(0, i).trim();
  };

  // Hugging Face answers every file request with a redirect to a signed CDN address. Remember that
  // address per file so that the many small range requests skip the redirect.
  const resolved = new Map();

  async function fetchBytes(url, range, onProgress) {
    // 'no-store' on range requests: browsers queue concurrent range requests to one file behind
    // a cache lock, which makes the parallel thumbnail and re-scoring requests run one by one.
    const init = range ? { headers: { Range: `bytes=${range[0]}-${range[1] - 1}` }, cache: 'no-store' } : {};
    let res = null;
    const direct = range && resolved.get(url);
    if (direct) {
      try { res = await fetch(direct, init); } catch (e) { res = null; }
      if (!res || res.status !== 206) { resolved.delete(url); res = null; }
    }
    if (!res) {
      res = await fetch(url, init);
      if (res.ok && res.url && res.url !== url) resolved.set(url, res.url);
    }
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    if (range && res.status !== 206) throw new Error('The server ignored the range request');
    const total = range ? range[1] - range[0] : Number(res.headers.get('content-length')) || 0;
    if (!onProgress || !res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const out = new Uint8Array(total);
    const reader = res.body.getReader();
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      out.set(value, got);
      got += value.length;
      onProgress(got, total);
    }
    return out;
  }

  class HierGeoSearch {
    constructor(options = {}) {
      this.opt = Object.assign({}, DEFAULTS, options);
      this.manifest = null;
      this.vocab = null;
      this.embCache = new Map();   // "slug" or "slug:start:count" -> Uint8Array
      this.idxCache = new Map();   // slug -> Uint32Array
      this.encoder = null;
    }

    url(path) { return this.opt.indexUrl + path; }

    async loadManifest() {
      if (!this.manifest) {
        const m = await (await fetch(this.url('manifest.json'))).json();
        m.cityIndex = {};
        for (const [country, c] of Object.entries(m.countries)) {
          m.cityIndex[country] = Object.fromEntries(c.cities.map(([name, start, count]) => [name, [start, count]]));
        }
        this.manifest = m;
      }
      return this.manifest;
    }

    async loadVocab() {
      if (!this.vocab) {
        const [phrases, bytes] = await Promise.all([
          fetch(this.url('vocab.json')).then((r) => r.json()),
          fetchBytes(this.url('vocab.bin')),
        ]);
        const lookup = new Map();
        phrases.forEach((p, i) => { const k = p.toLowerCase(); if (!lookup.has(k)) lookup.set(k, i); });
        this.vocab = { lookup, data: new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4) };
      }
      return this.vocab;
    }

    // Normalised text embedding: the pre-computed vocabulary when the phrase is known,
    // otherwise the fine-tuned CLIP text encoder running in the browser.
    async embedText(text, onStatus = () => {}) {
      const { dim } = await this.loadManifest();
      const vocab = await this.loadVocab();
      const hit = vocab.lookup.get(text.toLowerCase());
      if (hit !== undefined) return { vector: vocab.data.subarray(hit * dim, (hit + 1) * dim), source: 'vocabulary' };
      if (!this.encoder) {
        onStatus('Loading the text encoder (about 240 MB, first free-text query only)…');
        this.encoder = this.opt.loadEncoder ? this.opt.loadEncoder(this.opt, onStatus) : loadBrowserEncoder(this.opt, onStatus);
      }
      const encode = await this.encoder;
      onStatus('Encoding the query…');
      const v = Float32Array.from(await encode(text));
      let norm = 0;
      for (let d = 0; d < dim; d++) norm += v[d] * v[d];
      norm = Math.sqrt(norm) || 1;
      for (let d = 0; d < dim; d++) v[d] /= norm;
      return { vector: v, source: 'encoder' };
    }

    shard(route) {
      const c = this.manifest.countries[route.country];
      if (!c) throw new Error(`${route.country} is not in the demo index`);
      if (route.scope === 'city') {
        const slice = this.manifest.cityIndex[route.country][route.city];
        if (!slice) throw new Error(`${route.city} is not in the demo index`);
        return { slug: c.slug, start: slice[0], count: slice[1] };
      }
      return { slug: c.slug, start: 0, count: c.n };
    }

    async loadEmbeddings(shard, onProgress) {
      const { dim } = this.manifest;
      const whole = this.embCache.get(shard.slug);
      if (whole) return whole.subarray(shard.start * dim, (shard.start + shard.count) * dim);
      const full = shard.start === 0 && shard.count === this.manifestCount(shard.slug);
      const key = full ? shard.slug : `${shard.slug}:${shard.start}:${shard.count}`;
      if (!this.embCache.has(key)) {
        const url = this.url(`emb/${shard.slug}.bin`);
        const range = full ? null : [shard.start * dim, (shard.start + shard.count) * dim];
        this.embCache.set(key, await fetchBytes(url, range, onProgress));
      }
      return this.embCache.get(key);
    }

    manifestCount(slug) {
      for (const c of Object.values(this.manifest.countries)) if (c.slug === slug) return c.n;
      return -1;
    }

    // Cosine ranking on the quantised embeddings: x ≈ lo + w·q, so the score is Σ q[d]·(w[d]·t[d]) + const.
    rank(emb, vector, topK) {
      const { dim, w } = this.manifest;
      const tw = new Float32Array(dim);
      let offset = 0;
      for (let d = 0; d < dim; d++) { tw[d] = w[d] * vector[d]; offset += this.manifest.lo[d] * vector[d]; }
      return topKScores(emb, dim, tw, topK).map((r) => ({ index: r.index, score: r.score + offset }));
    }

    // Whole-corpus search: rank a 128-d PCA copy of all embeddings, then re-score the best
    // candidates with their full embeddings (one small range request each).
    async loadGlobal(onProgress) {
      if (!this.global) {
        const g = this.manifest.global;
        const [projBytes, emb] = await Promise.all([fetchBytes(this.url(g.proj)), fetchBytes(this.url(g.emb), null, onProgress)]);
        const f = new Float32Array(projBytes.buffer, projBytes.byteOffset, projBytes.byteLength / 4);
        const dim = this.manifest.dim;
        const starts = [];
        let at = 0;
        for (const [country, c] of Object.entries(this.manifest.countries)) { starts.push([at, country, c.slug]); at += c.n; }
        this.global = { emb, d: g.dim, proj: f.subarray(0, g.dim * dim), w: f.subarray(g.dim * dim + g.dim, g.dim * dim + 2 * g.dim), starts };
      }
      return this.global;
    }

    locate(globalRow) {
      const starts = this.global.starts;
      let lo = 0, hi = starts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (starts[mid][0] <= globalRow) lo = mid; else hi = mid - 1;
      }
      return { country: starts[lo][1], slug: starts[lo][2], row: globalRow - starts[lo][0] };
    }

    async rankGlobal(vector, topK, onStatus, rerank = 100) {
      const mb = (x) => (x / 1048576).toFixed(1);
      const g = await this.loadGlobal((got, total) => onStatus(`Loading the whole-corpus index: ${mb(got)} of ${mb(total)} MB (first global query only)`));
      onStatus('Ranking 464,553 patches…');
      const { dim, w, lo } = this.manifest;
      const tw = new Float32Array(g.d);
      for (let k = 0; k < g.d; k++) {
        let s = 0;
        for (let d = 0, p = k * dim; d < dim; d++) s += g.proj[p + d] * vector[d];
        tw[k] = s * g.w[k];
      }
      const coarse = topKScores(g.emb, g.d, tw, rerank);
      onStatus('Re-scoring the best candidates…');
      const full = new Float32Array(dim);
      let offset = 0;
      for (let d = 0; d < dim; d++) { full[d] = w[d] * vector[d]; offset += lo[d] * vector[d]; }
      const exact = await mapLimit(coarse, 16, async (c) => {
        const at = this.locate(c.index);
        const cached = this.embCache.get(at.slug);
        const row = cached ? cached.subarray(at.row * dim, (at.row + 1) * dim)
          : await fetchBytes(this.url(`emb/${at.slug}.bin`), [at.row * dim, (at.row + 1) * dim]);
        let s = 0;
        for (let d = 0; d < dim; d++) s += row[d] * full[d];
        return Object.assign(at, { score: s + offset });
      });
      return exact.sort((a, b) => b.score - a.score).slice(0, topK);
    }

    async loadOffsets(slug) {
      if (!this.idxCache.has(slug)) {
        const b = await fetchBytes(this.url(`idx/${slug}.bin`));
        this.idxCache.set(slug, new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4));
      }
      return this.idxCache.get(slug);
    }

    cityOf(country, row) {
      const cities = this.manifest.countries[country].cities;
      let lo = 0, hi = cities.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (cities[mid][1] <= row) lo = mid; else hi = mid - 1;
      }
      return cities[lo][0];
    }

    async fetchResult(slug, country, row, score) {
      const off = await this.loadOffsets(slug);
      const n = this.manifestCount(slug);
      const [image, caption] = await Promise.all([
        fetchBytes(this.url(`thumbs/${slug}.bin`), [off[row], off[row + 1]]),
        fetchBytes(this.url(`cap/${slug}.txt`), [off[n + 1 + row], off[n + 2 + row]]),
      ]);
      return { row, score, image, caption: new TextDecoder().decode(caption), city: this.cityOf(country, row), country };
    }

    // route: { scope: 'city' | 'country' | 'global', country, city } from the place parser
    async search(route, text, { topK = 12, onStatus = () => {} } = {}) {
      await this.loadManifest();
      const { vector, source } = await this.embedText(text, onStatus);
      if (route.scope === 'global') {
        const ranked = await this.rankGlobal(vector, topK, onStatus);
        const results = await Promise.all(ranked.map((r) => this.fetchResult(r.slug, r.country, r.row, r.score)));
        return { results, candidates: this.manifest.num_images, textSource: source, text };
      }
      const shard = this.shard(route);
      onStatus(`Loading ${shard.count.toLocaleString('en-US')} image embeddings…`);
      const mb = (x) => (x / 1048576).toFixed(1);
      const emb = await this.loadEmbeddings(shard, (got, total) => onStatus(`Loading image embeddings: ${mb(got)} of ${mb(total)} MB`));
      onStatus('Ranking…');
      const ranked = this.rank(emb, vector, topK);
      const results = await Promise.all(ranked.map((r) => this.fetchResult(shard.slug, route.country, shard.start + r.index, r.score)));
      return { results, candidates: shard.count, textSource: source, text };
    }
  }

  // Indices and scores of the topK rows of a uint8 matrix [n, dim] under the weights tw, best first.
  function topKScores(emb, dim, tw, topK) {
    const n = emb.length / dim;
    const best = [];   // ascending by score, at most topK entries
    for (let i = 0, p = 0; i < n; i++, p += dim) {
      let s = 0;
      for (let d = 0; d < dim; d++) s += emb[p + d] * tw[d];
      if (best.length < topK || s > best[0][0]) {
        let j = best.length;
        best.push(null);
        while (j > 0 && best[j - 1][0] > s) { best[j] = best[j - 1]; j--; }
        best[j] = [s, i];
        if (best.length > topK) best.shift();
      }
    }
    return best.reverse().map(([s, i]) => ({ index: i, score: s }));
  }

  async function mapLimit(items, limit, fn) {
    const out = new Array(items.length);
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
      while (next < items.length) { const i = next++; out[i] = await fn(items[i]); }
    }));
    return out;
  }

  // Text encoder in the browser with transformers.js (loaded from a CDN on first use).
  async function loadBrowserEncoder(opt, onStatus) {
    const tf = await import(/* webpackIgnore: true */ opt.transformersUrl);
    const progress = (p) => {
      if (p.status === 'progress' && p.file && p.file.endsWith('.onnx') && p.total) {
        onStatus(`Loading the text encoder: ${(p.loaded / 1048576).toFixed(0)} of ${(p.total / 1048576).toFixed(0)} MB (first free-text query only)`);
      }
    };
    const [tokenizer, model] = await Promise.all([
      tf.AutoTokenizer.from_pretrained(opt.modelId, { revision: opt.modelRevision }),
      tf.CLIPTextModelWithProjection.from_pretrained(opt.modelId, { dtype: opt.modelDtype, revision: opt.modelRevision, progress_callback: progress }),
    ]);
    return async (text) => {
      const inputs = tokenizer([text], { padding: 'max_length', max_length: 77, truncation: true });
      const { text_embeds } = await model(inputs);
      return text_embeds.data;
    };
  }

  const api = { HierGeoSearch, splitQuery, fetchBytes };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.HierGeoSearch = api;
})(typeof window !== 'undefined' ? window : globalThis);
