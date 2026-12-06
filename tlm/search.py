"""
tlm.search - hybrid search from scratch: chunking + vectors + BM25 + rank fusion.

Same ideas as Milvus / Elasticsearch, small enough to read:
  1. chunk     split documents into ~80-word pieces (with overlap)
  2. vectors   each chunk -> one vector (weighted average of word2vec vectors)
  3. keywords  BM25: classic term-frequency scoring
  4. fuse      Reciprocal Rank Fusion merges the two ranked lists
"""
import collections
import glob
import math
import os
import re
import time

import numpy as np

from . import data

WORD = re.compile(r"[a-z0-9']+")


def chunk_text(text, max_words=80, overlap=20):
    """Paragraph-aware chunks: glue short paragraphs, slide a window over long ones."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        words = p.split()
        if len(words) > max_words:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            step = max_words - overlap
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i:i + max_words]))
                if i + max_words >= len(words):
                    break
        elif len(cur) + len(words) > max_words:
            chunks.append(" ".join(cur))
            cur = words[:]
        else:
            cur += words
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def sources(focus):
    """Your notes folder if it has files; otherwise stories/lines from the focus text."""
    files = sorted(glob.glob(os.path.join(data.NOTES, "**", "*.md"), recursive=True)
                   + glob.glob(os.path.join(data.NOTES, "**", "*.txt"), recursive=True))
    files = [f for f in files if os.path.basename(f).lower() != "readme.txt"]
    if files:
        out = []
        for f in files:
            with open(f, encoding="utf-8", errors="ignore") as fh:
                out.append((os.path.relpath(f, data.NOTES), fh.read()))
        return out, "notes"
    text = data.text_for(focus)
    docs = [d for d in text.split("\n") if len(d.split()) > 12][:600]
    if len(docs) < 20:
        docs = [text[i:i + 1500] for i in range(0, min(len(text), 600 * 1500), 1500)]
    return [(f"{focus} #{i + 1}", d) for i, d in enumerate(docs)], focus


class Index:
    def __init__(self):
        self.chunks, self.where = [], []
        self.vecs = None
        self.post = collections.defaultdict(list)
        self.dl, self.avgdl, self.idf = None, 1.0, {}
        self.pc = None

    def build(self, docs, tok=None, w2v=None, every=0.08):
        """Generator: yields progress while chunking, embedding and indexing."""
        t0, last = time.time(), 0
        for di, (name, text) in enumerate(docs):
            for ci, c in enumerate(chunk_text(text)):
                self.chunks.append(c)
                self.where.append((name, ci))
            if time.time() - last > every:
                last = time.time()
                yield dict(stage="chunk", done=di + 1, total=len(docs), chunks=len(self.chunks))
        # keywords (BM25 postings)
        lens = []
        for i, c in enumerate(self.chunks):
            words = WORD.findall(c.lower())
            lens.append(len(words))
            for w, tf in collections.Counter(words).items():
                self.post[w].append((i, tf))
        self.dl = np.array(lens, np.float32)
        self.avgdl = float(self.dl.mean()) if len(lens) else 1.0
        N = len(self.chunks)
        self.idf = {w: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}
        yield dict(stage="keywords", done=N, total=N, chunks=N)
        # vectors (SIF: frequency-weighted average, then remove the common direction)
        if tok is not None and w2v is not None:
            freq = w2v.counts / max(1.0, w2v.counts.sum())
            a = 1e-3
            V = np.zeros((N, w2v.dim), np.float32)
            for i, c in enumerate(self.chunks):
                ids = tok.encode(" " + c)
                if ids:
                    w = a / (a + freq[ids])
                    V[i] = (w[:, None] * w2v.Win[ids]).sum(0) / w.sum()
                if time.time() - last > every:
                    last = time.time()
                    yield dict(stage="embed", done=i + 1, total=N, chunks=N)
            if N > 2:
                _, _, vt = np.linalg.svd(V - 0, full_matrices=False)
                self.pc = vt[0]
                V = V - np.outer(V @ self.pc, self.pc)
            self.vecs = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
            self.tok, self.w2v, self.freq = tok, w2v, freq
        yield dict(stage="ready", done=N, total=N, chunks=N, elapsed=time.time() - t0)

    def embed_query(self, q):
        ids = self.tok.encode(" " + q)
        if not ids:
            return None
        a = 1e-3
        w = a / (a + self.freq[ids])
        v = (w[:, None] * self.w2v.Win[ids]).sum(0) / w.sum()
        if self.pc is not None:
            v = v - (v @ self.pc) * self.pc
        return v / max(np.linalg.norm(v), 1e-8)

    def bm25(self, q, k1=1.5, b=0.75):
        s = np.zeros(len(self.chunks), np.float32)
        for w in set(WORD.findall(q.lower())):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, tf in self.post[w]:
                s[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[i] / self.avgdl))
        return s

    def query(self, q, mode="hybrid", k=8, rrf_k=60):
        t0 = time.perf_counter()
        N = len(self.chunks)
        kw = self.bm25(q)
        vec = np.zeros(N, np.float32)
        qv = self.embed_query(q) if self.vecs is not None else None
        if qv is not None:
            vec = self.vecs @ qv
        rank_kw = np.empty(N, int)
        rank_kw[np.argsort(-kw)] = np.arange(N)
        rank_vec = np.empty(N, int)
        rank_vec[np.argsort(-vec)] = np.arange(N)
        rrf = 1.0 / (rrf_k + rank_vec + 1) + np.where(kw > 0, 1.0 / (rrf_k + rank_kw + 1), 0)
        score = {"hybrid": rrf, "vector": vec, "keyword": kw}[mode]
        if qv is None and mode != "keyword":
            score = kw
        top = np.argsort(-score)[:k]
        res = []
        for i in top:
            if (mode == "keyword" or qv is None) and kw[i] <= 0:
                continue
            res.append(dict(i=int(i), text=self.chunks[i], where=self.where[i],
                            vec=float(vec[i]), kw=float(kw[i]), fused=float(rrf[i]),
                            rank_vec=int(rank_vec[i]) + 1, rank_kw=int(rank_kw[i]) + 1 if kw[i] > 0 else None))
        return res, (time.perf_counter() - t0) * 1000, float(kw.max() or 1.0)
