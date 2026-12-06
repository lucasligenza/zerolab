"""
tlm.w2v - word2vec (skip-gram with negative sampling) from scratch in NumPy.

Idea: a token's meaning is the company it keeps. For each token we learn a
vector so that it scores high (dot product) with tokens that appear near it
and low with random tokens. Similar words end up pointing the same way.
"""
import os
import time

import numpy as np

from . import bpe as bpe_mod
from . import data


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class W2V:
    def __init__(self, V, dim, rng, counts=None):
        self.V, self.dim = V, dim
        self.Win = ((rng.random((V, dim)) - 0.5) / dim).astype(np.float32)
        self.Wout = np.zeros((V, dim), np.float32)
        self.counts = counts if counts is not None else np.ones(V)
        self._norm = None

    # -------------------------------------------------------------- training
    def prepare(self, ids, rng, t=1e-4, table_size=2_000_000):
        """Subsample very common tokens and build the negative-sampling table."""
        counts = np.bincount(ids, minlength=self.V).astype(np.float64)
        self.counts = counts
        freq = counts / counts.sum()
        keep = np.minimum(1.0, np.sqrt(t / np.maximum(freq, 1e-12)) + t / np.maximum(freq, 1e-12))
        self.stream = ids[rng.random(len(ids)) < keep[ids]]
        p = counts ** 0.75
        p /= p.sum()
        self.table = np.repeat(np.arange(self.V), np.round(p * table_size).astype(np.intp))  # intp: works on 32-bit Pi OS too
        if len(self.table) == 0:
            self.table = np.arange(self.V)

    def step(self, rng, B=512, window=4, K=5, lr=0.025):
        ids = self.stream
        n = len(ids)
        pos = rng.integers(window, n - window, B)
        off = rng.integers(1, window + 1, B) * rng.choice(np.array([-1, 1]), B)
        c, o = ids[pos], ids[pos + off]
        neg = self.table[rng.integers(0, len(self.table), (B, K))]
        v, uo, un = self.Win[c], self.Wout[o], self.Wout[neg]
        sp = _sig((v * uo).sum(1))
        sn = _sig(np.einsum("bd,bkd->bk", v, un))
        loss = -(np.log(sp + 1e-9).mean() + np.log(1 - sn + 1e-9).sum(1).mean())
        gp, gn = sp - 1.0, sn                                   # d loss / d score
        dv = gp[:, None] * uo + np.einsum("bk,bkd->bd", gn, un)
        duo = gp[:, None] * v
        dun = gn[..., None] * v[:, None, :]
        np.add.at(self.Win, c, (-lr * dv).astype(np.float32))
        np.add.at(self.Wout, o, (-lr * duo).astype(np.float32))
        np.add.at(self.Wout, neg.ravel(), (-lr * dun.reshape(-1, self.dim)).astype(np.float32))
        self._norm = None
        return float(loss)

    # -------------------------------------------------------------- using it
    @property
    def norm(self):
        if self._norm is None:
            n = np.linalg.norm(self.Win, axis=1, keepdims=True)
            self._norm = self.Win / np.maximum(n, 1e-8)
        return self._norm

    def nearest(self, vec, k=10, exclude=()):
        v = vec / max(np.linalg.norm(vec), 1e-8)
        sims = self.norm @ v
        for e in exclude:
            sims[e] = -9
        sims[self.counts < 3] = -9                             # skip rare, noisy tokens
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def save(self, path):
        np.savez(path, Win=self.Win, Wout=self.Wout, counts=self.counts)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls.__new__(cls)
        m.Win, m.Wout, m.counts = d["Win"], d["Wout"], d["counts"]
        m.V, m.dim = m.Win.shape
        m._norm = None
        return m


def lookup(model, tok, word):
    """Find a word's vector. Tries ' word' (mid-sentence form) first."""
    word = word.strip()
    for cand in (" " + word, word, " " + word.lower(), word.lower(), " " + word.capitalize()):
        if cand in tok.id:
            i = tok.id[cand]
            return model.Win[i], [i], repr(cand)
    ids = tok.encode(" " + word)
    if not ids:
        return None, [], None
    return model.Win[ids].mean(0), ids, "+".join(repr(tok.vocab[i]) for i in ids)


def parse_expr(expr):
    """'king - man + woman' -> [(+1,'king'), (-1,'man'), (+1,'woman')]"""
    terms, sign, cur = [], 1, ""
    for ch in expr:
        if ch in "+-":
            if cur.strip():
                terms.append((sign, cur.strip()))
            sign, cur = (1 if ch == "+" else -1), ""
        else:
            cur += ch
    if cur.strip():
        terms.append((sign, cur.strip()))
    return terms


def word_tokens(model, tok, n=200, start=10):
    """Frequent whole-word tokens (' dog', ' happy') - good for probes and maps."""
    order = np.argsort(-model.counts)
    out = []
    for i in order[start:]:
        t = tok.vocab[i]
        if t.startswith(" ") and t[1:].isalpha() and len(t) >= 4:
            out.append(int(i))
        if len(out) >= n:
            break
    return out


def pca2(X):
    Xc = X - X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T


def trainer(focus, dim=64, steps=20000, lr=0.025, seed=0):
    """Generator yielding training progress; saves the model when done or stopped."""
    rng = np.random.default_rng(seed)
    tok = bpe_mod.load(focus)
    tr, _, _ = bpe_mod.tokens(focus, tok)
    model = W2V(len(tok), dim, rng)
    model.prepare(tr, rng)
    probes = []
    for w in (" dog", " happy", " mom", " ran", " king", " love", " big", " house"):
        if w in tok.id and len(probes) < 4:
            probes.append(tok.id[w])
    for i in word_tokens(model, tok, 40, 5):
        if len(probes) >= 4:
            break
        if i not in probes:
            probes.append(i)
    losses, t0, last, avg = [], time.time(), 0, None
    neigh = {p: [] for p in probes}
    step = 0
    try:
        for step in range(1, steps + 1):
            cur_lr = lr * max(0.05, 1 - step / steps)
            loss = model.step(rng, lr=cur_lr)
            avg = loss if avg is None else 0.98 * avg + 0.02 * loss
            now = time.time()
            if now - last > 0.12 or step == steps:
                if step % 25 == 0 or step == steps or not losses:
                    losses.append(avg)
                if now - last > 0.12:
                    for p in probes:
                        neigh[p] = model.nearest(model.Win[p], 6, exclude=[p])
                last = now
                yield dict(step=step, steps=steps, loss=avg, lr=cur_lr, losses=losses,
                           probes=probes, neigh=neigh, tok=tok, elapsed=now - t0, model=model)
    finally:
        if step:
            model.save(data.path("w2v", focus, "npz"))
    yield dict(done=True, step=step, steps=steps, loss=avg, losses=losses, probes=probes,
               neigh=neigh, tok=tok, elapsed=time.time() - t0, model=model)


def load(focus):
    p = data.path("w2v", focus, "npz")
    return W2V.load(p) if os.path.exists(p) else None
