"""
tlm.bpe - Byte-Pair Encoding, the tokenizer idea behind GPT models, from scratch.

Start with single characters. Count every pair of neighbours ("t"+"h"),
merge the most common pair into a new token ("th"), repeat. After a few
hundred merges, common words and word-pieces become single tokens.
"""
import collections
import json
import os
import re
import time

import numpy as np

from . import data

# Split text into chunks first so merges never cross word boundaries.
# A leading space stays attached to the word: " the", " dog".
PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.merges = [tuple(m) for m in merges]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.cache = {}

    def __len__(self):
        return len(self.vocab)

    def _word(self, chunk):
        hit = self.cache.get(chunk)
        if hit is not None:
            return hit
        w = [c for c in chunk if c in self.id]
        while len(w) > 1:
            best, br = None, None
            for i in range(len(w) - 1):
                r = self.rank.get((w[i], w[i + 1]))
                if r is not None and (br is None or r < br):
                    br, best = r, (w[i], w[i + 1])
            if best is None:
                break
            new, nw, i = best[0] + best[1], [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                    nw.append(new)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            w = nw
        ids = [self.id[t] for t in w]
        if len(self.cache) < 300_000:
            self.cache[chunk] = ids
        return ids

    def encode(self, text):
        out = []
        for chunk in PAT.findall(text):
            out.extend(self._word(chunk))
        return out

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["vocab"], d["merges"])


def train(text, vocab_size, every=0.08):
    """
    Generator. Yields progress dicts while it learns merges, then a final
    dict with 'done': True and 'bpe'. Uses incremental pair counts so only
    words containing the merged pair are touched each step.
    """
    t0 = time.time()
    chunks = collections.Counter(PAT.findall(text))
    base = sorted(set(text))
    words = [list(c) for c in chunks]
    freqs = list(chunks.values())
    pair_counts = collections.defaultdict(int)
    where = collections.defaultdict(set)
    total = 0
    for wi, (w, f) in enumerate(zip(words, freqs)):
        total += len(w) * f
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            where[p].add(wi)
    n_chars = total
    vocab, merges, recent = list(base), [], collections.deque(maxlen=60)
    history = [(0, n_chars / max(1, total))]
    last = 0.0
    yield dict(stage="start", vocab=len(vocab), target=vocab_size, chunks=len(words),
               chars=n_chars, tokens=total, ratio=1.0, recent=list(recent), merges=merges,
               history=history, elapsed=0.0)
    while len(vocab) < vocab_size and pair_counts:
        best = max(pair_counts, key=pair_counts.__getitem__)
        count = pair_counts[best]
        if count < 2:
            break
        new = best[0] + best[1]
        merges.append(best)
        vocab.append(new)
        for wi in list(where.get(best, ())):
            w, f = words[wi], freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                where[p].discard(wi)
            nw, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                    nw.append(new)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            total -= (len(w) - len(nw)) * f
            words[wi] = nw
            for p in zip(nw, nw[1:]):
                pair_counts[p] += f
                where[p].add(wi)
        where.pop(best, None)
        recent.append((len(merges), best[0], best[1], count))
        now = time.time()
        if now - last > every:
            last = now
            history.append((len(merges), n_chars / max(1, total)))
            yield dict(stage="merge", vocab=len(vocab), target=vocab_size, chunks=len(words),
                       chars=n_chars, tokens=total, ratio=n_chars / max(1, total),
                       recent=list(recent), merges=merges, history=history,
                       elapsed=now - t0)
    history.append((len(merges), n_chars / max(1, total)))
    yield dict(stage="done", done=True, bpe=BPE(vocab, merges), vocab=len(vocab),
               target=vocab_size, chunks=len(words), chars=n_chars, tokens=total,
               ratio=n_chars / max(1, total), recent=list(recent), merges=merges,
               history=history, elapsed=time.time() - t0)


def load(focus):
    p = data.path("bpe", focus, "json")
    return BPE.load(p) if os.path.exists(p) else None


def save(focus, bpe):
    bpe.save(data.path("bpe", focus, "json"))
    tp = data.path("tok", focus, "npz")
    if os.path.exists(tp):
        os.remove(tp)  # old token cache no longer matches


def tokens(focus, bpe=None):
    """Token ids for the focus text, train and val split, cached on disk."""
    bp = data.path("bpe", focus, "json")
    tp = data.path("tok", focus, "npz")
    if os.path.exists(tp) and os.path.getmtime(tp) >= os.path.getmtime(bp):
        d = np.load(tp)
        return d["train"], d["val"], int(d["val_chars"])
    bpe = bpe or load(focus)
    tr, va = data.split(data.text_for(focus))
    a = np.array(bpe.encode(tr), dtype=np.int32)
    b = np.array(bpe.encode(va), dtype=np.int32)
    np.savez(tp, train=a, val=b, val_chars=len(va))
    return a, b, len(va)
