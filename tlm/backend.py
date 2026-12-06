"""tlm.backend - what the web server calls: the trained models for one focus."""
import time

import numpy as np

from . import bpe as bpe_mod
from . import gpt, search, w2v


class Backend:
    def __init__(self, focus):
        self.focus = focus
        self.tok = bpe_mod.load(focus)
        g = gpt.load(focus)
        self.p, self.cfg = (g[0], g[1]) if g else (None, None)
        self.w2v = w2v.load(focus)
        self.index = None

    def can_generate(self):
        return self.p is not None and self.tok is not None

    def status(self):
        model = None
        if self.cfg:
            model = dict(L=self.cfg["L"], H=self.cfg["H"], d=self.cfg["d"], T=self.cfg["T"],
                         params=gpt.n_params(self.p), steps=self.cfg.get("total_steps"))
        return dict(focus=self.focus, model=model, vocab=len(self.tok) if self.tok else None)

    def generate(self, prompt, n, temp):
        rng = np.random.default_rng()
        ids = self.tok.encode(prompt) if prompt else []
        if not ids:
            ids = [self.tok.id.get("\n", 0)]
            yield dict(type="prompt", tokens=["⏎"])
        else:
            yield dict(type="prompt", tokens=[self.tok.vocab[i] for i in ids])
        for _ in range(n):
            t0 = time.perf_counter()
            info = gpt.step_info(self.p, self.cfg, ids, temp, rng)
            offset = len(ids) - len(info["window"])
            ids.append(info["next"])
            yield dict(tok=self.tok.vocab[info["next"]], p=round(info["p_next"], 4),
                       top=[[self.tok.vocab[i], round(pr, 4)] for i, pr in info["top"]],
                       attn=[[[round(float(x), 3) for x in h] for h in layer] for layer in info["attn"]],
                       offset=offset, ms=round((time.perf_counter() - t0) * 1000, 1))

    def search(self, q, mode="hybrid"):
        if self.index is None:
            self.index = search.Index()
            docs, _ = search.sources(self.focus)
            for _ in self.index.build(docs, self.tok, self.w2v):
                pass
        res, ms, kwmax = self.index.query(q, mode)
        return dict(results=res, ms=ms, kwmax=kwmax)
