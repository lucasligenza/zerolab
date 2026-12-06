"""
tlm.gpt - a tiny GPT (decoder-only transformer) with hand-written backprop.

  tokens -> token embedding + position embedding
         -> L blocks of:  x = x + Attention(LayerNorm(x))
                          x = x + MLP(LayerNorm(x))
         -> LayerNorm -> linear -> next-token probabilities

Every gradient below is written by hand and checked against finite differences
(run:  python3 lab.py gradcheck).
"""
import json
import os
import time

import numpy as np

from . import bpe as bpe_mod
from . import data

PRESETS = {
    "tiny":   dict(d=48, H=4, L=2, T=48),
    "small":  dict(d=64, H=4, L=2, T=64),
    "medium": dict(d=96, H=4, L=3, T=64),
}
GC = np.sqrt(2.0 / np.pi)


# ------------------------------------------------------------------ building blocks
def ln_f(x, g, b):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + 1e-5)
    xh = xc * rstd
    return xh * g + b, (xh, rstd, g)


def ln_b(dy, cache):
    xh, rstd, g = cache
    d = xh.shape[-1]
    dg = (dy * xh).reshape(-1, d).sum(0)
    db = dy.reshape(-1, d).sum(0)
    dxh = dy * g
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, db


def gelu_f(x):
    t = np.tanh(GC * (x + 0.044715 * x ** 3))
    return 0.5 * x * (1 + t), t


def gelu_b(dy, x, t):
    return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GC * (1 + 3 * 0.044715 * x * x))


# ------------------------------------------------------------------ model
def init(cfg, V, rng, dtype=np.float32):
    d, L, T = cfg["d"], cfg["L"], cfg["T"]
    n = lambda *s, std=0.02: rng.normal(0, std, s).astype(dtype)
    p = {"wte": n(V, d), "wpe": n(T, d, std=0.01)}
    res = 0.02 / np.sqrt(2 * L)          # keep the residual stream from growing with depth
    for l in range(L):
        p[f"{l}.ln1g"] = np.ones(d, dtype)
        p[f"{l}.ln1b"] = np.zeros(d, dtype)
        p[f"{l}.Wqkv"] = n(d, 3 * d)
        p[f"{l}.bqkv"] = np.zeros(3 * d, dtype)
        p[f"{l}.Wo"] = n(d, d, std=res)
        p[f"{l}.bo"] = np.zeros(d, dtype)
        p[f"{l}.ln2g"] = np.ones(d, dtype)
        p[f"{l}.ln2b"] = np.zeros(d, dtype)
        p[f"{l}.W1"] = n(d, 4 * d)
        p[f"{l}.b1"] = np.zeros(4 * d, dtype)
        p[f"{l}.W2"] = n(4 * d, d, std=res)
        p[f"{l}.b2"] = np.zeros(d, dtype)
    p["lnfg"] = np.ones(d, dtype)
    p["lnfb"] = np.zeros(d, dtype)
    p["Wlm"] = n(d, V)
    p["blm"] = np.zeros(V, dtype)
    return p


def n_params(p):
    return int(sum(v.size for v in p.values()))


def forward(p, cfg, idx, targets=None):
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    scale = 1.0 / np.sqrt(hd)
    x = p["wte"][idx] + p["wpe"][:T]
    mask = np.triu(np.ones((T, T), bool), 1)
    caches = []
    for l in range(L):
        h, c1 = ln_f(x, p[f"{l}.ln1g"], p[f"{l}.ln1b"])
        qkv = h @ p[f"{l}.Wqkv"] + p[f"{l}.bqkv"]
        q, k, v = (a.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, axis=-1))
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        s = np.where(mask, -1e9, s)
        s = s - s.max(-1, keepdims=True)
        A = np.exp(s)
        A /= A.sum(-1, keepdims=True)                       # attention weights (B,H,T,T)
        yt = (A @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        x1 = x + yt @ p[f"{l}.Wo"] + p[f"{l}.bo"]
        h2, c2 = ln_f(x1, p[f"{l}.ln2g"], p[f"{l}.ln2b"])
        f = h2 @ p[f"{l}.W1"] + p[f"{l}.b1"]
        a, t = gelu_f(f)
        x2 = x1 + a @ p[f"{l}.W2"] + p[f"{l}.b2"]
        caches.append((h, c1, q, k, v, A, yt, c2, h2, f, t, a))
        x = x2
    xf, cf = ln_f(x, p["lnfg"], p["lnfb"])
    logits = xf @ p["Wlm"] + p["blm"]
    if targets is None:
        return logits, None, (caches, xf, cf, idx)
    lg = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(lg).sum(-1))
    tgt = np.take_along_axis(lg, targets[..., None], -1)[..., 0]
    loss = float((lse - tgt).mean())
    return logits, loss, (caches, xf, cf, idx, lg, lse)


def backward(p, cfg, cache, targets):
    caches, xf, cf, idx, lg, lse = cache
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    scale = 1.0 / np.sqrt(hd)
    N, V = B * T, lg.shape[-1]
    g = {}
    dl = np.exp(lg - lse[..., None]).reshape(N, V)            # softmax
    dl[np.arange(N), targets.ravel()] -= 1.0
    dl /= N
    g["Wlm"] = xf.reshape(N, d).T @ dl
    g["blm"] = dl.sum(0)
    dx, g["lnfg"], g["lnfb"] = ln_b((dl @ p["Wlm"].T).reshape(B, T, d), cf)
    for l in reversed(range(L)):
        h, c1, q, k, v, A, yt, c2, h2, f, t, a = caches[l]
        # MLP branch:  x2 = x1 + gelu(h2 W1 + b1) W2 + b2
        g[f"{l}.W2"] = a.reshape(N, -1).T @ dx.reshape(N, d)
        g[f"{l}.b2"] = dx.reshape(N, d).sum(0)
        df = gelu_b(dx @ p[f"{l}.W2"].T, f, t)
        g[f"{l}.W1"] = h2.reshape(N, d).T @ df.reshape(N, -1)
        g[f"{l}.b1"] = df.reshape(N, -1).sum(0)
        dln, g[f"{l}.ln2g"], g[f"{l}.ln2b"] = ln_b(df @ p[f"{l}.W1"].T, c2)
        dx1 = dx + dln
        # attention branch:  x1 = x + (A V) Wo + bo
        g[f"{l}.Wo"] = yt.reshape(N, d).T @ dx1.reshape(N, d)
        g[f"{l}.bo"] = dx1.reshape(N, d).sum(0)
        dy = (dx1 @ p[f"{l}.Wo"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dA = dy @ v.transpose(0, 1, 3, 2)
        dv = A.transpose(0, 1, 3, 2) @ dy
        ds = A * (dA - (dA * A).sum(-1, keepdims=True)) * scale   # softmax backward
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate([z.transpose(0, 2, 1, 3).reshape(B, T, d) for z in (dq, dk, dv)], -1)
        g[f"{l}.Wqkv"] = h.reshape(N, d).T @ dqkv.reshape(N, 3 * d)
        g[f"{l}.bqkv"] = dqkv.reshape(N, 3 * d).sum(0)
        dln, g[f"{l}.ln1g"], g[f"{l}.ln1b"] = ln_b(dqkv @ p[f"{l}.Wqkv"].T, c1)
        dx = dx1 + dln
    g["wpe"] = np.zeros_like(p["wpe"])
    g["wpe"][:T] = dx.sum(0)
    g["wte"] = np.zeros_like(p["wte"])
    np.add.at(g["wte"], idx.ravel(), dx.reshape(N, d))
    return g


def gradcheck(seed=0):
    """Compare every hand-written gradient with a finite-difference estimate."""
    rng = np.random.default_rng(seed)
    cfg = dict(d=8, H=2, L=2, T=6)
    V = 11
    p = init(cfg, V, rng, np.float64)
    for k in p:                                       # random LN params so they matter
        if "ln" in k:
            p[k] = p[k] + rng.normal(0, 0.3, p[k].shape)
        if k.endswith(("Wo", "W2", "Wlm")):
            p[k] = rng.normal(0, 0.3, p[k].shape)
    idx = rng.integers(0, V, (3, 6))
    tgt = rng.integers(0, V, (3, 6))
    _, _, cache = forward(p, cfg, idx, tgt)
    g = backward(p, cfg, cache, tgt)
    out = []
    for name in p:
        flat = p[name].ravel()
        worst = 0.0
        for j in rng.choice(flat.size, min(4, flat.size), replace=False):
            old = flat[j]
            flat[j] = old + 1e-5
            lp = forward(p, cfg, idx, tgt)[1]
            flat[j] = old - 1e-5
            lm = forward(p, cfg, idx, tgt)[1]
            flat[j] = old
            num = (lp - lm) / 2e-5
            ana = g[name].ravel()[j]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
        out.append((name, worst))
    return out


# ------------------------------------------------------------------ generation
def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def step_info(p, cfg, ctx, temp, rng, topk=8):
    """Predict one token. Returns the choice plus everything the brain view shows."""
    ids = list(ctx[-cfg["T"]:]) or [0]
    logits, _, (caches, *_rest) = forward(p, cfg, np.array([ids]))
    probs = softmax(logits[0, -1] / max(temp, 1e-3))
    nxt = int(rng.choice(len(probs), p=probs))
    top = np.argsort(-probs)[:topk]
    attn = [c[5][0, :, -1, :].copy() for c in caches]       # per layer: (H, len) for the newest position
    ent = float(-(probs * np.log(probs + 1e-12)).sum())
    return dict(next=nxt, top=[(int(i), float(probs[i])) for i in top], attn=attn,
                window=ids, p_next=float(probs[nxt]), entropy=ent)


def generate(p, cfg, tok, prompt, n, temp, rng):
    ids = tok.encode(prompt) if prompt else []
    if not ids:
        ids = [tok.id.get("\n", 0)]
    out = []
    for _ in range(n):
        info = step_info(p, cfg, ids, temp, rng)
        ids.append(info["next"])
        out.append(info["next"])
    return tok.decode(out)


# ------------------------------------------------------------------ saving
def save(path, p, cfg, extra, adam=None):
    arrays = {f"p.{k}": v for k, v in p.items()}
    if adam:
        m, v, t = adam
        arrays.update({f"m.{k}": a for k, a in m.items()})
        arrays.update({f"v.{k}": a for k, a in v.items()})
        arrays["adam_t"] = np.array(t)
    np.savez(path, cfg=json.dumps(dict(cfg, **extra)), **arrays)


def load(focus):
    path = data.path("gpt", focus, "npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    cfg = json.loads(str(z["cfg"]))
    p = {k[2:]: z[k] for k in z.files if k.startswith("p.")}
    m = {k[2:]: z[k] for k in z.files if k.startswith("m.")}
    v = {k[2:]: z[k] for k in z.files if k.startswith("v.")}
    t = int(z["adam_t"]) if "adam_t" in z.files else 0
    return p, cfg, (m, v, t) if m else None


# ------------------------------------------------------------------ training
class Trainer:
    def __init__(self, focus, preset="small", steps=4000, lr=3e-3, B=16, resume=False,
                 init_embed=False, seed=0):
        self.focus, self.steps, self.lr0, self.B = focus, steps, lr, B
        self.rng = np.random.default_rng(seed)
        self.tok = bpe_mod.load(focus)
        self.tr, self.va, self.val_chars = bpe_mod.tokens(focus, self.tok)
        V = len(self.tok)
        loaded = load(focus) if resume else None
        self.done_before, self.note = 0, ""
        if loaded:
            self.p, cfg, adam = loaded
            self.cfg = {k: cfg[k] for k in ("d", "H", "L", "T")}
            self.done_before = cfg.get("total_steps", 0)
            self.best = cfg.get("best_val", 9e9)
            if adam:
                self.m, self.v, self.t = adam
            else:
                self.m = {k: np.zeros_like(a) for k, a in self.p.items()}
                self.v = {k: np.zeros_like(a) for k, a in self.p.items()}
                self.t = 0
            self.lr0 = lr * 0.4
            self.note = f"continuing from {self.done_before:,} steps"
        else:
            self.cfg = dict(PRESETS[preset])
            self.p = init(self.cfg, V, self.rng)
            self.m = {k: np.zeros_like(a) for k, a in self.p.items()}
            self.v = {k: np.zeros_like(a) for k, a in self.p.items()}
            self.t, self.best = 0, 9e9
            if init_embed:
                from . import w2v as w2v_mod
                wv = w2v_mod.load(focus)
                if wv is not None and wv.dim == self.cfg["d"]:
                    E = wv.Win / np.maximum(np.linalg.norm(wv.Win, axis=1, keepdims=True), 1e-8)
                    self.p["wte"] = (E * 0.02 * np.sqrt(self.cfg["d"])).astype(np.float32)
                    self.note = "token embeddings start from your word2vec vectors"
                elif wv is not None:
                    self.note = f"word2vec is {wv.dim}-d but this model is {self.cfg['d']}-d: starting fresh"
        self.step_i, self.loss, self.val = 0, float("nan"), float("nan")
        self.losses, self.vals, self.val_steps = [], [], []
        self.t0 = time.time()
        self.saved_at = 0

    @property
    def params(self):
        return n_params(self.p)

    def batch(self, ids):
        T = self.cfg["T"]
        ix = self.rng.integers(0, len(ids) - T - 1, self.B)
        x = np.stack([ids[i:i + T] for i in ix])
        y = np.stack([ids[i + 1:i + T + 1] for i in ix])
        return x, y

    def lr(self):
        s, warm = self.step_i, 100
        if s < warm and not self.done_before:
            return self.lr0 * (s + 1) / warm
        prog = s / max(1, self.steps)
        return self.lr0 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, prog))))

    def step(self):
        self.step_i += 1
        x, y = self.batch(self.tr)
        _, loss, cache = forward(self.p, self.cfg, x, y)
        g = backward(self.p, self.cfg, cache, y)
        norm = np.sqrt(sum(float((a * a).sum()) for a in g.values()))
        clip = min(1.0, 1.0 / max(norm, 1e-8))
        self.t += 1
        lr, b1, b2 = self.lr(), 0.9, 0.99
        for k in self.p:
            gk = g[k] * clip
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        self.loss = loss if self.loss != self.loss else 0.95 * self.loss + 0.05 * loss
        if self.step_i % 10 == 0:
            self.losses.append(self.loss)
        return loss

    def evaluate(self, batches=6):
        tot = 0.0
        for _ in range(batches):
            x, y = self.batch(self.va)
            tot += forward(self.p, self.cfg, x, y)[1]
        self.val = tot / batches
        self.vals.append(self.val)
        self.val_steps.append(self.step_i)
        if self.val < self.best:
            self.best = self.val
            self.save()
            self.saved_at = self.step_i
        return self.val

    def save(self):
        save(data.path("gpt", self.focus, "npz"), self.p, self.cfg,
             dict(total_steps=self.done_before + self.step_i, best_val=self.best,
                  vocab=len(self.tok)), (self.m, self.v, self.t))

    def sample(self, n=60, temp=0.8, prompt=""):
        return generate(self.p, self.cfg, self.tok, prompt, n, temp, np.random.default_rng())

    def bits_per_char(self):
        """Loss per token -> bits per character, comparable with the character model."""
        tok_per_char = len(self.va) / max(1, self.val_chars)
        return self.best * tok_per_char / np.log(2)


def char_model_bpc(focus):
    """Bits per character for the original TinyLM char model, on the same val text."""
    import tinylm as T
    path = os.path.join(data.MODELS, f"{focus}.npz")
    if not os.path.exists(path):
        return None
    p, chars, ctx, kind = T.load_model(focus)
    stoi = {c: i for i, c in enumerate(chars)}
    _, va = data.split(data.text_for(focus))
    ids = np.array([stoi[c] for c in va if c in stoi], np.int32)
    if len(ids) < ctx + 10:
        return None
    loss = T.eval_loss(p, ids, ctx, np.random.default_rng(0), None, batches=30)
    return float(loss / np.log(2))
