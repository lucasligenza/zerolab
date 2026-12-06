"""
tlm.journey - the learning journey.

Seven chapters walk through every process one step at a time. Each step has:
  a lesson   what is happening and why
  live data  the real numbers, computed on your text, right now
  the code   the actual function from this project, with the active lines lit
  an action  (sometimes) press Enter to run that step yourself
"""
import collections
import math
import os
import socket
import threading
import time

import numpy as np

from . import bpe, data, dns, gpt, netinfo, search, ui, w2v
from .learn import Chapter, Path, Step, kv, para, strip_vals
from .ui import C, TextInput, box, hbar, heat, line_chart
from .ui import style as S
from .widgets import DNS_COLORS, cdisp, hexdump, put_tokens, tdisp

def pick_sample(text):
    sub = text[:200_000]
    lines = [ln.strip() for ln in sub.split("\n") if 50 <= len(ln.strip()) <= 400]
    if lines:
        ln = lines[len(lines) // 2]
        cut = ln[:150]
        return cut[: cut.rfind(" ")] if " " in cut[100:] else cut
    short = [ln.strip() for ln in sub[:30000].split("\n") if ln.strip()][:14]
    return " ".join(short)[:140]


# ============================================================ chapter 1: tokenizer
class MiniBPE:
    """The same algorithm as bpe.train, but it stops after every merge so you can watch."""
    def __init__(self, text):
        self.chunks = collections.Counter(bpe.PAT.findall(text))
        self.words = [list(c) for c in self.chunks]
        self.freqs = list(self.chunks.values())
        self.base = sorted(set(text))
        self.merges = []
        self.pairs = collections.defaultdict(int)
        self.where = collections.defaultdict(set)
        self.total = 0
        for wi, (w, f) in enumerate(zip(self.words, self.freqs)):
            self.total += len(w) * f
            for p in zip(w, w[1:]):
                self.pairs[p] += f
                self.where[p].add(wi)
        self.chars = self.total

    def top(self, k):
        return sorted(self.pairs.items(), key=lambda kv_: -kv_[1])[:k]

    def merge_once(self):
        best = max(self.pairs, key=self.pairs.__getitem__)
        count, touched, before = self.pairs[best], len(self.where[best]), self.total
        new = best[0] + best[1]
        for wi in list(self.where[best]):
            w, f = self.words[wi], self.freqs[wi]
            for p in zip(w, w[1:]):
                self.pairs[p] -= f
                if self.pairs[p] <= 0:
                    del self.pairs[p]
                self.where[p].discard(wi)
            nw, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                    nw.append(new)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            self.total -= (len(w) - len(nw)) * f
            self.words[wi] = nw
            for p in zip(nw, nw[1:]):
                self.pairs[p] += f
                self.where[p].add(wi)
        self.where.pop(best, None)
        self.merges.append(best)
        return dict(pair=best, new=new, count=count, touched=touched, saved=before - self.total)

    def tokenizer(self):
        return bpe.BPE(self.base + [a + b for a, b in self.merges], self.merges)


def ch_tokenizer(app):
    ctx = {}
    text = data.text_for(app.focus)
    sub = text[:150_000]
    ctx["sample"] = pick_sample(sub)
    ctx["mini"] = MiniBPE(sub)
    ctx["hist"] = []
    acc = C["cyan"]

    def d1(cv, x, y, w, h):
        n = para(cv, x, y, w, "“" + ctx["sample"] + "”", S(C["text"]), 4)
        base = ctx["mini"].base
        kv(cv, x, y + n + 1, [("characters in text", f"{len(text):,}"), ("different characters", len(base))])
        cv.put(x, y + n + 4, "the starting vocabulary: every character gets an id", S(C["dim"]))
        cx, cy = x, y + n + 5
        for i, ch in enumerate(base):
            cell = f"{cdisp(ch):>2}={i:<3}"
            if cx + len(cell) > x + w:
                cx, cy = x, cy + 1
            if cy >= y + h:
                break
            cv.put(cx, cy, cdisp(ch).rjust(2), S(C["text"], ui.CHIP_COLORS[i % 8], bold=True))
            cv.put(cx + 2, cy, f"={i:<3}", S(C["cyan"]))
            cx += len(cell) + 1

    def d2(cv, x, y, w, h):
        chunks = bpe.PAT.findall(ctx["sample"])
        cv.put(x, y, "the sample, cut into chunks (merges never cross these lines):", S(C["dim"]))
        used = put_tokens(cv, x, y + 1, w, chunks, 4)
        rows = [(" ?[A-Za-z]+", "a word, with the space before it"), (" ?[0-9]+", "a number"),
                (" ?[^\\sA-Za-z0-9]+", "punctuation"), ("\\s+", "runs of spaces / newlines")]
        yy = y + used + 2
        cv.put(x, yy, "the regular expression, piece by piece:", S(C["dim"]))
        for k, (a, b) in enumerate(rows):
            cv.segs(x, yy + 1 + k, [(f"{a:<20}", S(C["yellow"])), (b, S(C["sub"]))])
        para(cv, x, yy + 6, w, "Keeping the space attached means ' dog' (mid-sentence) and 'Dog' become different "
                               "tokens. GPT-2 does the same thing.", S(C["dim"]))

    def d3(cv, x, y, w, h):
        mini = ctx["mini"]
        top = mini.top(10)
        cv.put(x, y, f"most common neighbouring pairs, counted over {len(mini.words):,} unique chunks:",
               S(C["dim"]))
        hi = top[0][1] if top else 1
        for k, ((a, b), c) in enumerate(top):
            cv.put(x, y + 1 + k, cdisp(a).rjust(5), S(C["text"], ui.CHIP_COLORS[0], bold=True))
            cv.put(x + 5, y + 1 + k, "+", S(C["dim"]))
            cv.put(x + 6, y + 1 + k, cdisp(b).ljust(5), S(C["text"], ui.CHIP_COLORS[1], bold=True))
            hbar(cv, x + 12, y + 1 + k, max(6, w - 24), c / hi, [C["cyan"], C["blue"]])
            cv.put(x + w - 10, y + 1 + k, f"{c:>9,}", S(C["sub"]))
        if top:
            (a, b), _ = top[0]
            toks = [mini.tokenizer().vocab[i] for i in mini.tokenizer().encode(ctx["sample"])]
            cv.put(x, y + 13, f"where {cdisp(a)}+{cdisp(b)} appears in the sample:", S(C["dim"]))
            hits = set()
            for i in range(len(toks) - 1):
                if toks[i] == a and toks[i + 1] == b:
                    hits |= {i, i + 1}
            cx, cy = x, y + 14
            for i, t in enumerate(toks):
                s_ = cdisp(t)
                if cx + len(s_) > x + w:
                    cx, cy = x, cy + 1
                if cy >= y + h:
                    break
                cv.put(cx, cy, s_, S((20, 16, 30) if i in hits else C["sub"], C["yellow"] if i in hits else None,
                                     bold=i in hits))
                cx += len(s_)

    def a4():
        mini = ctx["mini"]
        before = [mini.tokenizer().vocab[i] for i in mini.tokenizer().encode(ctx["sample"])]
        info = mini.merge_once()
        after = [mini.tokenizer().vocab[i] for i in mini.tokenizer().encode(ctx["sample"])]
        info.update(before=before, after=after)
        ctx["last"] = info
        ctx["hist"].append(info)

    def d4(cv, x, y, w, h):
        mini, last = ctx["mini"], ctx.get("last")
        if not last:
            para(cv, x, y, w, "Press Enter to merge the most common pair into one new token. Keep pressing: "
                              "each press is one merge, exactly what training does hundreds of times.",
                 S(C["yellow"]))
            return
        a, b = last["pair"]
        cx = cv.put(x, y, cdisp(a), S(C["text"], ui.CHIP_COLORS[0], bold=True))
        cx = cv.put(cx + 1, y, "+", S(C["dim"]))
        cx = cv.put(cx + 1, y, cdisp(b), S(C["text"], ui.CHIP_COLORS[1], bold=True))
        cx = cv.put(cx + 1, y, "→", S(C["cyan"], bold=True))
        cx = cv.put(cx + 1, y, cdisp(last["new"]), S(C["panel"], C["green"], bold=True))
        cv.put(cx + 2, y, f"(seen {last['count']:,} times)", S(C["dim"]))
        kv(cv, x, y + 2, [("vocabulary", f"{len(mini.base) + len(mini.merges):,} tokens"),
                          ("text length", f"{mini.total:,} tokens  (was {mini.chars:,} characters)"),
                          ("this merge saved", f"{last['saved']:,} tokens")])
        cv.put(x, y + 6, f"sample before: {len(last['before'])} tokens", S(C["dim"]))
        put_tokens(cv, x, y + 7, w, last["before"], 2)
        cv.put(x, y + 10, f"sample after: {len(last['after'])} tokens", S(C["green"]))
        put_tokens(cv, x, y + 11, w, last["after"], 2)
        cv.put(x, y + 14, "merges so far:", S(C["dim"]))
        cx, cy = x, y + 15
        for info in ctx["hist"][-40:]:
            s_ = cdisp(info["new"]) + " "
            if cx + len(s_) > x + w:
                cx, cy = x, cy + 1
            if cy >= y + h:
                break
            cv.put(cx, cy, s_, S(C["green"]))
            cx += len(s_)

    def d5(cv, x, y, w, h):
        last = ctx.get("last")
        mini = ctx["mini"]
        n = para(cv, x, y, w, "A naive version recounts every pair in the whole text after each merge. Instead we "
                              "keep an index, where[pair] → the chunks that contain it, and only update those.")
        if last:
            kv(cv, x, y + n + 1, [("unique chunks", f"{len(mini.words):,}"),
                                  ("touched by last merge", f"{last['touched']:,}"),
                                  ("work saved", f"{100 * (1 - last['touched'] / max(1, len(mini.words))):.1f}%")])
            hbar(cv, x, y + n + 5, w, last["touched"] / max(1, len(mini.words)), [C["green"], C["yellow"]])
        else:
            cv.put(x, y + n + 1, "(do a merge in the previous step first)", S(C["yellow"]))

    def walk_word():
        tok = bpe.load(app.focus) or ctx["mini"].tokenizer()
        chunks = bpe.PAT.findall(ctx["sample"])
        word = max(chunks, key=len) if chunks else " hello"
        w_ = [c for c in word if c in tok.id]
        states = [(list(w_), None)]
        while len(w_) > 1:
            best, br = None, None
            for i in range(len(w_) - 1):
                r = tok.rank.get((w_[i], w_[i + 1]))
                if r is not None and (br is None or r < br):
                    br, best = r, (w_[i], w_[i + 1])
            if best is None:
                break
            nw, i = [], 0
            while i < len(w_):
                if i < len(w_) - 1 and (w_[i], w_[i + 1]) == best:
                    nw.append(best[0] + best[1])
                    i += 2
                else:
                    nw.append(w_[i])
                    i += 1
            w_ = nw
            states.append((list(w_), (best, br)))
        return word, states, tok

    def d6(cv, x, y, w, h):
        if "walk" not in ctx:
            ctx["walk"] = walk_word()
        word, states, tok = ctx["walk"]
        src = "your trained tokenizer" if bpe.load(app.focus) else "the merges you made in step 4"
        n = para(cv, x, y, w, f"Encoding new text replays the merges in the order they were learned (lowest "
                              f"rank first). Here is {word!r}, using {src}:")
        yy = y + n + 1
        for k, (toks, m) in enumerate(states):
            if yy >= y + h - 2:
                break
            label = "start" if m is None else f"rank {m[1]:>4}"
            cv.put(x, yy, f"{label:<10}", S(C["yellow"] if m else C["dim"]))
            put_tokens(cv, x + 11, yy, w - 11, toks, 1)
            yy += 1
        ids = [tok.id[t] for t in states[-1][0]]
        cv.put(x, yy + 1, f"final ids: {ids}", S(C["cyan"], bold=True))
        cv.put(x, yy + 2, f"decode(ids) = {tok.decode(ids)!r}  ✓ round trip", S(C["green"]))

    def d7(cv, x, y, w, h):
        t = bpe.load(app.focus)
        if t:
            ids = t.encode(ctx["sample"])
            kv(cv, x, y, [("status", "✓ trained"), ("vocabulary", f"{len(t):,} tokens"),
                          ("sample", f"{len(ctx['sample'])} chars → {len(ids)} tokens")])
            para(cv, x, y + 4, w, "You built a tokenizer. Every later chapter reads text through it. "
                                  "Press → for the next chapter.", S(C["green"]))
        else:
            para(cv, x, y, w, "Now run the whole algorithm on all of your text. Press Enter: the Tokenizer "
                              "screen opens and starts training (1,024 tokens). Esc brings you back here.",
                 S(C["yellow"]))

    steps = [
        Step("Text is just characters",
             "A neural network only understands numbers. The simplest idea: give every character its own id. "
             "That works, but the model then has to learn spelling from scratch and sees very little text at "
             "once. Let's see what we start with.", bpe.train, ("base = sorted(set(text))",), d1),
        Step("Cut text into chunks",
             "Before counting anything, a regular expression splits the text into words, numbers, punctuation "
             "and spaces. Merges only happen inside a chunk, so a token can never be half of one word and "
             "half of the next.", bpe.BPE.encode, ("PAT.findall",), d2),
        Step("Count neighbouring pairs",
             "Look at every pair of neighbouring symbols in every chunk, and count them, weighted by how often "
             "the chunk appears. The winner is the pair that, if glued together, saves the most space.",
             bpe.train, ("for p in zip(w, w[1:])", "pair_counts[p] += f"), d3),
        Step("Merge the winner (try it!)",
             "Take the most common pair and make it a single new token. Every place it appeared now takes one "
             "token instead of two. Then count again and repeat. Press Enter to do one merge.",
             MiniBPE.merge_once, ("best = max", "nw.append(new)", "self.merges.append"), d4, a4, "merge one pair"),
        Step("Doing it fast",
             "Training repeats this hundreds of times, so speed matters, especially on a Pi.",
             MiniBPE.merge_once, ("self.where[", "for wi in list"), d5),
        Step("Encoding new text",
             "To tokenize something new, apply the learned merges in rank order until none apply. Decoding is "
             "just gluing token strings back together.", bpe.BPE._word, ("r = self.rank.get", "if best is None",
                                                                         "ids = [self.id"), d6),
        Step("Train it for real",
             "Same algorithm, all of your text, 1,024 tokens.", bpe.train, ("while len(vocab) < vocab_size",),
             d7, lambda: app.open_tile("tok", start=True), "open the trainer and start"),
    ]
    return steps


# ============================================================ chapter 2: embeddings
def ch_embed(app):
    ctx = {}
    tok = bpe.load(app.focus)
    text = data.text_for(app.focus)
    ids = np.array(tok.encode(text[:100_000]), dtype=np.int32)
    counts = np.bincount(ids, minlength=len(tok)).astype(np.float64)
    trained = w2v.load(app.focus)
    rng = np.random.default_rng(3)
    demo = trained if trained else w2v.W2V(len(tok), 16, rng)
    if not trained:
        demo.Wout = (rng.normal(0, 0.15, demo.Wout.shape)).astype(np.float32)
    ctx.update(tok=tok, ids=ids, counts=counts, m=demo, trained=trained is not None, rng=rng)
    cands = [" dog", " happy", " mom", " ball", " king", " love", " cat"]
    word = next((tok.id[c] for c in cands if c in tok.id and counts[tok.id[c]] > 3), None)
    if word is None:
        order = np.argsort(-counts)
        word = next((int(i) for i in order[15:] if tok.vocab[i].strip().isalpha() and len(tok.vocab[i]) > 3),
                    int(order[0]))
    ctx["word"] = word
    acc = C["green"]

    def new_pair():
        n = len(ids)
        pos = int(rng.integers(6, n - 6))
        ctx["pos"] = pos
        off = int(rng.integers(1, 5)) * int(rng.choice([-1, 1]))
        ctx["pair"] = (int(ids[pos]), int(ids[pos + off]))
        p = counts ** 0.75
        p /= p.sum()
        ctx["negs"] = [int(i) for i in rng.choice(len(tok), 5, p=p)]

    new_pair()

    def tv(i):
        return repr(tok.vocab[i])

    def d1(cv, x, y, w, h):
        wid = ctx["word"]
        where = np.where(ids == wid)[0][:6]
        n = para(cv, x, y, w, f"Every place {tv(wid)} appears, the tokens around it are clues to its meaning:")
        yy = y + n + 1
        for p in where:
            if yy >= y + h:
                break
            lo, hi = max(0, p - 5), min(len(ids), p + 6)
            cx = x
            for j in range(lo, hi):
                s_ = cdisp(tok.vocab[ids[j]])
                if cx + len(s_) > x + w:
                    break
                center = j == p
                cv.put(cx, yy, s_, S((20, 16, 30) if center else C["text"], C["green"] if center else None,
                                     bold=center))
                cx += len(s_)
            yy += 2

    def d2(cv, x, y, w, h):
        pos = ctx["pos"]
        lo, hi = pos - 5, pos + 6
        n = para(cv, x, y, w, "Pick a centre token, look 4 tokens either side. Each neighbour makes a "
                              "(centre, context) training pair. Press Enter for a new random spot.")
        cx = x
        for j in range(lo, hi):
            s_ = cdisp(tok.vocab[ids[j]])
            inwin = abs(j - pos) <= 4 and j != pos
            bg = C["green"] if j == pos else (ui.CHIP_COLORS[1] if inwin else None)
            cv.put(cx, y + n + 1, s_, S((20, 16, 30) if j == pos else C["text"], bg, bold=j == pos))
            cx += len(s_) + 1
        cv.put(x, y + n + 3, "training pairs from this spot:", S(C["dim"]))
        k = 0
        for j in range(pos - 4, pos + 5):
            if j == pos:
                continue
            r, c = divmod(k, 2)
            cv.put(x + c * (w // 2), y + n + 4 + r, f"({tv(ids[pos])}, {tv(ids[j])})"[: w // 2 - 1], S(C["text"]))
            k += 1

    def d3(cv, x, y, w, h):
        n = para(cv, x, y, w, "Positive pairs alone would let the model cheat: make every vector identical and "
                              "everything scores high. So for each real pair we also draw 5 random 'negative' "
                              "tokens that should score low. Common words are drawn less often than their raw "
                              "frequency (count^0.75), so rare words get a fair share.")
        order = np.argsort(-counts)[:7]
        raw = counts / counts.sum()
        p = counts ** 0.75
        p /= p.sum()
        yy = y + n + 1
        cv.segs(x, yy, [(f"{'token':<12}", S(C["dim"])), ("raw frequency ", S(C["cyan"])),
                        ("   after ^0.75", S(C["magenta"]))])
        bw = max(6, (w - 14) // 2 - 2)
        for k, i in enumerate(order):
            cv.clip(x, yy + 1 + k, f"{tv(i):<12}", S(C["text"]), 12)
            hbar(cv, x + 13, yy + 1 + k, bw, raw[i] / raw[order[0]], [C["cyan"], C["cyan"]])
            hbar(cv, x + 14 + bw, yy + 1 + k, bw, p[i] / raw[order[0]], [C["magenta"], C["magenta"]])
        yy += 10
        cv.put(x, yy, "5 negatives drawn for the current pair:", S(C["dim"]))
        cv.put(x, yy + 1, "  ".join(tv(i) for i in ctx["negs"])[:w], S(C["red"]))

    def score(a, b):
        return float(ctx["m"].Win[a] @ ctx["m"].Wout[b])

    def sig(z):
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def d4(cv, x, y, w, h):
        c, o = ctx["pair"]
        m = ctx["m"]
        src = "your trained vectors" if ctx["trained"] else "random starting vectors (not trained yet)"
        n = para(cv, x, y, w, f"Each token has a vector. How likely two tokens appear together = dot product → "
                              f"sigmoid. Showing {src}, first {min(m.dim, w - 14)} numbers:")
        ww = min(m.dim, w - 14)
        v, u = m.Win[c], m.Wout[o]
        rows = [(f"centre {tv(c)}", v), (f"context {tv(o)}", u), ("multiplied", v * u)]
        for k, (lab, vec) in enumerate(rows):
            cv.clip(x, y + n + 1 + k, lab, S(C["sub"]), 13)
            strip_vals(cv, x + 14, y + n + 1 + k, vec, ww)
        s_ = score(c, o)
        kv(cv, x, y + n + 5, [("sum = score", f"{s_:+.3f}"), ("sigmoid(score)", f"{sig(s_):.3f}  ← 'together' chance")])
        cv.put(x, y + n + 8, "the negatives should score low:", S(C["dim"]))
        for k, ng in enumerate(ctx["negs"][:4]):
            cv.put(x, y + n + 9 + k, f"{tv(ng):<14} sigmoid = {sig(score(c, ng)):.3f}", S(C["red"]))

    def a5():
        c, o = ctx["pair"]
        m = ctx["m"]
        if ctx["trained"] and not ctx.get("copied"):
            m = w2v.W2V.__new__(w2v.W2V)
            m.Win, m.Wout, m.counts, m.V, m.dim, m._norm = (ctx["m"].Win.copy(), ctx["m"].Wout.copy(),
                                                            ctx["m"].counts, ctx["m"].V, ctx["m"].dim, None)
            ctx["m"], ctx["copied"] = m, True
        before = [sig(score(c, o))] + [sig(score(c, n_)) for n_ in ctx["negs"]]
        lr = 0.5
        v, uo, un = m.Win[c].copy(), m.Wout[o].copy(), m.Wout[ctx["negs"]].copy()
        sp = 1 / (1 + np.exp(-(v @ uo)))
        sn = 1 / (1 + np.exp(-(un @ v)))
        gp, gn = sp - 1.0, sn
        m.Win[c] -= lr * (gp * uo + gn @ un)
        m.Wout[o] -= lr * gp * v
        for k, n_ in enumerate(ctx["negs"]):
            m.Wout[n_] -= lr * gn[k] * v
        after = [sig(score(c, o))] + [sig(score(c, n_)) for n_ in ctx["negs"]]
        ctx["nudge"] = (before, after)
        ctx.setdefault("nudges", 0)
        ctx["nudges"] += 1

    def d5(cv, x, y, w, h):
        c, o = ctx["pair"]
        n = para(cv, x, y, w, "Loss = −log σ(real pair) − Σ log σ(−negative). Its gradient says: pull the real "
                              "context toward the centre, push the negatives away. Press Enter to nudge once "
                              "(a big learning rate so you can see it).")
        nd = ctx.get("nudge")
        if not nd:
            return
        b, a = nd
        labels = [f"real {tv(o)}"] + [f"neg {tv(i)}" for i in ctx["negs"]]
        yy = y + n + 1
        cv.put(x, yy, f"after {ctx['nudges']} nudge(s):", S(C["dim"]))
        for k, lab in enumerate(labels):
            col = C["green"] if k == 0 else C["red"]
            cv.clip(x, yy + 1 + k, lab, S(col), 18)
            bw = max(6, w - 40)
            hbar(cv, x + 19, yy + 1 + k, bw, a[k], [ui.dimmed(col, 0.6), col])
            arrow = "↑" if a[k] > b[k] else "↓"
            cv.put(x + 20 + bw, yy + 1 + k, f"{b[k]:.2f} → {a[k]:.2f} {arrow}", S(C["text"]))

    def d6(cv, x, y, w, h):
        n = para(cv, x, y, w, "Tokens like ' the' and '.' appear next to everything, so they teach little. "
                              "Before training, each occurrence is kept with probability √(t/f) + t/f, where f is "
                              "its frequency, so common tokens get thinned out.")
        f = counts / counts.sum()
        t = 1e-4
        keep = np.minimum(1, np.sqrt(t / np.maximum(f, 1e-12)) + t / np.maximum(f, 1e-12))
        order = np.argsort(-counts)[:8]
        cv.segs(x, y + n + 1, [(f"{'token':<12}{'frequency':>11}   ", S(C["dim"])), ("kept", S(C["dim"]))])
        for k, i in enumerate(order):
            cv.clip(x, y + n + 2 + k, f"{tv(i):<12}{100 * f[i]:>10.2f}%", S(C["text"]), 24)
            hbar(cv, x + 25, y + n + 2 + k, max(6, w - 33), keep[i], [C["red"], C["yellow"], C["green"]])
            cv.put(x + w - 6, y + n + 2 + k, f"{100 * keep[i]:4.0f}%", S(C["sub"]))

    def d7(cv, x, y, w, h):
        if w2v.load(app.focus):
            para(cv, x, y, w, "✓ Your embeddings are trained. Next step: measure what they learned.", S(C["green"]))
        else:
            para(cv, x, y, w, "Press Enter: the Embeddings screen opens and trains 64-dimensional vectors "
                              "(64 so they can seed the transformer later). Watch the nearest-neighbour panels "
                              "sort themselves out. Esc brings you back.", S(C["yellow"]))

    def d8(cv, x, y, w, h):
        m = w2v.load(app.focus)
        if not m:
            para(cv, x, y, w, "Train the embeddings (previous step) to unlock this.", S(C["yellow"]))
            return
        a_ = ctx["word"]
        near = m.nearest(m.Win[a_], 6, exclude=[a_])
        b_ = near[0][0]
        va, vb = m.norm[a_], m.norm[b_]
        n = para(cv, x, y, w, "Cosine similarity: scale both vectors to length 1, then take the dot product. "
                              "1 = same direction, 0 = unrelated.")
        ww = min(m.dim, w - 14)
        for k, (lab, vec) in enumerate(((tv(a_), va), (tv(b_), vb), ("multiplied", va * vb))):
            cv.clip(x, y + n + 1 + k, lab, S(C["sub"]), 13)
            strip_vals(cv, x + 14, y + n + 1 + k, vec, ww)
        cv.put(x, y + n + 5, f"sum = cosine = {float(va @ vb):.3f}", S(C["green"], bold=True))
        cv.put(x, y + n + 7, f"nearest to {tv(a_)}:", S(C["dim"]))
        for k, (i, s_) in enumerate(near):
            cv.put(x + 2, y + n + 8 + k, f"{tv(i):<14} {s_:.3f}", S(C["text"]))

    return [
        Step("You are the company you keep",
             "word2vec's idea: words used in similar places mean similar things. 'dog' and 'cat' both sit next "
             "to 'the', 'ran', 'pet'. So learn a vector per token from its neighbours.", w2v.W2V, ("class W2V",), d1),
        Step("Make training pairs", "Training data is just (centre, context) pairs sliced from your text.",
             w2v.W2V.step, ("pos = rng.integers", "off = ", "c, o = ids[pos]"), d2, lambda: new_pair(), "new random spot"),
        Step("Negative sampling", "The trick that makes word2vec cheap.", w2v.W2V.prepare,
             ("p = counts ** 0.75", "self.table = np.repeat"), d3, lambda: new_pair(), "draw new negatives"),
        Step("Score = dot product",
             "Two vectors that point the same way have a large dot product. Sigmoid squashes it to 0..1.",
             w2v.W2V.step, ("sp = _sig", "sn = _sig"), d4),
        Step("Loss and the nudge (try it!)", "One gradient step on one example, by hand.", w2v.W2V.step,
             ("gp, gn = sp - 1.0", "dv = ", "np.add.at"), d5, a5, "nudge once"),
        Step("Subsampling common words", "A small trick that sharpens the result a lot.", w2v.W2V.prepare,
             ("keep = np.minimum", "self.stream ="), d6),
        Step("Train it for real", "Millions of these nudges.", w2v.trainer, ("model.step(rng",), d7,
             lambda: app.open_tile("emb", start=True), "open the trainer and start"),
        Step("Measure meaning", "Now the vectors can be compared.", w2v.W2V.nearest, ("sims = self.norm @ v",), d8),
    ]


# ============================================================ chapter 3: search
def ch_search(app):
    ctx = {}
    f = app.focus
    tok, m = bpe.load(f), w2v.load(f)
    docs, src = search.sources(f)
    idx = app.index.get(f, (None, None))[0]
    if idx is None:
        idx = search.Index()
        for _ in idx.build(docs[:200], tok, m):
            pass
    ctx.update(tok=tok, m=m, docs=docs, idx=idx, src=src)
    ctx["q"] = TextInput("little dog park", "a query")
    longest = max(docs[:50], key=lambda d: len(d[1].split()))
    ctx["doc"] = longest

    def d1(cv, x, y, w, h):
        name, text = ctx["doc"]
        chunks = search.chunk_text(text, max_words=30, overlap=8)
        n = para(cv, x, y, w, f"'{name}' ({len(text.split())} words) split with max_words=30, overlap=8 "
                              f"(the real index uses 80 / 20). Words shared by two chunks are yellow.")
        yy = y + n + 1
        prev_words = set()
        for k, ch in enumerate(chunks[:6]):
            if yy >= y + h - 1:
                break
            words = ch.split()
            cv.put(x, yy, f"chunk {k}", S(C["blue"], bold=True))
            cx, cy = x + 9, yy
            for wi, wd in enumerate(words):
                ov = k > 0 and wi < 8 and len(words) > 8
                if cx + len(wd) > x + w:
                    cx, cy = x + 9, cy + 1
                if cy >= y + h:
                    break
                cv.put(cx, cy, wd, S((20, 16, 30) if ov else C["sub"], C["yellow"] if ov else None))
                cx += len(wd) + 1
            yy = cy + 2
            prev_words = set(words)

    def d2(cv, x, y, w, h):
        idx_ = ctx["idx"]
        chunk = idx_.chunks[0]
        tk = ctx["tok"]
        if ctx["m"] is None:
            para(cv, x, y, w, "Train embeddings (chapter 2) to see chunk vectors. Keyword search still works.",
                 S(C["yellow"]))
            return
        freq = ctx["m"].counts / ctx["m"].counts.sum()
        ids = tk.encode(" " + chunk)[:12]
        n = para(cv, x, y, w, "A chunk's vector = weighted average of its token vectors. Weight = a / (a + "
                              "frequency), a = 0.001: rare, meaningful words count far more than 'the'.")
        cv.segs(x, y + n + 1, [(f"{'token':<14}{'frequency':>10}   ", S(C["dim"])), ("weight", S(C["dim"]))])
        for k, i in enumerate(ids):
            wgt = 1e-3 / (1e-3 + freq[i])
            cv.clip(x, y + n + 2 + k, f"{tk.vocab[i]!r:<14}{100 * freq[i]:>9.3f}%", S(C["text"]), 25)
            hbar(cv, x + 27, y + n + 2 + k, max(6, w - 34), wgt, [C["red"], C["yellow"], C["green"]])
            cv.put(x + w - 5, y + n + 2 + k, f"{wgt:.2f}", S(C["sub"]))
        if idx_.vecs is not None:
            cv.put(x, y + n + 15, "the chunk's final vector:", S(C["dim"]))
            strip_vals(cv, x, y + n + 16, idx_.vecs[0], w)

    def d3(cv, x, y, w, h):
        idx_ = ctx["idx"]
        if idx_.vecs is None:
            para(cv, x, y, w, "Needs embeddings (chapter 2).", S(C["yellow"]))
            return
        if "pc" not in ctx:
            tk, m = ctx["tok"], ctx["m"]
            freq = m.counts / m.counts.sum()
            V = []
            for c in idx_.chunks[:150]:
                ids = tk.encode(" " + c)
                wgt = 1e-3 / (1e-3 + freq[ids])
                V.append((wgt[:, None] * m.Win[ids]).sum(0) / wgt.sum())
            V = np.array(V)
            r = np.random.default_rng(0)
            pairs = r.integers(0, len(V), (200, 2))

            def avgcos(M):
                N = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)
                return float(np.mean([N[a] @ N[b] for a, b in pairs if a != b]))
            _, _, vt = np.linalg.svd(V, full_matrices=False)
            V2 = V - np.outer(V @ vt[0], vt[0])
            ctx["pc"] = (avgcos(V), avgcos(V2))
        before, after = ctx["pc"]
        n = para(cv, x, y, w, "Averaged vectors share a big common direction (the 'average text' direction), "
                              "so every chunk looks similar to every other. Subtracting that one direction "
                              "makes differences stand out.")
        cv.put(x, y + n + 1, "average similarity of random chunk pairs:", S(C["dim"]))
        for k, (lab, v) in enumerate((("before", before), ("after removing it", after))):
            cv.put(x, y + n + 2 + k, f"{lab:<18}", S(C["sub"]))
            hbar(cv, x + 19, y + n + 2 + k, max(6, w - 27), max(0, v), [C["blue"], C["cyan"]])
            cv.put(x + w - 6, y + n + 2 + k, f"{v:.2f}", S(C["text"], bold=True))

    def d4(cv, x, y, w, h):
        idx_ = ctx["idx"]
        q = ctx["q"].value
        ctx["q"].draw(cv, x, y, w, True, C["blue"], "query ›")
        kw = idx_.bm25(q)
        if not kw.max() > 0:
            cv.put(x, y + 2, "no keyword matches; try other words", S(C["yellow"]))
            return
        best = int(np.argmax(kw))
        words = set(search.WORD.findall(q.lower()))
        cw = search.WORD.findall(idx_.chunks[best].lower())
        dl, avg = len(cw), idx_.avgdl
        cv.put(x, y + 2, f"best keyword match: chunk {best} ({dl} words, average {avg:.0f})", S(C["dim"]))
        cv.segs(x, y + 3, [(f"{'term':<10}{'tf':>4}{'df':>6}{'idf':>7}   ", S(C["dim"])),
                           ("score = idf·tf·2.5 / (tf + 1.5·(0.25 + 0.75·len/avg))", S(C["dim"]))])
        tot = 0.0
        for k, t in enumerate(sorted(words)):
            tf = cw.count(t)
            df = len(idx_.post.get(t, []))
            idf = idx_.idf.get(t, 0.0)
            sc = idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * dl / avg)) if tf else 0.0
            tot += sc
            cv.put(x, y + 4 + k, f"{t:<10}{tf:>4}{df:>6}{idf:>7.2f}   {sc:6.2f}", S(C["text"] if tf else C["dim"]))
        cv.put(x, y + 5 + len(words), f"total BM25 = {tot:.2f}", S(C["magenta"], bold=True))
        para(cv, x, y + 7 + len(words), w, "Rare words (high idf) count most; repeats help less and less; long "
                                            "chunks are penalised a little.", S(C["dim"]))

    def d5(cv, x, y, w, h):
        idx_ = ctx["idx"]
        q = ctx["q"].value
        ctx["q"].draw(cv, x, y, w, True, C["blue"], "query ›")
        res, _, _ = idx_.query(q, "hybrid", 5)
        kw = idx_.bm25(q)
        top_kw = np.argsort(-kw)[:5]
        cw = (w - 2) // 3
        cols = [("keyword rank", [int(i) for i in top_kw if kw[i] > 0], C["magenta"])]
        if idx_.vecs is not None:
            qv = idx_.embed_query(q)
            vec = idx_.vecs @ qv if qv is not None else np.zeros(len(idx_.chunks))
            cols.insert(0, ("vector rank", [int(i) for i in np.argsort(-vec)[:5]], C["cyan"]))
        cols.append(("fused (RRF)", [r["i"] for r in res], C["green"]))
        for c_i, (title, items, col) in enumerate(cols):
            cx = x + c_i * (cw + 1)
            cv.put(cx, y + 2, title, S(col, bold=True))
            for k, i in enumerate(items):
                cv.put(cx, y + 3 + k, f"{k + 1}. chunk {i}", S(C["text"]))
        yy = y + 10
        cv.put(x, yy, "fused score = 1/(60 + vector rank) + 1/(60 + keyword rank):", S(C["dim"]))
        for k, r in enumerate(res[:4]):
            kr = f"1/(60+{r['rank_kw']})" if r["rank_kw"] else "0"
            cv.clip(x, yy + 1 + k, f"chunk {r['i']:<5} 1/(60+{r['rank_vec']}) + {kr} = {r['fused']:.4f}",
                    S(C["text"]), w)
        para(cv, x, yy + 6, w, "Ranks, not raw scores, so the two very different scales (cosine ~0..1, BM25 "
                               "~0..20) mix fairly. Elasticsearch and Milvus offer this same fusion.", S(C["dim"]))

    def d6(cv, x, y, w, h):
        para(cv, x, y, w, "Press Enter to open the full Search screen. Tip: put your own notes (.md or .txt) in "
                          "data/notes/ and they become what you search.", S(C["yellow"]))

    return [
        Step("Chunking", "Long documents are cut into overlapping pieces, so a match points at the right "
             "paragraph and nothing falls between two chunks.", search.chunk_text, ("step = max_words - overlap",
                                                                                     "chunks.append"), d1),
        Step("A vector per chunk", "Turn a chunk into one vector so it can be compared with a query.",
             search.Index.build, ("w = a / (a + freq[ids])", "V[i] = "), d2),
        Step("Remove the common direction", "A small fix with a big effect (it's called SIF).",
             search.Index.build, ("np.linalg.svd", "V = V - np.outer"), d3),
        Step("Keyword scoring: BM25", "The classic search formula, still used everywhere. Type a query.",
             search.Index.bm25, ("idf = self.idf.get", "s[i] += "), d4, inp="q"),
        Step("Hybrid: fuse the rankings", "Vector search catches meaning, keywords catch exact terms. Fuse both.",
             search.Index.query, ("rrf = ",), d5, inp="q"),
        Step("Your search engine", "Everything together.", search.Index.query, ("def query",), d6,
             lambda: app.open_tile("search"), "open Search"),
    ]


# ============================================================ chapter 4: transformer
def ch_transformer(app):
    ctx = {}
    f = app.focus
    tok = bpe.load(f)
    text = data.text_for(f)
    ids = np.array(tok.encode(text[:60_000]), dtype=np.int32)
    trained = gpt.load(f)
    rng = np.random.default_rng(1)
    fresh_cfg = dict(gpt.PRESETS["tiny"])
    fresh = gpt.init(fresh_cfg, len(tok), rng)
    ctx.update(tok=tok, ids=ids, fresh=(fresh, fresh_cfg), trained=(trained[0], trained[1]) if trained else None,
               use_trained=trained is not None, layer=0, head=0)
    start = 0
    for s_ in range(0, len(ids) - 20):
        if tok.vocab[ids[s_]].startswith(" ") is False and tok.vocab[ids[s_]][:1].isupper():
            start = s_
            break
    ctx["seq"] = ids[start:start + 13]

    def model():
        return ctx["trained"] if ctx["use_trained"] and ctx["trained"] else ctx["fresh"]

    def run():
        p, cfg = model()
        T = min(12, cfg["T"])
        x = ctx["seq"][:T][None]
        logits, _, (caches, xf, cf, idx_) = gpt.forward(p, cfg, x)
        ctx["run"] = dict(x=x[0], y=ctx["seq"][1:T + 1], logits=logits[0], caches=caches, p=p, cfg=cfg)
        return ctx["run"]

    def which():
        return "your trained model" if ctx["use_trained"] and ctx["trained"] else "a fresh, untrained model"

    def toggle(k):
        if k == "m" and ctx["trained"]:
            ctx["use_trained"] = not ctx["use_trained"]
            return True
        if k == "l":
            ctx["layer"] = (ctx["layer"] + 1) % model()[1]["L"]
            return True
        if k == "h":
            ctx["head"] = (ctx["head"] + 1) % model()[1]["H"]
            return True
        return False

    def lab(i):
        return cdisp(tok.vocab[i])[:9]

    def header(cv, x, y, w):
        p, cfg = model()
        s_ = f"{which()} · {cfg['L']} layers · {cfg['H']} heads · {cfg['d']}-d"
        if ctx["trained"]:
            s_ += "  (m: switch model)"
        cv.clip(x, y, s_, S(C["dim"]), w)

    def d1(cv, x, y, w, h):
        r = run()
        n = para(cv, x, y, w, "Training data is free: take a run of tokens, and the target at each position is "
                              "simply the next token. One sequence gives 12 training examples at once.")
        cv.segs(x, y + n + 1, [(f"{'pos':<5}{'input x':<14}", S(C["dim"])), ("target y (the next token)", S(C["dim"]))])
        for k, (a, b) in enumerate(zip(r["x"], r["y"])):
            if y + n + 2 + k >= y + h:
                break
            cv.put(x, y + n + 2 + k, f"{k:<5}", S(C["dim"]))
            cv.put(x + 5, y + n + 2 + k, cdisp(tok.vocab[a])[:12], S(C["text"], ui.CHIP_COLORS[0], bold=True))
            cv.put(x + 19, y + n + 2 + k, "→ " + cdisp(tok.vocab[b])[:14], S(C["green"]))

    def d2(cv, x, y, w, h):
        header(cv, x, y, w)
        p, cfg = model()
        r = run()
        n = 1 + para(cv, x, y + 1, w, "Each token id picks a row of the token table (what it is), and each position "
                                      "picks a row of the position table (where it is). They are added.")
        ww = max(8, (w - 16) // 3)
        cv.segs(x, y + n + 1, [(" " * 11, S()), ("token".ljust(ww + 2), S(C["cyan"])),
                               ("position".ljust(ww + 2), S(C["yellow"])), ("sum = input", S(C["green"]))])
        for k in range(min(6, len(r["x"]))):
            t = r["x"][k]
            yy = y + n + 2 + k
            cv.put(x, yy, f"{lab(t):<10}", S(C["text"]))
            strip_vals(cv, x + 11, yy, p["wte"][t], ww)
            cv.put(x + 11 + ww, yy, "+", S(C["dim"]))
            strip_vals(cv, x + 13 + ww, yy, p["wpe"][k], ww)
            cv.put(x + 13 + 2 * ww, yy, "=", S(C["dim"]))
            strip_vals(cv, x + 15 + 2 * ww, yy, p["wte"][t] + p["wpe"][k], ww)

    def d3(cv, x, y, w, h):
        header(cv, x, y, w)
        p, cfg = model()
        r = run()
        xv = p["wte"][r["x"][0]] + p["wpe"][0]
        out, _ = gpt.ln_f(xv[None], p["0.ln1g"], p["0.ln1b"])
        out = out[0]
        n = 1 + para(cv, x, y + 1, w, "LayerNorm rescales each token's vector to mean 0, spread 1 (then a learned "
                                      "scale and shift). It keeps numbers in a healthy range as they flow through "
                                      "many layers.")
        for k, (lab_, v) in enumerate((("before", xv), ("after", out))):
            yy = y + n + 1 + k * 3
            cv.segs(x, yy, [(f"{lab_:<7}", S(C["text"], bold=True)), (f"mean {v.mean():+.3f}   std {v.std():.3f}",
                                                                      S(C["sub"]))])
            strip_vals(cv, x, yy + 1, v, w)

    def d4(cv, x, y, w, h):
        header(cv, x, y, w)
        r = run()
        L, H = ctx["layer"], ctx["head"]
        h_, c1, q, k_, v, A, yt, *_ = r["caches"][L]
        T = len(r["x"])
        hd = q.shape[-1]
        n = 1 + para(cv, x, y + 1, w, f"Every token makes a query (what am I looking for?), a key (what do I "
                                      f"contain?) and a value (what do I pass on?). Layer {L}, head {H} "
                                      f"(l / h to change). Scores for the last token, {lab(r['x'][-1])!r}:")
        raw = (q[0, H, -1] @ k_[0, H].T) / math.sqrt(hd)
        mx = float(np.abs(raw).max()) or 1
        for j in range(T):
            yy = y + n + 1 + j
            if yy >= y + h:
                break
            cv.put(x, yy, f"{lab(r['x'][j]):<10}", S(C["text"]))
            bw = max(4, (w - 22) // 2)
            val = float(raw[j])
            if val >= 0:
                hbar(cv, x + 11 + bw, yy, bw, val / mx, [C["cyan"], C["cyan"]])
            else:
                fill = int(-val / mx * bw)
                cv.put(x + 11 + bw - fill, yy, "█" * fill, S(C["red"]))
            cv.put(x + 12 + 2 * bw, yy, f"{val:+.2f}", S(C["sub"]))
        cv.put(x, y + n + 2 + T, f"score = q · k / √{hd}", S(C["dim"]))

    def d5(cv, x, y, w, h):
        header(cv, x, y, w)
        r = run()
        L, H = ctx["layer"], ctx["head"]
        A = r["caches"][L][5][0, H]
        T = len(r["x"])
        n = 1 + para(cv, x, y + 1, w, f"Softmax turns scores into weights that sum to 1. The causal mask hides the "
                                      f"future (·), so a token can only look back. Layer {L}, head {H}. Each row: "
                                      f"where that token looks.")
        cell = max(2, min(4, (w - 11) // T))
        for i in range(T):
            yy = y + n + 1 + i
            if yy >= y + h - 1:
                break
            cv.put(x, yy, f"{lab(r['x'][i]):<10}", S(C["text"]))
            for j in range(T):
                if j > i:
                    cv.put(x + 11 + j * cell, yy, "·".center(cell), S(C["faint"]))
                else:
                    cv.put(x + 11 + j * cell, yy, "█" * cell, S(heat(float(A[i, j]))))
        cv.put(x, y + n + 2 + T, "brighter = more attention", S(C["dim"]))

    def d6(cv, x, y, w, h):
        header(cv, x, y, w)
        r = run()
        p, cfg = r["p"], r["cfg"]
        L = ctx["layer"]
        caches = r["caches"]
        yt = caches[L][6][0, -1]
        o = yt @ p[f"{L}.Wo"] + p[f"{L}.bo"]
        xin = p["wte"][r["x"][-1]] + p["wpe"][len(r["x"]) - 1] if L == 0 else None
        n = 1 + para(cv, x, y + 1, w, "The output is the weighted mix of the values, projected back to the model "
                                      "size, then ADDED to the input. That 'residual' path lets information skip "
                                      "layers, which is why deep transformers train at all.")
        rows = [("mixed values", yt), ("projected", o)]
        if xin is not None:
            rows = [("input x", xin)] + rows + [("x + attention", xin + o)]
        for k, (lab_, v) in enumerate(rows):
            cv.put(x, y + n + 1 + k * 2, f"{lab_}  (length {np.linalg.norm(v):.2f})", S(C["sub"]))
            strip_vals(cv, x, y + n + 2 + k * 2, v, w)

    def d7(cv, x, y, w, h):
        r = run()
        f_ = r["caches"][ctx["layer"]][9]
        n = para(cv, x, y, w, "Then each token alone goes through a small 2-layer network (4× wider inside) with "
                              "GELU: like ReLU, but smooth. This is where much of the 'knowledge' is stored.")
        br = ui.Braille(min(40, w), 8)
        pts = []
        for i in range(80):
            z = -3 + 6 * i / 79
            g = 0.5 * z * (1 + math.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)))
            pts.append((i, g, max(0, z)))
        for i, g, rl in pts:
            br.dot(i, int((3 - rl) / 3.4 * 31), C["faint"])
            br.dot(i, int((3 - g) / 3.4 * 31), C["green"])
        br.blit(cv, x, y + n + 1)
        cv.put(x, y + n + 9, "green = GELU, grey = ReLU, x from −3 to 3", S(C["dim"]))
        kv(cv, x, y + n + 11, [("MLP width", f_.shape[-1]),
                               ("active neurons", f"{100 * float((f_ > 0).mean()):.0f}%  (output > 0)")])

    def d8(cv, x, y, w, h):
        header(cv, x, y, w)
        r = run()
        logits = r["logits"][-1]
        pr = gpt.softmax(logits)
        target = int(r["y"][-1])
        top = np.argsort(-pr)[:7]
        n = 1 + para(cv, x, y + 1, w, f"After the last layer, each position scores all {len(pr):,} tokens; softmax "
                                      f"makes probabilities. Loss = −log(probability of the real next token).")
        cv.put(x, y + n + 1, f"after {lab(r['x'][-1])!r} the model guesses:", S(C["dim"]))
        for k, i in enumerate(top):
            hit = i == target
            cv.clip(x, y + n + 2 + k, ("▶ " if hit else "  ") + repr(tok.vocab[i]), S(C["green"] if hit else C["text"],
                                                                                      bold=hit), 16)
            hbar(cv, x + 17, y + n + 2 + k, max(6, w - 26), float(pr[i]) / float(pr[top[0]]), [C["purple"], C["magenta"]])
            cv.put(x + w - 7, y + n + 2 + k, f"{100 * pr[i]:5.1f}%", S(C["sub"]))
        pt = float(pr[target])
        kv(cv, x, y + n + 10, [("real next token", repr(tok.vocab[target])), ("its probability", f"{100 * pt:.2f}%"),
                               ("loss = −log p", f"{-math.log(max(pt, 1e-12)):.3f}"),
                               ("random guessing", f"{math.log(len(pr)):.3f}  (= log of vocab size)")])

    def a9():
        ctx["check"] = gpt.gradcheck()

    def d9(cv, x, y, w, h):
        n = para(cv, x, y, w, "Backprop runs the chain rule backwards through every operation. Here it is "
                              "hand-written, so it must be tested: nudge a weight, see how the loss moves, compare "
                              "with the formula. Press Enter to check every parameter.")
        res = ctx.get("check")
        if not res:
            return
        cols = 2
        per = math.ceil(len(res) / cols)
        cw = w // cols
        for i, (name, err) in enumerate(res):
            c_, r_ = divmod(i, per)
            yy = y + n + 1 + r_
            if yy >= y + h:
                continue
            ok = err < 1e-4
            cv.put(x + c_ * cw, yy, ("✓ " if ok else "✗ ") + f"{name:<10} {err:.0e}", S(C["green"] if ok else C["red"]))

    def a10(n=1):
        st = ctx.setdefault("learn", None)
        if st is None:
            r2 = np.random.default_rng(7)
            cfg = dict(gpt.PRESETS["tiny"])
            p = gpt.init(cfg, len(tok), r2)
            T = min(24, cfg["T"])
            ix = r2.integers(0, len(ids) - T - 1, 4)
            X = np.stack([ids[i:i + T] for i in ix])
            Y = np.stack([ids[i + 1:i + T + 1] for i in ix])
            st = ctx["learn"] = dict(p=p, cfg=cfg, X=X, Y=Y, m={k: np.zeros_like(a) for k, a in p.items()},
                                     v={k: np.zeros_like(a) for k, a in p.items()}, t=0, losses=[])
        for _ in range(n):
            _, loss, cache = gpt.forward(st["p"], st["cfg"], st["X"], st["Y"])
            g = gpt.backward(st["p"], st["cfg"], cache, st["Y"])
            st["t"] += 1
            for k in st["p"]:
                st["m"][k] = 0.9 * st["m"][k] + 0.1 * g[k]
                st["v"][k] = 0.99 * st["v"][k] + 0.01 * g[k] * g[k]
                mh = st["m"][k] / (1 - 0.9 ** st["t"])
                vh = st["v"][k] / (1 - 0.99 ** st["t"])
                st["p"][k] -= (1e-2 * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            st["losses"].append(loss)

    def d10(cv, x, y, w, h):
        n = para(cv, x, y, w, "One learning step: forward pass → loss → backward pass (gradients) → Adam nudges "
                              "every weight. Press Enter for one step, or a for ten. A fresh model on the SAME "
                              "4 sequences, so you can watch it memorise them.")
        st = ctx.get("learn")
        if not st:
            return
        L = st["losses"]
        kv(cv, x, y + n + 1, [("steps", st["t"]), ("loss", f"{L[-1]:.3f}  (started {L[0]:.3f})")])
        line_chart(cv, x, y + n + 4, w, max(4, h - n - 6), [(L, C["magenta"])])

    def d11(cv, x, y, w, h):
        g = gpt.load(f)
        if g:
            cfg = g[1]
            para(cv, x, y, w, f"✓ Trained: {cfg.get('total_steps', 0):,} steps, best val loss "
                              f"{cfg.get('best_val', 0):.3f}. Go back through this chapter with m to compare the "
                              f"fresh and trained model: attention patterns change completely.", S(C["green"]))
        else:
            para(cv, x, y, w, "Press Enter to open the trainer and start (small model). On a Pi Zero this takes a "
                              "while: train on your laptop for speed (see README). Esc brings you back.",
                 S(C["yellow"]))

    keys = toggle
    return [
        Step("Inputs and targets", "A language model has one job: predict the next token.", gpt.Trainer.batch,
             ("x = np.stack", "y = np.stack"), d1),
        Step("Embeddings: what + where", "Tokens become vectors.", gpt.forward, ('x = p["wte"][idx] + p["wpe"][:T]',),
             d2, keys=keys),
        Step("LayerNorm", "Keeping the numbers healthy.", gpt.ln_f, ("mu = ", "rstd = ", "xh = "), d3, keys=keys),
        Step("Queries, keys, values", "The heart of attention.", gpt.forward,
             ("qkv = h @", "q, k, v = ", "s = (q @ k"), d4, keys=keys),
        Step("Mask + softmax = attention", "Who looks at whom.", gpt.forward,
             ("s = np.where(mask", "A = np.exp(s)", "A /= A.sum"), d5, keys=keys),
        Step("Mix values, add the residual", "Information moves between tokens.", gpt.forward,
             ("yt = (A @ v)", "x1 = x + yt"), d6, keys=keys),
        Step("The MLP and GELU", "Each token thinks on its own.", gpt.forward,
             ("f = h2 @", "a, t = gelu_f(f)", "x2 = x1 + a"), d7, keys=keys),
        Step("Predict the next token", "From vectors back to words.", gpt.forward,
             ("logits = xf @", "lse = ", "loss = "), d8, keys=keys),
        Step("Backprop, checked", "Every gradient, written by hand.", gpt.backward,
             ("ds = A * (dA", "dq = ds @ k", "dk = "), d9, a9, "run the gradient check"),
        Step("One step of learning (try it!)", "Forward, backward, update.", gpt.Trainer.step,
             ("g = backward", "self.m[k] = ", "self.p[k] -= "), d10, lambda: a10(1), "one step",
             keys=lambda k: (a10(10), True)[1] if k == "a" else False),
        Step("Train it for real", "Thousands of steps on all of your text.", gpt.Trainer.step, ("def step",), d11,
             lambda: app.open_tile("gpt", start=True), "open the trainer and start"),
    ]


# ============================================================ chapter 5: generation
def ch_generate(app):
    ctx = {}
    f = app.focus
    tok = bpe.load(f)
    p, cfg, _ = gpt.load(f)
    rng = np.random.default_rng()
    ctx.update(tok=tok, p=p, cfg=cfg, temp=0.8, rng=rng)
    nl = tok.id.get("\n", 0)
    ctx["ids"] = tok.encode("Once upon a time") or [nl]
    ctx["prompt_len"] = len(ctx["ids"])
    ctx["log"] = []

    def a1():
        info = gpt.step_info(p, cfg, ctx["ids"], ctx["temp"], rng)
        ctx["ids"].append(info["next"])
        ctx["log"].append(info)

    def text_view(cv, x, y, w, lines=4):
        toks = [tok.vocab[i] for i in ctx["ids"]]
        cx, cy = x, y
        for i, t in enumerate(toks):
            s_ = t.replace("\n", "⏎")
            last = i == len(toks) - 1 and ctx["log"]
            for ch in s_:
                if cx >= x + w:
                    cx, cy = x, cy + 1
                if cy >= y + lines:
                    return
                cv.put(cx, cy, ch, S((255, 255, 255) if last else (C["sub"] if i < ctx["prompt_len"] else C["text"]),
                                     C["magenta"] if last else None, bold=bool(last)))
                cx += 1

    def d1(cv, x, y, w, h):
        n = para(cv, x, y, w, "Generation is a loop: run the model on everything so far, get probabilities for "
                              "the next token, pick one, append it, repeat. Press Enter for one turn of the loop.")
        text_view(cv, x, y + n + 1, w, 5)
        yy = y + n + 7
        cv.put(x, yy, "the last few turns:", S(C["dim"]))
        for k, info in enumerate(ctx["log"][-(h - n - 9):]):
            cv.put(x, yy + 1 + k, f"picked {tok.vocab[info['next']]!r:<14} with p = {info['p_next']:.2f}",
                   S(C["text"]))

    def dist(temp):
        logits, *_ = gpt.forward(p, cfg, np.array([ctx["ids"][-cfg["T"]:]]))
        return gpt.softmax(logits[0, -1] / temp)

    def d2(cv, x, y, w, h):
        n = para(cv, x, y, w, "Before softmax, the scores are divided by the temperature. Low temperature "
                              "sharpens (safe, repetitive), high flattens (creative, chaotic). t / g change the "
                              "middle column.")
        temps = [0.3, ctx["temp"], 1.5]
        cw = (w - 2) // 3
        for c_, t in enumerate(temps):
            pr = dist(t)
            top = np.argsort(-pr)[:7]
            cx = x + c_ * (cw + 1)
            cv.put(cx, y + n + 1, f"temperature {t:.1f}", S(C["magenta"], bold=True))
            for k, i in enumerate(top):
                cv.clip(cx, y + n + 2 + k * 2, repr(tok.vocab[i]), S(C["text"]), cw)
                hbar(cv, cx, y + n + 3 + k * 2, cw - 6, float(pr[i]), [C["purple"], C["magenta"]])
                cv.put(cx + cw - 5, y + n + 3 + k * 2, f"{100 * pr[i]:3.0f}%", S(C["sub"]))

    def a3():
        pr = dist(ctx["temp"])
        ctx["draws"] = collections.Counter(int(rng.choice(len(pr), p=pr)) for _ in range(40))
        ctx["dpr"] = pr

    def d3(cv, x, y, w, h):
        n = para(cv, x, y, w, "Picking isn't 'take the top one': it's a weighted dice roll, so you get variety. "
                              "Press Enter to roll 40 times from the same position.")
        if "draws" not in ctx:
            return
        pr = ctx["dpr"]
        for k, (i, c_) in enumerate(ctx["draws"].most_common(8)):
            cv.clip(x, y + n + 1 + k, repr(tok.vocab[i]), S(C["text"]), 14)
            hbar(cv, x + 15, y + n + 1 + k, max(6, w - 34), c_ / 40, [C["magenta"], C["magenta"]])
            cv.put(x + w - 18, y + n + 1 + k, f"{c_:>2}/40 vs {100 * pr[i]:4.1f}%", S(C["sub"]))

    def d4(cv, x, y, w, h):
        para(cv, x, y, w, "Press Enter to open the Brain view: this same loop, with the attention heat-map, "
                          "every head, and the guesses live.", S(C["yellow"]))

    def k2(k):
        if k == "t":
            ctx["temp"] = min(2.0, round(ctx["temp"] + 0.1, 1))
            return True
        if k == "g":
            ctx["temp"] = max(0.1, round(ctx["temp"] - 0.1, 1))
            return True
        return False

    return [
        Step("The generation loop (try it!)", "How a model writes.", gpt.generate,
             ("info = step_info", "ids.append"), d1, a1, "one more token"),
        Step("Temperature", "How adventurous to be.", gpt.step_info, ("probs = softmax(logits[0, -1] / max(temp",),
             d2, keys=k2),
        Step("Sampling (try it!)", "A weighted dice roll.", gpt.step_info, ("nxt = int(rng.choice",), d3, a3,
             "roll 40 times"),
        Step("Watch it think", "", gpt.step_info, ("attn = [",), d4, lambda: app.open_tile("brain"),
             "open the Brain view"),
    ]


# ============================================================ chapter 6: network
class LessonServer:
    """The smallest possible web server: one socket, one request at a time, so every step is visible."""
    def __init__(self, port=8090):
        self.port = port
        self.sock = None
        self.conn = None
        self.addr = None
        self.raw = b""
        self.sent = b""
        self.state = "closed"
        self.served = 0

    def listen(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)        # a TCP socket
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.port))                               # claim the port on every interface
        self.sock.listen(1)                                                  # start accepting connections
        self.sock.settimeout(0.5)
        self.state = "listening"
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self):
        while self.state == "listening":
            try:
                conn, addr = self.sock.accept()                               # blocks until someone connects
            except socket.timeout:
                continue
            except OSError:
                return
            conn.settimeout(3)
            raw = b""
            try:
                while b"\r\n\r\n" not in raw:                                 # read until the blank line
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
            except socket.timeout:
                pass
            if not raw:                                                       # browsers sometimes open a spare
                conn.close()                                                  # connection and never use it
                continue
            if b"/favicon.ico" in raw.split(b"\r\n")[0]:
                conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                conn.close()
                continue
            self.conn, self.addr, self.raw = conn, addr, raw
            self.state = "connected"

    def respond(self, html):
        body = html.encode()
        head = ("HTTP/1.1 200 OK\r\n"                                         # status line
                "Content-Type: text/html; charset=utf-8\r\n"                  # what the body is
                f"Content-Length: {len(body)}\r\n"                            # how long it is
                "Connection: close\r\n"
                "\r\n").encode()                                              # blank line: headers done
        self.sent = head + body
        self.conn.sendall(self.sent)                                          # bytes go out over Wi-Fi
        self.conn.close()
        self.served += 1
        self.state = "listening"                                              # ready for the next visitor
        threading.Thread(target=self._wait, daemon=True).start()

    def close(self):
        self.state = "closed"
        for s_ in (self.conn, self.sock):
            try:
                if s_:
                    s_.close()
            except OSError:
                pass


def ch_network(app):
    ctx = {}
    srv_ = LessonServer(8090)
    ctx["srv"] = srv_
    host = socket.gethostname()
    ip = netinfo.primary_ip()

    def a1():
        if srv_.state == "closed":
            try:
                srv_.listen()
            except OSError as e:
                ctx["err"] = str(e)

    def d1(cv, x, y, w, h):
        n = para(cv, x, y, w, "A server is a program that asks the operating system for a port and waits. "
                              "socket() makes an endpoint, bind() claims port 8090, listen() starts accepting. "
                              "Press Enter to do all three, for real.")
        if ctx.get("err"):
            cv.put(x, y + n + 1, "✗ " + ctx["err"], S(C["red"]))
            return
        if srv_.state == "closed":
            return
        cv.put(x, y + n + 1, "✓ listening. The kernel's socket table now shows:", S(C["green"], bold=True))
        rows = [r for r in netinfo.tcp_table() if r["lport"] == 8090][:6]
        for k, r in enumerate(rows):
            cv.put(x + 2, y + n + 2 + k, f"{r['state']:<12} {r['local']}:{r['lport']}", S(C["cyan"]))
        if not rows:
            cv.put(x + 2, y + n + 2, "(the socket table is only readable on Linux, e.g. the Pi)", S(C["dim"]))

    def d2(cv, x, y, w, h):
        n = para(cv, x, y, w, "accept() now blocks until a browser connects. Your turn: on your laptop, open")
        cv.put(x + 2, y + n + 1, f"http://{host}.local:8090", S(C["cyan"], bold=True))
        cv.put(x + 2, y + n + 2, f"http://{ip}:8090", S(C["cyan"], bold=True))
        if srv_.state == "closed":
            cv.put(x, y + n + 4, "(go back one step and press Enter to start listening first)", S(C["yellow"]))
        elif srv_.state == "listening":
            cv.put(x, y + n + 4, f"{ui.spinner()} waiting for a connection…", S(C["yellow"]))
        else:
            a, p = srv_.addr
            cv.put(x, y + n + 4, "✓ connected!", S(C["green"], bold=True))
            kv(cv, x, y + n + 5, [("from", f"{a}:{p}"), ("your port", f"{p}  ← an 'ephemeral' port your laptop "
                                                                     f"picked just for this connection")], w)
            para(cv, x, y + n + 8, w, "The browser is now waiting for an answer: look, its loading spinner is "
                                      "going. Press → to read what it sent.", S(C["dim"]))

    def d3(cv, x, y, w, h):
        if not srv_.raw:
            para(cv, x, y, w, "Nothing received yet: do the previous step first.", S(C["yellow"]))
            return
        raw = srv_.raw
        n = para(cv, x, y, w, f"These are the exact {len(raw)} bytes your browser sent. The first bytes as hex, "
                              f"then as text:")
        hexdump(cv, x, y + n + 1, w, 4 if w < 71 else 2, raw[:32], [], {})
        lines = raw.split(b"\r\n\r\n")[0].decode("latin-1").split("\r\n")
        method, path, ver = (lines[0].split(" ") + ["", "", ""])[:3]
        yy = y + n + 4
        cv.segs(x, yy, [("method ", S(C["dim"])), (method, S(C["yellow"], bold=True)), ("   path ", S(C["dim"])),
                        (path, S(C["yellow"], bold=True)), ("   version ", S(C["dim"])), (ver, S(C["yellow"], bold=True))])
        for k, ln in enumerate(lines[1:h - (yy - y) - 2]):
            name, _, val = ln.partition(":")
            cx = cv.put(x, yy + 2 + k, name, S(C["cyan"]))
            cv.clip(cx, yy + 2 + k, ":" + val + "␍␊", S(C["text"]), x + w - cx)

    def a4():
        if srv_.state != "connected":
            return
        a, p = srv_.addr
        html = (f"<html><body style='font-family:monospace;background:#0d0b1a;color:#e2e2f0;padding:40px'>"
                f"<h1 style='color:#ff3cbe'>Hello from {host}!</h1>"
                f"<p>You are <b>{a}</b>, connecting from port <b>{p}</b>.</p>"
                f"<p>This page was written byte by byte by the ZeroLab journey.</p>"
                f"<p>Refresh to send another request, then press Enter in the lab again.</p></body></html>")
        srv_.respond(html)

    def d4(cv, x, y, w, h):
        n = para(cv, x, y, w, "An HTTP response is text too: a status line, headers, a blank line, the body. "
                              "Press Enter to send it, then look at your browser.")
        if not srv_.sent:
            if srv_.state != "connected":
                cv.put(x, y + n + 1, "(needs a waiting browser: open the URL from step 2)", S(C["yellow"]))
            return
        cv.put(x, y + n + 1, f"✓ sent {len(srv_.sent)} bytes ({srv_.served} page(s) served so far):",
               S(C["green"], bold=True))
        head = srv_.sent.split(b"\r\n\r\n")[0].decode().split("\r\n")
        for k, ln in enumerate(head):
            cv.put(x + 2, y + n + 2 + k, ln + "␍␊", S(C["yellow"] if k == 0 else C["text"]))
        cv.put(x + 2, y + n + 2 + len(head), "␍␊", S(C["faint"]))
        para(cv, x + 2, y + n + 3 + len(head), w - 2, srv_.sent.split(b"\r\n\r\n", 1)[1].decode()[:200],
             S(C["dim"]), 3)

    def d5(cv, x, y, w, h):
        name = f"{host}.local"
        pkt, spans, _ = dns.build_query(name, "A", rd=False, qid=0)
        n = para(cv, x, y, w, f"How did your laptop turn '{name}' into {ip}? It shouted on the local network "
                              f"(multicast to 224.0.0.251, port 5353): 'who is {name}?' and the Pi answered. "
                              f"This is that question, byte by byte:")
        hexdump(cv, x, y + n + 1, w, 4, pkt, spans, DNS_COLORS)
        yy = y + n + 6
        for k, (a, b, fld, mean, g) in enumerate(spans[:h - (yy - y)]):
            cv.put(x, yy + k, "■", S(DNS_COLORS.get(g, C["sub"])))
            cv.clip(x + 2, yy + k, f"{fld:<8} {mean}", S(C["sub"]), w - 2)

    def d6(cv, x, y, w, h):
        para(cv, x, y, w, "Press Enter to open the Network screen: the full lab server (the brain view in your "
                          "browser), the wire view, iterative DNS from the root servers, and the live socket "
                          "table. NETWORKING.md has seven hands-on lessons.", S(C["yellow"]))

    steps = [
        Step("socket, bind, listen (try it!)", "Every server on the internet starts like this.", LessonServer.listen,
             ("socket.socket", "bind(", "listen(1)"), d1, a1, "start listening on 8090"),
        Step("accept: a visitor arrives", "Now involve a second computer.", LessonServer._wait,
             ("self.sock.accept()",), d2),
        Step("Read the raw request", "HTTP is just text.", LessonServer._wait, ("conn.recv", "while b\"\\r\\n\\r\\n\""), d3),
        Step("Write a response by hand (try it!)", "Answer the browser.", LessonServer.respond,
             ("HTTP/1.1 200 OK", "Content-Length", "sendall"), d4, a4, "send the response"),
        Step("Names on the local network", "The step before all of this.", dns.build_query,
             ("pkt = struct.pack", "label.encode()"), d5),
        Step("Explore the network lab", "", LessonServer.close, ("def close",), d6,
             lambda: app.open_tile("net"), "open the Network screen"),
    ]
    ctx["cleanup"] = srv_.close
    steps[0].cleanup = srv_.close
    return steps


# ============================================================ chapter 7: together
def ch_together(app):
    ctx = {}
    f = app.focus
    q = TextInput("a little dog lost his ball in the park", "ask about your text")
    ctx["q"] = q
    ctx["stages"] = []

    def ready():
        return dict(tok=bpe.load(f), w2v=w2v.load(f), gpt=gpt.load(f))

    STAGES = ["tokenize", "embed", "search", "prompt", "generate"]

    def pipeline(question):
        r = ready()
        tok, m, g = r["tok"], r["w2v"], r["gpt"]
        t0 = time.perf_counter()
        ids = tok.encode(" " + question)
        yield ("tokenize", [tok.vocab[i] for i in ids], time.perf_counter() - t0)
        t0 = time.perf_counter()
        idx = app.index.get(f, (None, None))[0]
        if idx is None:
            idx = search.Index()
            docs, _ = search.sources(f)
            for _ in idx.build(docs[:300], tok, m):
                pass
            app.index[f] = (idx, "journey")
        qv = idx.embed_query(question) if idx.vecs is not None else None
        yield ("embed", qv, time.perf_counter() - t0)
        t0 = time.perf_counter()
        res, _, _ = idx.query(question, "hybrid", 3)
        yield ("search", res, time.perf_counter() - t0)
        best = res[0]["text"] if res else question
        p, cfg, _ = g
        pids = tok.encode(best)[-(cfg["T"] - 24):]
        yield ("prompt", tok.decode(pids), 0.0)
        rng = np.random.default_rng()
        ids2 = list(pids)
        out = []
        for _ in range(40):
            t0 = time.perf_counter()
            info = gpt.step_info(p, cfg, ids2, 0.8, rng)
            ids2.append(info["next"])
            out.append(tok.vocab[info["next"]])
            yield ("generate", "".join(out), time.perf_counter() - t0)

    def a2():
        r = ready()
        if not all(r.values()):
            return
        ctx["run"] = pipeline(q.value)
        ctx["stages"] = []
        ctx["times"] = collections.defaultdict(float)

    def up2():
        run = ctx.get("run")
        if not run:
            return
        try:
            name, val, dt = next(run)
            ctx["times"][name] += dt
            ctx["stages"] = [s_ for s_ in ctx["stages"] if s_[0] != name] + [(name, val)]
        except StopIteration:
            ctx["run"] = None

    def d1(cv, x, y, w, h):
        r = ready()
        n = para(cv, x, y, w, "You've built every piece. Connected, they make a tiny version of RAG "
                              "(retrieval-augmented generation), the pattern behind most AI assistants: "
                              "find relevant text, then let the model write with it in front of it.")
        items = [("your question", True), ("tokenizer", bool(r["tok"])), ("embeddings", bool(r["w2v"])),
                 ("hybrid search", bool(r["tok"])), ("transformer", bool(r["gpt"])), ("answer", all(r.values()))]
        yy = y + n + 1
        for k, (name, ok) in enumerate(items):
            col = C["green"] if ok else C["faint"]
            box(cv, x + 2, yy, 24, 3, col, None)
            cv.put(x + 4, yy + 1, ("● " if ok else "○ ") + name, S(col, bold=ok))
            if k < len(items) - 1:
                cv.put(x + 13, yy + 3, "▼", S(C["cyan"] if ok else C["faint"]))
            yy += 4
            if yy + 3 > y + h:
                break
        if not all(r.values()):
            missing = [k for k, v in r.items() if not v]
            cv.clip(x + 30, y + n + 2, "still to train: " + ", ".join(missing), S(C["yellow"]), w - 30)

    def d2(cv, x, y, w, h):
        r = ready()
        q.draw(cv, x, y, w, True, C["pink"], "ask ›")
        if not all(r.values()):
            cv.put(x, y + 2, "Train the tokenizer, embeddings and transformer first (chapters 1, 2, 4).",
                   S(C["yellow"]))
            return
        if not ctx["stages"]:
            cv.put(x, y + 2, "Press Enter to run the whole pipeline and watch each stage.", S(C["dim"]))
            return
        yy = y + 2
        got = dict(ctx["stages"])
        for name in STAGES:
            if yy >= y + h - 1:
                break
            done = name in got
            ms = ctx["times"].get(name, 0) * 1000
            cv.segs(x, yy, [(("✓ " if done else "· ") + name, S(C["green"] if done else C["faint"], bold=done)),
                            (f"   {ms:.0f} ms" if done else "", S(C["dim"]))])
            val = got.get(name)
            yy += 1
            if not done:
                continue
            if name == "tokenize":
                yy += put_tokens(cv, x + 2, yy, w - 2, val, 1)
            elif name == "embed":
                if val is not None:
                    strip_vals(cv, x + 2, yy, val, w - 2)
                yy += 1
            elif name == "search":
                for r_ in val[:2]:
                    cv.clip(x + 2, yy, f"{r_['where'][0]}: {r_['text']}", S(C["sub"]), w - 2)
                    yy += 1
            elif name == "prompt":
                yy += para(cv, x + 2, yy, w - 2, "…" + tdisp(val[-160:]), S(C["dim"]), 2)
            elif name == "generate":
                yy += para(cv, x + 2, yy, w - 2, tdisp(val), S(C["text"]), 4)
            yy += 1

    def a3():
        app.ensure_server()

    def d3(cv, x, y, w, h):
        n = para(cv, x, y, w, "Put it on the network. The lab server exposes the same pieces over HTTP: "
                              "/api/search is chapter 3, /api/generate streams chapter 5 with attention from "
                              "chapter 4. Press Enter to start it, then open it on your laptop.")
        sv = app.server
        if sv and sv.running:
            host, ip = socket.gethostname(), netinfo.primary_ip()
            cv.put(x, y + n + 1, "✓ serving", S(C["green"], bold=True))
            cv.put(x + 2, y + n + 2, f"http://{host}.local:{sv.port}", S(C["cyan"], bold=True))
            cv.put(x + 2, y + n + 3, f"http://{ip}:{sv.port}", S(C["cyan"], bold=True))
            cv.put(x, y + n + 5, f"requests so far: {sv.stats['requests']}", S(C["sub"]))

    def d4(cv, x, y, w, h):
        r = ready()
        t = time.time()
        title = "★  YOU BUILT A LANGUAGE MODEL FROM SCRATCH  ★"
        ui.grad_text(cv, x + max(0, (w - len(title)) // 2), y, title, ui.NEON + [C["pink"]],
                     round(t * 0.15 % 1, 1))
        rows = []
        if r["tok"]:
            rows.append(("tokenizer", f"{len(r['tok']):,} tokens learned by byte-pair encoding"))
        if r["w2v"]:
            rows.append(("embeddings", f"{r['w2v'].dim}-dimensional word2vec vectors"))
        idx = app.index.get(f, (None, None))[0]
        if idx:
            rows.append(("search", f"{len(idx.chunks):,} chunks, vectors + BM25 + rank fusion"))
        if r["gpt"]:
            cfg = r["gpt"][1]
            rows.append(("transformer", f"{gpt.n_params(r['gpt'][0]):,} parameters · {cfg['L']} layers · "
                                        f"{cfg.get('total_steps', 0):,} steps"))
        rows.append(("network", "a web server, HTTP and DNS by hand"))
        for k, (a, b) in enumerate(rows):
            cv.segs(x + 2, y + 2 + k, [(f"✓ {a:<13}", S(C["green"], bold=True)), (b, S(C["text"]))], w - 2)
        yy = y + 4 + len(rows)
        nexts = ["Train a bigger transformer on Kaggle's free GPUs, then run it here",
                 "Put your own notes in data/notes/ and search them",
                 "Add an endpoint to tlm/server.py (NETWORKING.md, challenge 5)",
                 "Put the project on GitHub, with a recording of the brain view"]
        cv.put(x, yy, "where to go next:", S(C["yellow"], bold=True))
        for k, s_ in enumerate(nexts):
            if yy + 1 + k < y + h:
                cv.clip(x + 2, yy + 1 + k, "→ " + s_, S(C["sub"]), w - 2)

    return [
        Step("The whole pipeline", "Five chapters, one system.", search.Index.query, ("def query",), d1),
        Step("Ask it something (try it!)", "Run every stage live.", gpt.step_info, ("def step_info",), d2, a2,
             "run the pipeline", inp="q", update=up2),
        Step("Serve it", "From your Pi to any browser on your Wi-Fi.", gpt.generate, ("def generate",), d3, a3,
             "start the lab server"),
        Step("What you built", "", None, (), d4),
    ]


# ============================================================ chapters
def needs_bpe(app):
    return None if bpe.load(app.focus) else "train the tokenizer (chapter 1) first"


def needs_gpt(app):
    if not bpe.load(app.focus):
        return "train the tokenizer (chapter 1) first"
    return None if gpt.load(app.focus) else "train the transformer (chapter 4) first"


CHAPTERS = [
    Chapter("tok", "From text to numbers", "byte-pair encoding, one merge at a time", C["cyan"], ch_tokenizer,
            n=7),
    Chapter("emb", "Words as points in space", "word2vec: pairs, negatives, dot products", C["green"], ch_embed,
            needs_bpe, n=8),
    Chapter("search", "Finding by meaning", "chunking, vectors, BM25, rank fusion", C["blue"], ch_search, needs_bpe,
            n=6),
    Chapter("gpt", "Inside a transformer", "embeddings, attention, MLP, backprop", C["purple"], ch_transformer,
            needs_bpe, n=11),
    Chapter("gen", "Writing one token at a time", "the loop, temperature, sampling", C["magenta"], ch_generate,
            needs_gpt, n=4),
    Chapter("net", "Talking over the network", "sockets, HTTP and DNS by hand", C["orange"], ch_network, n=6),
    Chapter("all", "Putting it all together", "a tiny RAG system, served to your browser", C["pink"], ch_together,
            n=4),
]


PATH = Path("ai", "AI from scratch", "◉", C["magenta"],
            "tokenizer → embeddings → search → transformer → RAG, built and run on your Pi",
            CHAPTERS,
            "Build every piece of a modern language-model system yourself, in plain NumPy: the tokenizer, "
            "word vectors, hybrid search, a transformer with hand-written backprop, generation, and a tiny "
            "RAG pipeline served to your browser.")
CHAPTERS[5].live_label = "Live · happening on your network right now"
CHAPTERS[6].live_label = "Live · your whole system"
