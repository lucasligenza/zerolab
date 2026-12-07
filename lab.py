#!/usr/bin/env python3
"""
ZeroLab - learn AI, networking, security, systems and DevOps from zero, on a Raspberry Pi.

    python3 lab.py                  the full-screen lab
    python3 lab.py serve            just the web server (brain view in your browser)
    python3 lab.py gradcheck        verify every hand-written transformer gradient

Keys everywhere: arrows to move, Enter to open, Tab to switch tabs, Esc to go back.
"""
import argparse
import datetime
import math
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tlm import backend, bpe, data, dns, gpt, netinfo, search, ui, w2v, wire  # noqa: E402
from tlm import server as srv  # noqa: E402
from tlm import learn, paths as lpaths  # noqa: E402
from tlm.ui import C, TextInput, box, grad, grad_text, hbar, heat, line_chart, panel, style  # noqa: E402

S = style


from tlm.widgets import (DNS_COLORS, GenJob, GPTJob, Job, TabView, View, card, cdisp, hexdump,  # noqa: E402
                         put_tokens, selector, tabs, tdisp)


# ------------------------------------------------------------ home
TILES = [
    dict(id="tok", title="Tokenizer", icon="▦", accent=C["cyan"],
         desc="Teach it to read in chunks: byte-pair encoding"),
    dict(id="emb", title="Embeddings", icon="✦", accent=C["green"],
         desc="Words become points in space: word2vec"),
    dict(id="search", title="Search", icon="⌕", accent=C["blue"],
         desc="Find text by meaning + keywords: hybrid"),
    dict(id="gpt", title="Transformer", icon="⬡", accent=C["purple"],
         desc="Train a tiny GPT with hand-written backprop"),
    dict(id="brain", title="Brain view", icon="◉", accent=C["magenta"],
         desc="Watch attention while it writes"),
    dict(id="net", title="Network", icon="⇅", accent=C["orange"],
         desc="Web server, packets, DNS, sockets"),
    dict(id="char", title="Char model", icon="❖", accent=C["yellow"],
         desc="The original TinyLM (one letter at a time)"),
    dict(id="focus", title="Focus", icon="◎", accent=C["pink"],
         desc="Choose the text every model learns from"),
]
TAGLINE = "hands-on AI, ML, networking, security, systems & DevOps · running on your own hardware"


class Home(View):
    title = "home"
    animating = True

    def __init__(self, app):
        super().__init__(app)
        self.sel, self.t0 = 0, time.time()

    @property
    def paths(self):
        return learn.PATHS

    def count(self):
        return len(self.paths) + len(TILES)

    # ---------------------------------------------------- tool status (workshop row)
    def status(self, tid):
        a, f = self.app, self.app.focus
        job = a.job if a.job and not a.job.done else None
        if job and job.kind == tid:
            return "▶", C["yellow"]
        st = a.artifacts()
        ok = {"tok": st["bpe"], "emb": st["w2v"], "search": st["bpe"], "gpt": st["gpt"], "brain": st["gpt"],
              "net": bool(a.server and a.server.running), "char": data.char_model_exists(f), "focus": True}
        return ("●", C["green"]) if ok.get(tid) else ("○", C["dim"])

    # ---------------------------------------------------- drawing
    def draw(self, cv, x, y, w, h):
        t = time.time() - self.t0
        prog = learn.load_progress()
        cols = 4
        rows = math.ceil(len(self.paths) / cols)
        card_h = 6 if h >= 36 else 5
        need = rows * (card_h + 1) + 9
        big = h - need >= 9 and w >= ui.BANNER_W + 4
        reveal = min(1.0, t / 1.3)                       # the logo writes itself on when the lab opens
        phase = round((t * 0.12) % 1.0 * 24) / 24
        yy = y
        if big:
            ui.big_banner(cv, x + (w - ui.BANNER_W) // 2, yy + 1, phase, reveal=reveal, glint=t)
            yy += 8
        else:
            logo = ui.MEDIUM if h - need >= 3 else ui.SMALL
            spare = h - need - (len(logo) - 2)
            top = 1 if spare >= 1 else 0
            ui.big_banner(cv, x + (w - len(logo[0])) // 2, yy + top, phase, reveal=reveal, glint=t, rows=logo)
            yy += len(logo) + top + (1 if spare >= 2 else 0)
        n = max(0, min(len(TAGLINE), int((t - 1.0) * 60)))    # types out once the logo is written
        tx = x + (w - len(TAGLINE)) // 2
        cv.put(tx, yy, TAGLINE[:n], S(C["sub"]))
        if n < len(TAGLINE) or (t * 2) % 2 < 1:
            cv.put(tx + n, yy, "▌", S(C["magenta"]))
        yy += 2
        self.profile_strip(cv, x, yy, w, prog)
        yy += 2
        gap = 2
        cw = min(34, (w - 4 - gap * (cols - 1)) // cols)
        total = cw * cols + gap * (cols - 1)
        gx = x + (w - total) // 2
        cv.put(gx, yy, "LEARNING PATHS", S(C["text"], bold=True))
        cv.put(gx + 15, yy, "· pick one, every step runs live on this machine", S(C["dim"]))
        yy += 1
        for i, p in enumerate(self.paths):
            r, c = divmod(i, cols)
            self.card(cv, gx + c * (cw + gap), yy + r * (card_h + 1), cw, card_h, p, i == self.sel, t, prog)
        yy += rows * (card_h + 1)
        cv.put(gx, yy, "WORKSHOP", S(C["text"], bold=True))
        cv.put(gx + 9, yy, "· train and explore directly", S(C["dim"]))
        yy += 1
        cx = gx
        base = len(self.paths)
        for j, tile in enumerate(TILES):
            sel = self.sel == base + j
            mark, col = self.status(tile["id"])
            label = f" {tile['icon']} {tile['title'].replace(' model', '').replace(' view', '')} "
            if cx + len(label) + 2 > gx + total + 2:
                break
            if sel:
                cx = cv.put(cx, yy, label, S(C["panel"], tile["accent"], bold=True))
            else:
                cx = cv.put(cx, yy, label, S(C["sub"], C["bar"]))
            cx = cv.put(cx, yy, mark + " ", S(col, C["bar"] if not sel else tile["accent"])) + 1
        job = self.app.job
        if job and not job.done and yy + 2 < y + h:
            cv.segs(gx, yy + 2, [(f"{ui.spinner()} {job.label} training in the background ", S(C["yellow"])),
                                 (f"{job.progress * 100:.1f}%", S(C["text"], bold=True))])

    def profile_strip(self, cv, x, y, w, prog):
        lvl, frac, to_next = learn.level_of(prog["xp"])
        st = learn.streak(prog["days"])
        d = sum(p.counts(prog)[0] for p in self.paths)
        tot = sum(p.counts(prog)[1] for p in self.paths) or 1
        parts = [(f" LEVEL {lvl} ", S(C["panel"], C["pink"], bold=True)), (" ", S()),
                 (f"{prog['xp']:,} XP ", S(C["text"], bold=True))]
        width = sum(len(a) for a, _ in parts) + 14 + 60
        sx = x + max(0, (w - width) // 2)
        cx = cv.segs(sx, y, parts)
        hbar(cv, cx, y, 12, frac, [C["purple"], C["pink"]])
        cv.segs(cx + 13, y, [(f" {to_next} to next", S(C["dim"])), ("   ♦ streak ", S(C["sub"])),
                             (f"{st} day{'s' if st != 1 else ''}", S(C["orange"], bold=True)),
                             ("   ★ ", S(C["yellow"])), (f"{len(prog['badges'])}/{len(learn.BADGES)} badges", S(C["text"])),
                             ("   ◆ ", S(C["cyan"])), (f"{d}/{tot} steps", S(C["text"])),
                             ("   p", S(C["pink"], bold=True)), (" profile", S(C["dim"]))])

    def card(self, cv, x, y, w, h, p, sel, t, prog):
        acc = p.accent
        done, total = p.counts(prog)
        frac = done / max(1, total)
        if sel:
            pulse = round(0.65 + 0.35 * math.sin(t * 4), 1)
            box(cv, x, y, w, h, ui.lerp(ui.dimmed(acc, 0.5), acc, pulse), None, kind=ui.HEAVY, bg=C["sel"])
        else:
            box(cv, x, y, w, h, C["faint"], None, kind=ui.ROUND)
        bg = C["sel"] if sel else None
        cv.put(x + 2, y + 1, p.icon, S(acc, bg, bold=True))
        cv.clip(x + 4, y + 1, p.title, S(C["text"] if sel else C["sub"], bg, bold=True), w - 7)
        if frac >= 1:
            cv.put(x + w - 4, y + 1, "✓", S(C["green"], bg, bold=True))
        for j, ln in enumerate(ui.wrap(p.tagline, w - 4)[: h - 4]):
            cv.put(x + 2, y + 2 + j, ln, S(C["sub"] if sel else C["dim"], bg))
        hbar(cv, x + 2, y + h - 2, w - 12, frac, [ui.dimmed(acc, 0.6), acc], bg=bg)
        cv.put(x + w - 9, y + h - 2, f"{done}/{total}".rjust(7), S(C["sub"], bg))

    # ---------------------------------------------------- keys
    def key(self, k):
        cols, P, n = 4, len(self.paths), self.count()
        in_paths = self.sel < P
        if k in ("right", "l"):
            self.sel = (self.sel + 1) % n
        elif k in ("left", "h"):
            self.sel = (self.sel - 1) % n
        elif k in ("down", "j"):
            if in_paths:
                self.sel = self.sel + cols if self.sel + cols < P else P + min(self.sel % cols * 2, len(TILES) - 1)
            else:
                self.sel = 0
        elif k in ("up", "k"):
            if in_paths:
                self.sel = self.sel - cols if self.sel >= cols else P + (self.sel % cols)
            else:
                last_row = (math.ceil(P / cols) - 1) * cols
                self.sel = min(P - 1, last_row + (self.sel - P) // 2)
        elif k in [str(i) for i in range(1, min(10, P + 1))]:
            self.sel = int(k) - 1
            self.open()
        elif k == "w":
            self.sel = P
        elif k == "p":
            self.app.push(ProfileView(self.app))
        elif k == "f":
            self.app.push(FocusView(self.app))
        elif k == "enter":
            self.open()
        elif k in ("q", "esc"):
            self.app.pop()

    def open(self):
        P = len(self.paths)
        if self.sel < P:
            self.app.push(learn.PathView(self.app, self.paths[self.sel]))
            return
        tid = TILES[self.sel - P]["id"]
        a = self.app
        if tid == "char":
            a.run_external([sys.executable, os.path.join(data.ROOT, "tinylm.py")])
            return
        cls = dict(tok=TokenizerView, emb=EmbedView, search=SearchView, gpt=GPTView,
                   brain=BrainView, net=NetView, focus=FocusView)[tid]
        a.push(cls(a))

    def hints(self):
        return [("←↑↓→", "move"), ("enter", "open"), ("1-9", "paths"), ("w", "workshop"), ("p", "profile"),
                ("f", "focus"), ("q", "quit")]


# ------------------------------------------------------------ profile
class ProfileView(View):
    title = "profile"
    animating = True

    def draw(self, cv, x, y, w, h):
        prog = learn.load_progress()
        lvl, frac, to_next = learn.level_of(prog["xp"])
        cw = min(110, w - 4)
        cx = x + (w - cw) // 2
        t = time.time()
        ix, iy, iw, ih = panel(cv, cx, y, cw, h, "Your lab profile", C["pink"], True, right="s: export share card")
        grad_text(cv, ix, iy, f"LEVEL {lvl}", ui.NEON + [C["pink"]], round(t * 0.1 % 1, 1))
        cv.put(ix + 10, iy, f"{prog['xp']:,} XP", S(C["text"], bold=True))
        hbar(cv, ix + 22, iy, 30, frac, [C["purple"], C["pink"]])
        cv.put(ix + 54, iy, f"{to_next} XP to level {lvl + 1}", S(C["dim"]))
        st = learn.streak(prog["days"])
        cv.segs(ix, iy + 2, [("streak ", S(C["sub"])), (f"{st} day{'s' if st != 1 else ''}", S(C["orange"], bold=True)),
                             ("   days active ", S(C["sub"])), (str(len(prog["days"])), S(C["text"], bold=True)),
                             ("   experiments run ", S(C["sub"])), (str(prog["runs"]), S(C["cyan"], bold=True))])
        days = set(prog["days"])
        today = datetime.date.today()
        cv.put(ix, iy + 3, "last 8 weeks ", S(C["dim"]))
        for k in range(56):
            d = today - datetime.timedelta(days=55 - k)
            on = d.isoformat() in days
            cv.put(ix + 13 + k, iy + 3, "■" if on else "·", S(C["green"] if on else C["faint"]))
        yy = iy + 5
        cv.put(ix, yy, "PATHS", S(C["text"], bold=True))
        for i, p in enumerate(learn.PATHS):
            d, tot = p.counts(prog)
            cv.put(ix, yy + 1 + i, f"{p.icon} {p.title:<24}", S(p.accent, bold=True))
            hbar(cv, ix + 27, yy + 1 + i, max(10, iw - 40), d / max(1, tot), [ui.dimmed(p.accent, 0.6), p.accent])
            cv.put(ix + iw - 11, yy + 1 + i, f"{d:>3}/{tot:<3}" + (" ✓" if d >= tot else ""), S(C["sub"]))
        yy += len(learn.PATHS) + 2
        cv.put(ix, yy, "BADGES", S(C["text"], bold=True))
        colw = (iw) // 3
        for i, (bid, (name, desc)) in enumerate(learn.BADGES.items()):
            r, c = divmod(i, 3)
            if yy + 1 + r >= iy + ih:
                break
            got = bid in prog["badges"]
            cv.put(ix + c * colw, yy + 1 + r, "★ " if got else "☆ ", S(C["yellow"] if got else C["faint"]))
            cv.clip(ix + c * colw + 2, yy + 1 + r, name if got else f"{name}: {desc}",
                    S(C["text"] if got else C["faint"], bold=got), colw - 3)

    def key(self, k):
        if k == "s":
            p = self.app.export_share()
            self.app.toast(f"share card saved to {os.path.relpath(p, data.ROOT)}", C["pink"])
        else:
            super().key(k)

    def hints(self):
        return [("s", "export share card"), ("esc", "back")]


# ------------------------------------------------------------ focus picker
class FocusView(View):
    title = "focus"

    def __init__(self, app):
        super().__init__(app)
        self.names = list(data.focuses())
        self.sel = self.names.index(app.focus) if app.focus in self.names else 0

    def draw(self, cv, x, y, w, h):
        pw = min(96, w - 4)
        px = x + (w - pw) // 2
        ix, iy, iw, ih = panel(cv, px, y + 1, pw, min(h - 2, len(self.names) + 8), "Choose a focus", C["pink"], True)
        cv.put(ix, iy, "Every model in the lab learns from this text. Each focus keeps its own models.",
               S(C["sub"]))
        cv.segs(ix, iy + 2, [("  focus           ", S(C["dim"])), ("tok  vec  gpt  char   ", S(C["dim"])),
                              ("about", S(C["dim"]))])
        fs = data.focuses()
        for i, n in enumerate(self.names):
            yy = iy + 3 + i
            sel = i == self.sel
            bg = C["sel"] if sel else None
            if sel:
                cv.put(ix, yy, " " * iw, S(None, bg))
            mark = "▶ " if sel else "  "
            cv.put(ix, yy, mark + f"{n:<16}", S(C["pink"] if sel else C["text"], bg, bold=sel))
            ex = [data.exists("bpe", n, "json"), data.exists("w2v", n, "npz"), data.exists("gpt", n, "npz"),
                  data.char_model_exists(n)]
            cx = ix + 18
            for e in ex:
                cx = cv.put(cx, yy, ("●" if e else "○") + "    ", S(C["green"] if e else C["faint"], bg))
            cv.clip(cx + 2, yy, fs[n]["title"], S(C["sub"], bg), iw - (cx - ix) - 2)
        cv.put(ix, iy + 4 + len(self.names), "Add your own: put a .txt file in data/custom/.", S(C["dim"]))

    def key(self, k):
        if k in ("up", "k"):
            self.sel = (self.sel - 1) % len(self.names)
        elif k in ("down", "j"):
            self.sel = (self.sel + 1) % len(self.names)
        elif k == "enter":
            self.app.set_focus(self.names[self.sel])
            self.app.pop()
        else:
            super().key(k)

    def hints(self):
        return [("↑↓", "choose"), ("enter", "use it"), ("esc", "back")]


# ------------------------------------------------------------ tokenizer
class TokenizerView(TabView):
    title = "tokenizer"
    tab_names = ["Train", "Explore"]
    accent = C["cyan"]
    VOCABS = [256, 512, 768, 1024, 1536, 2048, 3072, 4096]

    def __init__(self, app):
        super().__init__(app)
        self.vi = 3
        self.inp = TextInput("", "type anything to see how it gets split into tokens…")
        self.live_t, self.live_toks = 0, []
        self.enter()

    def enter(self):
        self.tok = bpe.load(self.app.focus)
        text = data.text_for(self.app.focus)
        self.base = sorted(set(text))
        mid = text[len(text) // 3: len(text) // 3 + 2000]
        line = max(mid.split("\n"), key=len)
        self.sentence = line[:140]
        if not self.inp.value:
            self.inp.set(self.sentence[:80])
        if self.tok and self.tab == 0 and not self.job():
            self.tab = 1

    def job(self):
        j = self.app.job
        return j if j and j.kind == "tok" and not j.done else None

    def shown(self):
        j = self.app.job
        return j if j and j.kind == "tok" and j.state else None

    def start(self):
        focus, vocab, base = self.app.focus, self.VOCABS[self.vi], self.base

        def done(st):
            bpe.save(focus, st["bpe"])
            self.app.toast(f"tokenizer saved · {st['vocab']} tokens · {st['ratio']:.2f} chars/token", C["green"])
            self.tok = st["bpe"]

        def stopped(st):
            if st.get("merges"):
                m = list(st["merges"])
                b = bpe.BPE(base + [a + c for a, c in m], m)
                bpe.save(focus, b)
                self.tok = b
                self.app.toast(f"stopped early · saved {len(m)} merges", C["yellow"])

        gen = bpe.train(data.text_for(focus), vocab)
        job = GenJob(self.app, "tok", "tokenizer", gen, done, stopped,
                     progress=lambda s: (s.get("vocab", 0) - len(base)) / max(1, vocab - len(base)))
        if self.app.start_job(job):
            self.tab = 0

    def update(self):
        j = self.job()
        if j and j.state and time.time() - self.live_t > 0.3:
            self.live_t = time.time()
            m = list(j.state.get("merges", []))
            b = bpe.BPE(self.base + [a + c for a, c in m], m)
            self.live_toks = [b.vocab[i] for i in b.encode(self.sentence)]

    def draw(self, cv, x, y, w, h):
        tabs(cv, x + 2, y, self.tab_names, self.tab, self.accent)
        if self.tab == 0:
            self.draw_train(cv, x, y + 2, w, h - 2)
        else:
            self.draw_explore(cv, x, y + 2, w, h - 2)

    def draw_train(self, cv, x, y, w, h):
        j = self.shown()
        st = j.state if j else None
        if not st:
            lines = [
                "Computers read numbers, not letters. A tokenizer decides which pieces of text",
                "get their own number. Byte-pair encoding (BPE) learns those pieces from your text:",
                "",
                [("  1. ", S(C["cyan"])), ("start with single characters", S(C["text"]))],
                [("  2. ", S(C["cyan"])), ("count every neighbouring pair (", S(C["text"])),
                 ("t", S(C["yellow"])), ("+", S(C["dim"])), ("h", S(C["yellow"])), (")", S(C["text"]))],
                [("  3. ", S(C["cyan"])), ("merge the most common pair into a new token (", S(C["text"])),
                 ("th", S(C["yellow"])), (")", S(C["text"]))],
                [("  4. ", S(C["cyan"])), ("repeat until the vocabulary is full", S(C["text"]))],
                "",
                [("L", S(C["pink"], bold=True)), ("  walk through it step by step in the journey (chapter 1)",
                                                  S(C["sub"]))],
                "",
                selector("vocabulary size", self.VOCABS[self.vi], C["cyan"]) +
                [("   ←→ change · ", S(C["dim"])), ("enter", S(C["cyan"], bold=True)),
                 (" start training", S(C["dim"]))],
            ]
            if self.tok:
                lines.insert(0, [("✓ trained: ", S(C["green"], bold=True)),
                                 (f"{len(self.tok)} tokens. Enter retrains it.", S(C["text"]))])
                lines.insert(1, "")
            cw = min(92, w - 4)
            card(cv, x + (w - cw) // 2, y + 1, cw, lines, C["cyan"], f"Train the tokenizer · focus: {self.app.focus}")
            return
        lw = max(40, int(w * 0.44))
        ix, iy, iw, ih = panel(cv, x + 1, y, lw, h - 6, "Merges · newest first", C["cyan"], True,
                               right=f"{len(st['merges']):,} so far")
        for i, (n, a, b, cnt) in enumerate(reversed(st["recent"])):
            if i >= ih:
                break
            yy = iy + i
            fresh = i == 0
            cx = cv.put(ix, yy, f"#{n:<5}", S(C["yellow"] if fresh else C["dim"]))
            cx = cv.put(cx, yy, cdisp(a), S(C["text"], ui.CHIP_COLORS[0], bold=True))
            cx = cv.put(cx + 1, yy, "+", S(C["dim"]))
            cx = cv.put(cx + 1, yy, cdisp(b), S(C["text"], ui.CHIP_COLORS[1], bold=True))
            cx = cv.put(cx + 1, yy, "→", S(C["cyan"]))
            cx = cv.put(cx + 1, yy, cdisp(a + b), S(C["panel"], C["cyan"] if fresh else C["green"], bold=True))
            cv.put(cx + 1, yy, f"×{cnt:,}", S(C["dim"]))
        rx, rw = x + lw + 2, w - lw - 3
        ix, iy, iw, ih = panel(cv, rx, y, rw, 8, "Progress" + ("  ✓ done" if j.done else ""),
                               C["green"] if j.done else C["cyan"], j.done)
        frac = (st["vocab"] - len(self.base)) / max(1, st["target"] - len(self.base))
        cv.segs(ix, iy, [("vocabulary  ", S(C["sub"])), (f"{st['vocab']:,}", S(C["text"], bold=True)),
                         (f" / {st['target']:,}", S(C["dim"]))])
        hbar(cv, ix, iy + 1, iw, frac, ui.NEON)
        cv.segs(ix, iy + 3, [("compression ", S(C["sub"])), (f"{st['ratio']:.2f}", S(C["green"], bold=True)),
                             (" characters per token", S(C["sub"]))])
        cv.segs(ix, iy + 4, [("text        ", S(C["sub"])), (f"{st['chars']:,} chars → {st['tokens']:,} tokens",
                                                               S(C["text"]))])
        rate = len(st["merges"]) / max(0.01, st["elapsed"])
        cv.segs(ix, iy + 5, [("speed       ", S(C["sub"])), (f"{rate:,.0f} merges/s", S(C["text"])),
                             (f"   {ui.fmt_time(st['elapsed'])}", S(C["dim"]))])
        ix, iy, iw, ih = panel(cv, rx, y + 8, rw, h - 14, "Characters per token", C["cyan"], False)
        line_chart(cv, ix, iy, iw, ih, [([r for _, r in st["history"]], C["green"])])
        ix, iy, iw, ih = panel(cv, x + 1, y + h - 6, w - 2, 6, "Live: the same sentence, split with the merges so far",
                               C["magenta"], False)
        put_tokens(cv, ix, iy, iw, self.live_toks, 3)
        cv.put(ix, iy + 3, f"{len(self.sentence)} characters → {len(self.live_toks)} tokens", S(C["dim"]))

    def draw_explore(self, cv, x, y, w, h):
        if not self.tok:
            card(cv, x + 4, y + 1, min(80, w - 8), ["No tokenizer for this focus yet.",
                 [("Press ", S(C["sub"])), ("tab", S(C["cyan"], bold=True)), (" and train one first.", S(C["sub"]))]],
                 C["cyan"], "Explore")
            return
        self.inp.draw(cv, x + 2, y, w - 4, True, C["cyan"], "text ›")
        lw = w - 38 if w >= 110 else w - 2
        ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, h - 2, "How the model sees it", C["cyan"], True)
        ids = self.tok.encode(self.inp.value)
        toks = [self.tok.vocab[i] for i in ids]
        used = put_tokens(cv, ix, iy, iw, toks, max(1, ih - 8))
        yy = iy + used + 1
        nch = len(self.inp.value)
        cv.segs(ix, yy, [(f"{nch}", S(C["text"], bold=True)), (" characters → ", S(C["sub"])),
                         (f"{len(ids)}", S(C["green"], bold=True)), (" tokens  ·  ", S(C["sub"])),
                         (f"{nch / max(1, len(ids)):.2f}", S(C["yellow"], bold=True)),
                         (" chars per token", S(C["sub"]))])
        yy += 2
        cv.put(ix, yy, "token ids (what the network actually receives):", S(C["dim"]))
        idline = " ".join(str(i) for i in ids)
        for k, ln in enumerate(ui.wrap(idline, iw)[: max(0, ih - (yy - iy) - 2)]):
            cv.put(ix, yy + 1 + k, ln, S(C["cyan"]))
        if w >= 110:
            rx = x + lw + 2
            ix, iy, iw, ih = panel(cv, rx, y + 2, w - lw - 3, h - 2, "Vocabulary", C["cyan"], False,
                                   right=f"{len(self.tok)}")
            cv.put(ix, iy, "first merges learned:", S(C["dim"]))
            for k, (a, b) in enumerate(self.tok.merges[:6]):
                cv.segs(ix, iy + 1 + k, [(f"{k + 1:>3}. ", S(C["dim"])), (cdisp(a + b), S(C["green"], bold=True))])
            longest = sorted(self.tok.vocab, key=len, reverse=True)[: max(0, ih - 10)]
            cv.put(ix, iy + 8, "longest tokens:", S(C["dim"]))
            for k, t in enumerate(longest):
                cv.clip(ix, iy + 9 + k, cdisp(t), S(C["yellow"]), iw)

    def key(self, k):
        if super().key(k):
            return
        if self.tab == 0:
            if k == "left":
                self.vi = max(0, self.vi - 1)
            elif k == "right":
                self.vi = min(len(self.VOCABS) - 1, self.vi + 1)
            elif k == "enter" and not self.job():
                self.start()
            elif k == "L":
                self.app.open_chapter(0)
            elif k == "s" and self.job():
                self.app.job.stop()
            elif k in ("esc", "q"):
                self.app.pop()
        else:
            if self.inp.key(k) == "cancel":
                self.app.pop()

    def hints(self):
        if self.tab == 0:
            return ([("s", "stop & save")] if self.job() else [("←→", "vocab size"), ("enter", "train"),
                                                                ("L", "learn")]) + \
                [("tab", "explore"), ("esc", "back")]
        return [("type", "any text"), ("tab", "train"), ("esc", "back")]


# ------------------------------------------------------------ embeddings
class EmbedView(TabView):
    title = "embeddings"
    tab_names = ["Train", "Explore", "Map"]
    accent = C["green"]
    DIMS = [32, 48, 64, 96]
    STEPS = [5000, 10000, 20000, 40000]

    def __init__(self, app):
        super().__init__(app)
        self.di, self.si = 2, 2
        self.inp = TextInput("dog", "a word, or an analogy like  king - man + woman")
        self.map_sel = 0
        self.mapdata = None
        self.enter()

    def enter(self):
        f = self.app.focus
        self.tok = bpe.load(f)
        self.m = w2v.load(f)
        self.mapdata = None
        if self.m and self.tab == 0 and not self.job():
            self.tab = 1

    def job(self):
        j = self.app.job
        return j if j and j.kind == "emb" and not j.done else None

    def start(self):
        if not self.tok:
            self.app.toast("train the tokenizer first", C["red"])
            return
        f = self.app.focus

        def done(st):
            self.app.toast(f"embeddings saved · loss {st['loss']:.3f}", C["green"])
            self.enter()

        steps = self.STEPS[self.si]
        gen = w2v.trainer(f, self.DIMS[self.di], steps)
        job = GenJob(self.app, "emb", "embeddings", gen, done, lambda s: self.app.toast(
            "stopped · embeddings saved", C["yellow"]), progress=lambda s: s.get("step", 0) / steps)
        self.app.start_job(job)

    def on_tab(self):
        if self.tab == 2 and self.m is not None and self.mapdata is None:
            ids = w2v.word_tokens(self.m, self.tok, 70, 8)
            if len(ids) >= 3:
                P = w2v.pca2(self.m.norm[ids])
                self.mapdata = (ids, P)

    def draw(self, cv, x, y, w, h):
        tabs(cv, x + 2, y, self.tab_names, self.tab, self.accent)
        [self.draw_train, self.draw_explore, self.draw_map][self.tab](cv, x, y + 2, w, h - 2)

    def draw_train(self, cv, x, y, w, h):
        j = self.job()
        st = j.state if j else None
        if not st:
            lines = [
                "A token's meaning is the company it keeps. word2vec gives every token a list of",
                "numbers (a vector), then nudges them so tokens that appear near each other point",
                "the same way, and random pairs point apart. Watch the neighbours sort themselves out.",
                "",
                selector("dimensions", self.DIMS[self.di], C["green"]) +
                [("   (64 matches the transformer)", S(C["dim"]))],
                selector("steps     ", f"{self.STEPS[self.si]:,}", C["green"]),
                "",
                [("←→ dimensions · ↑↓ steps · ", S(C["dim"])), ("enter", S(C["green"], bold=True)),
                 (" start", S(C["dim"]))],
                "",
                [("L", S(C["pink"], bold=True)), ("  walk through it step by step in the journey (chapter 2)",
                                                  S(C["sub"]))],
            ]
            if not self.tok:
                lines = ["This needs a tokenizer for this focus. Train one in the Tokenizer tile first."]
            elif self.m:
                lines.insert(0, [("✓ trained ", S(C["green"], bold=True)),
                                 (f"{self.m.dim}-d vectors. Enter trains again.", S(C["text"]))])
                lines.insert(1, "")
            cw = min(92, w - 4)
            card(cv, x + (w - cw) // 2, y + 1, cw, lines, C["green"], f"Train embeddings · focus: {self.app.focus}")
            return
        lw = max(44, int(w * 0.42))
        ix, iy, iw, ih = panel(cv, x + 1, y, lw, h, "Training", C["green"], True)
        cv.segs(ix, iy, [("step ", S(C["sub"])), (f"{st['step']:,}", S(C["text"], bold=True)),
                         (f" / {st['steps']:,}", S(C["dim"]))])
        hbar(cv, ix, iy + 1, iw, st["step"] / st["steps"], ui.AURORA)
        rate = st["step"] / max(0.01, st["elapsed"])
        cv.segs(ix, iy + 2, [("loss ", S(C["sub"])), (f"{st['loss']:.3f}", S(C["green"], bold=True)),
                             (f"   {rate:,.0f} steps/s   lr {st['lr']:.4f}", S(C["dim"]))])
        line_chart(cv, ix, iy + 4, iw, max(3, ih - 7), [(st["losses"], C["green"])])
        cv.put(ix, iy + ih - 2, "loss: how badly it tells real neighbours", S(C["dim"]))
        cv.put(ix, iy + ih - 1, "from random tokens (lower = better)", S(C["dim"]))
        rx, rw = x + lw + 2, w - lw - 3
        pw, ph = (rw - 1) // 2, (h - 1) // 2
        tok = st["tok"]
        for i, pid in enumerate(st["probes"][:4]):
            r, c = divmod(i, 2)
            px, py = rx + c * (pw + 1), y + r * (ph + 1)
            ix, iy, iw, ih = panel(cv, px, py, pw, ph, f"closest to {tok.vocab[pid]!r}", C["green"], False)
            for k, (nid, sim) in enumerate(st["neigh"].get(pid, [])[:ih]):
                cv.clip(ix, iy + k, f"{tok.vocab[nid]!r:<14}", S(C["text"]), 14)
                hbar(cv, ix + 15, iy + k, max(4, iw - 21), max(0, sim), ui.AURORA)
                cv.put(ix + iw - 5, iy + k, f"{sim:5.2f}", S(C["dim"]))

    def draw_explore(self, cv, x, y, w, h):
        if not self.m:
            card(cv, x + 4, y + 1, min(80, w - 8), ["No embeddings yet for this focus. Train them in the Train tab."],
                 C["green"], "Explore")
            return
        self.inp.draw(cv, x + 2, y, w - 4, True, C["green"], "word ›")
        terms = w2v.parse_expr(self.inp.value)
        if not terms:
            return
        vec, used, labels = np.zeros(self.m.dim), [], []
        for sign, word in terms:
            v, ids, desc = w2v.lookup(self.m, self.tok, word)
            if v is None:
                continue
            vec = vec + sign * v / max(np.linalg.norm(v), 1e-8)
            used += ids
            labels.append(("+ " if sign > 0 else "− ") + (desc or word))
        ix, iy, iw, ih = panel(cv, x + 1, y + 2, w - 2, 5, "What it looks like inside the model", C["green"], True,
                               right=f"{self.m.dim} numbers")
        cv.clip(ix, iy, " ".join(labels).lstrip("+ "), S(C["yellow"], bold=True), iw)
        nv = vec / max(np.linalg.norm(vec), 1e-8)
        reps = max(1, iw // self.m.dim)
        vals = np.repeat(nv, reps)[:iw]
        ui.heat_strip(cv, ix, iy + 1, list(vals), -np.abs(nv).max(), np.abs(nv).max())
        ui.heat_strip(cv, ix, iy + 2, list(vals), -np.abs(nv).max(), np.abs(nv).max(), "▀")
        ix, iy, iw, ih = panel(cv, x + 1, y + 7, w - 2, h - 7,
                               "Nearest tokens" + ("  (analogy)" if len(terms) > 1 else ""), C["green"], False)
        res = self.m.nearest(vec, ih, exclude=used)
        for k, (i, sim) in enumerate(res):
            yy = iy + k
            cv.clip(ix, yy, f"{k + 1:>2}. {self.tok.vocab[i]!r}", S(C["text"] if k else C["green"], bold=k == 0), 18)
            hbar(cv, ix + 19, yy, 24, max(0, sim), ui.AURORA)
            cv.put(ix + 44, yy, f"{sim:.3f}", S(C["sub"]))
            v = self.m.norm[i]
            n = min(self.m.dim, iw - 52)
            if n > 8:
                ui.heat_strip(cv, ix + 51, yy, list(v[:n]), -np.abs(v).max(), np.abs(v).max())

    def draw_map(self, cv, x, y, w, h):
        if not self.m or not self.mapdata:
            card(cv, x + 4, y + 1, min(80, w - 8), ["Train embeddings first, then come back to see the map."],
                 C["green"], "Map")
            return
        ids, P = self.mapdata
        mw = w - 34 if w >= 100 else w - 2
        ix, iy, iw, ih = panel(cv, x + 1, y, mw, h, f"Word map · {self.m.dim} dimensions squashed to 2 (PCA)", C["green"], True)
        lo, hi = P.min(0), P.max(0)
        span = np.maximum(hi - lo, 1e-6)
        br = ui.Braille(iw, ih)
        pts = []
        sel = self.map_sel % len(ids)
        neigh = [n for n, _ in self.m.nearest(self.m.Win[ids[sel]], 6, exclude=[ids[sel]])]
        for k, (i, (a, b)) in enumerate(zip(ids, P)):
            px = int((a - lo[0]) / span[0] * (iw * 2 - 3)) + 1
            py = int((1 - (b - lo[1]) / span[1]) * (ih * 4 - 3)) + 1
            pts.append((px, py))
        sp = pts[sel]
        for k, i in enumerate(ids):
            if i in neigh:
                br.line(sp[0], sp[1], pts[k][0], pts[k][1], C["faint"])
        for k, (px, py) in enumerate(pts):
            col = C["yellow"] if k == sel else (C["green"] if ids[k] in neigh else C["cyan"])
            br.dot(px, py, col)
            br.dot(px + 1, py, col)
        br.blit(cv, ix, iy)
        order = [sel] + [k for k in range(len(ids)) if ids[k] in neigh] + list(range(len(ids)))
        done = set()
        for k in order:
            if k in done:
                continue
            done.add(k)
            px, py = pts[k]
            cx, cy = ix + px // 2 + 1, iy + py // 4
            lab = self.tok.vocab[ids[k]].strip()
            if cx + len(lab) >= ix + iw:
                cx = ix + px // 2 - len(lab) - 1
            free = all(cv.ch[cy][cx + j] in (" ",) for j in range(len(lab)) if 0 <= cx + j < cv.w) if 0 <= cy < cv.h else False
            if free or k == sel:
                col = C["yellow"] if k == sel else (C["green"] if ids[k] in neigh else C["sub"])
                cv.put(cx, cy, lab, S(col, bold=k == sel))
        if w >= 100:
            rx = x + mw + 2
            ix, iy, iw, ih = panel(cv, rx, y, w - mw - 3, h, "Selected", C["yellow"], False)
            cv.put(ix, iy, repr(self.tok.vocab[ids[sel]]), S(C["yellow"], bold=True))
            cv.put(ix, iy + 2, "nearest in the full space:", S(C["dim"]))
            for k, (n, sim) in enumerate(self.m.nearest(self.m.Win[ids[sel]], 8, exclude=[ids[sel]])):
                cv.clip(ix, iy + 3 + k, f"{self.tok.vocab[n]!r:<14}", S(C["green"]), 14)
                cv.put(ix + 15, iy + 3 + k, f"{sim:.2f}", S(C["dim"]))
            note = ui.wrap(f"Lines join it to its nearest neighbours. Squashing {self.m.dim} dimensions to 2 loses detail, "
                           "so some neighbours look far apart here.", iw)
            for k, ln in enumerate(note):
                if iy + 13 + k < y + h - 1:
                    cv.put(ix, iy + 13 + k, ln, S(C["dim"]))

    def key(self, k):
        if super().key(k):
            return
        if self.tab == 0:
            if k == "left":
                self.di = max(0, self.di - 1)
            elif k == "right":
                self.di = min(len(self.DIMS) - 1, self.di + 1)
            elif k == "up":
                self.si = min(len(self.STEPS) - 1, self.si + 1)
            elif k == "down":
                self.si = max(0, self.si - 1)
            elif k == "enter" and not self.job():
                self.start()
            elif k == "L":
                self.app.open_chapter(1)
            elif k == "s" and self.job():
                self.app.job.stop()
            elif k in ("esc", "q"):
                self.app.pop()
        elif self.tab == 1:
            if self.inp.key(k) == "cancel":
                self.app.pop()
        else:
            if k in ("right", "down", "l", "j"):
                self.map_sel += 1
            elif k in ("left", "up", "h", "k"):
                self.map_sel -= 1
            elif k in ("esc", "q"):
                self.app.pop()

    def hints(self):
        if self.tab == 0:
            return ([("s", "stop & save")] if self.job() else [("←→", "dims"), ("↑↓", "steps"), ("enter", "train")]) + \
                [("tab", "next tab"), ("esc", "back")]
        if self.tab == 1:
            return [("type", "a word or  a - b + c"), ("tab", "map"), ("esc", "back")]
        return [("←→", "pick a word"), ("tab", "next tab"), ("esc", "back")]


# ------------------------------------------------------------ search
class SearchView(View):
    title = "search"
    MODES = ["hybrid", "vector", "keyword"]

    def __init__(self, app):
        super().__init__(app)
        self.inp = TextInput("a little dog at the park", "search by meaning…")
        self.mode, self.results, self.ms, self.kwmax = 0, [], 0.0, 1.0
        self.last_q = None
        self.enter()

    def enter(self):
        f = self.app.focus
        if f not in self.app.index and not (self.app.job and not self.app.job.done and self.app.job.kind == "index"):
            tok, m = bpe.load(f), w2v.load(f)
            idx = search.Index()
            docs, src = search.sources(f)
            self.src = src

            def done(st):
                self.app.index[f] = (idx, src)
                self.last_q = None
            job = GenJob(self.app, "index", "search index", idx.build(docs, tok, m), done,
                         progress=lambda s: s.get("done", 0) / max(1, s.get("total", 1)))
            self.app.start_job(job)

    def update(self):
        f = self.app.focus
        if f in self.app.index:
            q = (self.inp.value, self.mode)
            if q != self.last_q and self.inp.value.strip():
                self.last_q = q
                idx, _ = self.app.index[f]
                self.results, self.ms, self.kwmax = idx.query(self.inp.value, self.MODES[self.mode], 8)

    def draw(self, cv, x, y, w, h):
        f = self.app.focus
        self.inp.draw(cv, x + 2, y, w - 30, True, C["blue"], "search ›")
        mx = x + w - 26
        for i, m in enumerate(self.MODES):
            on = i == self.mode
            mx = cv.put(mx, y, f" {m} ", S(C["panel"] if on else C["sub"], C["blue"] if on else C["bar"], bold=on)) + 1
        side = 36 if w >= 120 else 0
        lw = w - side - (3 if side else 2)
        if f not in self.app.index:
            j = self.app.job
            ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, 7, "Building the index", C["blue"], True)
            if j and j.kind == "index" and j.state:
                st = j.state
                cv.put(ix, iy, f"{ui.spinner()} {st['stage']}: {st.get('done', 0):,} / {st.get('total', 0):,}",
                       S(C["text"]))
                hbar(cv, ix, iy + 2, iw, j.progress, [C["blue"], C["cyan"]])
            else:
                cv.put(ix, iy, "waiting for another job to finish…", S(C["dim"]))
        else:
            idx, src = self.app.index[f]
            info = (f"{len(idx.chunks):,} chunks from {'data/notes' if src == 'notes' else 'the ' + src + ' text'}"
                    f" · vectors {'on' if idx.vecs is not None else 'off (train embeddings)'}"
                    f" · {self.ms:.1f} ms")
            ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, h - 2, "Results", C["blue"], True, right=info)
            words = set(search.WORD.findall(self.inp.value.lower()))
            yy = iy
            for r_i, r in enumerate(self.results):
                if yy + 3 > iy + ih:
                    break
                name, ci = r["where"]
                cv.segs(ix, yy, [(f"#{r_i + 1} ", S(C["blue"], bold=True)), (f"{name}", S(C["text"], bold=True)),
                                 (f" · chunk {ci}", S(C["dim"]))])
                bx = ix + 34
                cv.put(bx, yy, "vec", S(C["dim"]))
                hbar(cv, bx + 4, yy, 10, max(0, r["vec"]), [C["cyan"], C["blue"]])
                cv.put(bx + 15, yy, f"{r['vec']:.2f}", S(C["cyan"]))
                cv.put(bx + 21, yy, "kw", S(C["dim"]))
                hbar(cv, bx + 24, yy, 10, r["kw"] / max(1e-6, self.kwmax), [C["purple"], C["magenta"]])
                cv.put(bx + 35, yy, f"{r['kw']:.1f}", S(C["magenta"]))
                if bx + 41 < ix + iw:
                    rk = f"ranks v#{r['rank_vec']}" + (f" k#{r['rank_kw']}" if r["rank_kw"] else "")
                    cv.clip(bx + 41, yy, rk, S(C["dim"]), ix + iw - bx - 41)
                text = r["text"]
                for li, ln in enumerate(ui.wrap(text, iw - 2)[:2]):
                    cx = ix + 2
                    for tokn in ln.split(" "):
                        hit = search.WORD.sub("", tokn.lower()) == "" and any(
                            wd in words for wd in search.WORD.findall(tokn.lower()))
                        cx = cv.put(cx, yy + 1 + li, tokn, S(C["yellow"] if hit else C["sub"], bold=hit)) + 1
                yy += 4
        if side:
            ix, iy, iw, ih = panel(cv, x + w - side - 1, y + 2, side, h - 2, "How hybrid search works", C["blue"], False)
            steps = [("1 chunk", "split notes into ~80-word pieces that overlap a little"),
                     ("2 vectors", "each chunk becomes the weighted average of its word vectors"),
                     ("3 keywords", "BM25 scores exact word matches, rare words count more"),
                     ("4 fuse", "Reciprocal Rank Fusion: 1/(60+rank) from each list, added up")]
            yy = iy
            for head, body in steps:
                cv.put(ix, yy, head, S(C["blue"], bold=True))
                for ln in ui.wrap(body, iw):
                    yy += 1
                    cv.put(ix, yy, ln, S(C["sub"]))
                yy += 2
            for ln in ui.wrap("Vector search finds 'puppy' when you type 'dog'. Keyword search nails exact names. "
                              "Hybrid gets both. Put your own .md files in data/notes/ to search them.", iw):
                if yy < iy + ih:
                    cv.put(ix, yy, ln, S(C["dim"]))
                yy += 1

    def key(self, k):
        if k == "tab":
            self.mode = (self.mode + 1) % 3
        elif self.inp.key(k) == "cancel":
            self.app.pop()

    def hints(self):
        return [("type", "query"), ("tab", "mode: " + self.MODES[self.mode]), ("esc", "back")]


# ------------------------------------------------------------ transformer
class GPTView(TabView):
    title = "transformer"
    tab_names = ["Train", "Race", "Check"]
    accent = C["purple"]
    PRESETS = ["tiny", "small", "medium"]
    STEPS = [500, 1000, 2000, 4000, 8000, 16000]

    def __init__(self, app):
        super().__init__(app)
        self.pi, self.si, self.init_embed = 1, 3, False
        self.race, self.check = None, None
        self.enter()

    def enter(self):
        self.tok = bpe.load(self.app.focus)
        self.trained = gpt.load(self.app.focus)

    def job(self):
        j = self.app.job
        return j if j and j.kind == "gpt" and not j.done else None

    def start(self, resume):
        if not self.tok:
            self.app.toast("train the tokenizer first", C["red"])
            return
        try:
            job = GPTJob(self.app, self.app.focus, self.PRESETS[self.pi], self.STEPS[self.si], resume,
                         self.init_embed)
        except Exception as e:
            self.app.toast(f"could not start: {e}", C["red"])
            return
        self.app.start_job(job)

    def est_params(self):
        c = gpt.PRESETS[self.PRESETS[self.pi]]
        d, L, T = c["d"], c["L"], c["T"]
        V = len(self.tok) if self.tok else 1024
        return V * d * 2 + V + T * d + L * (12 * d * d + 13 * d) + 2 * d

    def on_tab(self):
        if self.tab == 1 and self.race is None:
            self.race = self.compute_race()
        if self.tab == 2 and self.check is None:
            self.check = gpt.gradcheck()

    def compute_race(self):
        f = self.app.focus
        out = dict(char=None, gpt=None)
        try:
            out["char"] = gpt.char_model_bpc(f)
        except Exception:
            pass
        g = gpt.load(f)
        if g and self.tok:
            p, cfg, _ = g
            tr, va, vchars = bpe.tokens(f, self.tok)
            out["gpt"] = cfg.get("best_val", 0) * len(va) / max(1, vchars) / math.log(2)
            out["gpt_sample"] = gpt.generate(p, cfg, self.tok, "", 40, 0.8, np.random.default_rng(1))
            out["params"] = gpt.n_params(p)
        if out["char"] is not None:
            import tinylm
            pc, chars, ctx, kind = tinylm.load_model(f)
            gen = tinylm.generate(pc, chars, ctx, kind, 0.8, np.random.default_rng(1), n=160, lines=3)
            out["char_sample"] = "".join(c for c, _ in gen)
            out["char_params"] = sum(v.size for v in pc.values())
        return out

    def draw(self, cv, x, y, w, h):
        tabs(cv, x + 2, y, self.tab_names, self.tab, self.accent)
        [self.draw_train, self.draw_race, self.draw_check][self.tab](cv, x, y + 2, w, h - 2)

    def draw_train(self, cv, x, y, w, h):
        j = self.job()
        if not j:
            c = gpt.PRESETS[self.PRESETS[self.pi]]
            lines = [
                "A transformer reads every token so far, and attention lets each position decide which",
                "earlier tokens matter. Everything here (attention, LayerNorm, GELU, backprop) is plain NumPy.",
                "",
                selector("size  ", self.PRESETS[self.pi], C["purple"]) +
                [(f"   {c['L']} layers · {c['H']} heads · {c['d']}-d · context {c['T']} tokens · "
                  f"~{ui.human(self.est_params())} params", S(C["dim"]))],
                selector("steps ", f"{self.STEPS[self.si]:,}", C["purple"]),
                [("[w] ", S(C["purple"], bold=True)),
                 ("start from word2vec vectors: " + ("ON" if self.init_embed else "off"),
                  S(C["green"] if self.init_embed else C["sub"]))],
                "",
                [("←→ size · ↑↓ steps · ", S(C["dim"])), ("enter", S(C["purple"], bold=True)), (" train new", S(C["dim"]))]
                + ([(" · ", S(C["dim"])), ("c", S(C["purple"], bold=True)), (" continue the saved model", S(C["dim"]))]
                   if self.trained else []),
                "",
                [("L", S(C["pink"], bold=True)), ("  walk through every part step by step (journey, chapter 4)",
                                                  S(C["sub"]))],
                [("tip: ", S(C["yellow"])), ("on a Pi Zero each step takes ~1-2 s; train on a laptop and copy",
                                             S(C["dim"]))],
                [("     ", None), ("models/gpt_<focus>.npz over to go faster.", S(C["dim"]))],
            ]
            lines = [ln if not isinstance(ln, list) else [s for s in ln if s[1] is not None] for ln in lines]
            if not self.tok:
                lines = ["This needs a tokenizer for this focus. Train one in the Tokenizer tile first."]
            elif self.trained:
                cfg = self.trained[1]
                lines.insert(0, [("✓ trained ", S(C["green"], bold=True)),
                                 (f"{cfg.get('total_steps', 0):,} steps · best val loss {cfg.get('best_val', 0):.3f}",
                                  S(C["text"]))])
                lines.insert(1, "")
            cw = min(100, w - 4)
            card(cv, x + (w - cw) // 2, y + 1, cw, lines, C["purple"], f"Train the transformer · focus: {self.app.focus}")
            return
        tr = j.tr
        ix, iy, iw, ih = panel(cv, x + 1, y, w - 2, 4, "Training" + ("  ·  " + tr.note if tr.note else ""),
                               C["purple"], True, right=f"{tr.params:,} params")
        hbar(cv, ix, iy, iw - 8, j.progress, ui.NEON)
        cv.put(ix + iw - 7, iy, f"{j.progress * 100:5.1f}%", S(C["text"], bold=True))
        ms = j.step_ms or 0
        eta = (tr.steps - tr.step_i) * ms / 1000
        toks = tr.step_i * tr.B * tr.cfg["T"]
        cv.segs(ix, iy + 1, [("step ", S(C["sub"])), (f"{tr.step_i:,}/{tr.steps:,}", S(C["text"], bold=True)),
                             ("   speed ", S(C["sub"])), (f"{ms:,.0f} ms/step", S(C["text"])),
                             ("   eta ", S(C["sub"])), (ui.fmt_time(eta), S(C["text"])),
                             ("   lr ", S(C["sub"])), (f"{tr.lr():.5f}", S(C["text"])),
                             ("   tokens seen ", S(C["sub"])), (ui.human(toks), S(C["text"]))])
        mid_h = max(8, h - 4 - 7)
        aw = 40 if w >= 110 else 0
        lw = w - aw - (3 if aw else 2)
        ix, iy, iw, ih = panel(cv, x + 1, y + 4, lw, mid_h, "Loss", C["purple"], False)
        cv.segs(ix, iy, [("━ train ", S(C["cyan"])), (f"{tr.loss:.3f}", S(C["text"], bold=True)),
                         ("   ━ val ", S(C["magenta"])),
                         (f"{tr.val:.3f}" if tr.val == tr.val else "–", S(C["text"], bold=True)),
                         ("   best ", S(C["sub"])), (f"{tr.best:.3f}" if tr.best < 9e8 else "–", S(C["green"], bold=True)),
                         (f"  ✓ saved @ {tr.saved_at:,}" if tr.saved_at else "", S(C["green"]))])
        lx = [10 * (i + 1) for i in range(len(tr.losses))]
        line_chart(cv, ix, iy + 1, iw, ih - 1, [(tr.losses, C["cyan"], lx), (tr.vals, C["magenta"], tr.val_steps)],
                   xmax=tr.steps)
        if aw:
            self.draw_arch(cv, x + w - aw - 1, y + 4, aw, mid_h, tr)
        ix, iy, iw, ih = panel(cv, x + 1, y + 4 + mid_h, w - 2, h - 4 - mid_h, "What it writes now", C["magenta"], False,
                               right=f"refreshed every {j.eval_every} steps")
        for k, ln in enumerate(ui.wrap(tdisp(j.sample or j.first_sample), iw)[:ih]):
            cv.put(ix, iy + k, ln, S(C["text"] if j.sample else C["dim"]))

    def draw_arch(self, cv, x, y, w, h, tr):
        ix, iy, iw, ih = panel(cv, x, y, w, h, "Inside the model", C["purple"], False)
        c, V = tr.cfg, len(tr.tok)
        rows = [("next token", f"softmax over {V:,}"), ("linear head", f"{c['d'] * V:,} weights")]
        for l in reversed(range(c["L"])):
            rows.append((f"block {l + 1}", f"attn {c['H']}h + mlp {4 * c['d']}"))
        rows.append(("embeddings", f"token + position ({c['T']})"))
        n = len(rows)
        pulse = int(time.time() * 6) % (n + 2)
        yy = iy
        for k, (name, sub) in enumerate(rows):
            if yy >= iy + ih:
                break
            lit = (n - 1 - k) == pulse
            col = C["yellow"] if lit else (C["purple"] if name.startswith("block") else C["sub"])
            cv.put(ix, yy, "▲ " if k else "▸ ", S(C["magenta"] if lit else C["faint"]))
            cv.put(ix + 2, yy, f"{name:<12}", S(col, bold=True))
            cv.clip(ix + 14, yy, sub, S(C["dim"]), iw - 14)
            yy += 2 if ih >= 2 * n else 1

    def draw_race(self, cv, x, y, w, h):
        r = self.race or {}
        cw = min(104, w - 4)
        cx = x + (w - cw) // 2
        ix, iy, iw, ih = panel(cv, cx, y, cw, h, "Race: character MLP vs tiny transformer", C["purple"], True)
        lines = ["Score: bits per character on the same held-out text (lower = better prediction).",
                 "The transformer predicts whole tokens, so its loss is converted to per-character to be fair."]
        for k, ln in enumerate(lines):
            cv.clip(ix, iy + k, ln, S(C["sub"]), iw)
        vals = [("char MLP (tinylm.py)", r.get("char"), C["yellow"], r.get("char_params")),
                ("transformer (lab)", r.get("gpt"), C["purple"], r.get("params"))]
        present = [v for _, v, _, _ in vals if v]
        hi = max(present) * 1.15 if present else 1
        yy = iy + 3
        for name, v, col, npar in vals:
            cv.put(ix, yy, f"{name:<22}", S(col, bold=True))
            if v is None:
                cv.put(ix + 23, yy, "not trained for this focus yet", S(C["dim"]))
            else:
                hbar(cv, ix + 23, yy, iw - 48, v / hi, [ui.dimmed(col, 0.6), col])
                win = present and v == min(present) and len(present) == 2
                cv.put(ix + iw - 24, yy, f"{v:.3f} bits/char", S(C["text"], bold=True))
                if win:
                    cv.put(ix + iw - 7, yy, " ★ win", S(C["green"], bold=True))
                if npar:
                    cv.put(ix + 23, yy + 1, f"{npar:,} parameters", S(C["dim"]))
            yy += 3
        for label, key, col in (("char MLP writes:", "char_sample", C["yellow"]),
                                ("transformer writes:", "gpt_sample", C["purple"])):
            if r.get(key) and yy < iy + ih - 2:
                cv.put(ix, yy, label, S(col, bold=True))
                for k, ln in enumerate(ui.wrap(tdisp(r[key]), iw)[:3]):
                    cv.put(ix, yy + 1 + k, ln, S(C["text"]))
                yy += 5

    def draw_check(self, cv, x, y, w, h):
        res = self.check or []
        cw = min(100, w - 4)
        cx = x + (w - cw) // 2
        ix, iy, iw, ih = panel(cv, cx, y, cw, h, "Gradient check", C["purple"], True)
        intro = ("Backprop is written by hand, so we test it: nudge one weight a tiny bit, measure how the loss "
                 "changes, and compare with the gradient formula. Matching to ~7 digits means the math is right.")
        lines = ui.wrap(intro, iw)
        for k, ln in enumerate(lines):
            cv.put(ix, iy + k, ln, S(C["sub"]))
        yy = iy + len(lines) + 1
        cols = 2 if ih - (yy - iy) < len(res) + 1 else 1
        per = math.ceil(len(res) / cols)
        colw = iw // cols
        for i, (name, err) in enumerate(res):
            c, r = divmod(i, per)
            px, py = ix + c * colw, yy + r
            if py >= iy + ih:
                continue
            ok = err < 1e-4
            cv.put(px, py, "✓" if ok else "✗", S(C["green"] if ok else C["red"], bold=True))
            cv.put(px + 2, py, f"{name:<10}", S(C["text"]))
            frac = min(1, max(0, (-math.log10(max(err, 1e-12))) / 12))
            hbar(cv, px + 13, py, max(4, colw - 26), frac, ui.AURORA)
            cv.put(px + colw - 11, py, f"{err:.1e}", S(C["dim"]))

    def key(self, k):
        if super().key(k):
            return
        if self.tab == 0 and not self.job():
            if k == "left":
                self.pi = max(0, self.pi - 1)
            elif k == "right":
                self.pi = min(len(self.PRESETS) - 1, self.pi + 1)
            elif k == "up":
                self.si = min(len(self.STEPS) - 1, self.si + 1)
            elif k == "down":
                self.si = max(0, self.si - 1)
            elif k == "w":
                self.init_embed = not self.init_embed
            elif k == "enter":
                self.start(False)
            elif k == "c" and self.trained:
                self.start(True)
            elif k == "L":
                self.app.open_chapter(3)
            elif k in ("esc", "q"):
                self.app.pop()
        elif self.tab == 0 and k == "s":
            self.app.job.stop()
            self.enter()
        elif k == "r" and self.tab == 1:
            self.race = self.compute_race()
        elif k in ("esc", "q"):
            self.app.pop()

    def hints(self):
        if self.tab == 0:
            if self.job():
                return [("s", "stop (best kept)"), ("esc", "back · keeps training"), ("tab", "race")]
            return [("←→", "size"), ("↑↓", "steps"), ("w", "word2vec init"), ("enter", "train"),
                    ("c", "continue"), ("esc", "back")]
        return [("tab", "next tab"), ("r", "refresh"), ("esc", "back")]


# ------------------------------------------------------------ brain view
class BrainView(View):
    title = "brain view"
    animating = True

    def __init__(self, app):
        super().__init__(app)
        self.inp = TextInput("Once upon a time", "start the text…")
        self.editing = True
        self.ids, self.hist, self.prompt_len = [], [], 0
        self.playing, self.speed, self.temp = False, 3.0, 0.8
        self.layer, self.head, self.cur, self.last = -1, -1, None, 0
        self.rng = np.random.default_rng()
        self.enter()

    def enter(self):
        f = self.app.focus
        self.tok = bpe.load(f)
        g = gpt.load(f)
        self.p, self.cfg = (g[0], g[1]) if g else (None, None)

    def start(self):
        nl = self.tok.id.get("\n", 0)
        self.ids = self.tok.encode(self.inp.value) or [nl]
        self.prompt_len = len(self.ids)
        self.hist, self.cur = [], None
        self.playing, self.editing = True, False

    def gen_one(self):
        info = gpt.step_info(self.p, self.cfg, self.ids, self.temp, self.rng)
        pos = len(self.ids)
        self.ids.append(info["next"])
        self.hist.append(dict(info=info, pos=pos))
        if len(self.hist) >= 800:
            self.playing = False

    def update(self):
        if self.p is None or self.editing:
            return
        if self.playing and time.time() - self.last >= 1.0 / self.speed:
            self.last = time.time()
            self.gen_one()

    def step(self):
        if not self.hist:
            return None
        return self.hist[self.cur] if self.cur is not None else self.hist[-1]

    def weights(self, info):
        A = info["attn"]
        layers = range(len(A)) if self.layer < 0 else [self.layer]
        w, n = None, 0
        for l in layers:
            heads = range(A[l].shape[0]) if self.head < 0 else [self.head]
            for hh in heads:
                w = A[l][hh] if w is None else w + A[l][hh]
                n += 1
        return w / max(1, n)

    def draw(self, cv, x, y, w, h):
        if self.p is None:
            card(cv, x + 4, y + 2, min(84, w - 8), [
                "The brain view needs a trained transformer for this focus.",
                [("Open the ", S(C["sub"])), ("Transformer", S(C["purple"], bold=True)),
                 (" tile and train one (even 500 steps is fun to watch).", S(C["sub"]))]], C["magenta"], "Brain view")
            return
        # controls row
        self.inp.draw(cv, x + 2, y, min(60, w - 50), self.editing, C["magenta"], "prompt ›")
        cx = x + min(60, w - 50) + 4
        layer = "all" if self.layer < 0 else str(self.layer)
        head = "all" if self.head < 0 else str(self.head)
        for lab, val in (("temp", f"{self.temp:.1f}"), ("speed", f"{self.speed:.1f}/s"), ("layer", layer),
                         ("head", head)):
            cx = cv.put(cx, y, f" {lab} ", S(C["sub"], C["bar"]))
            cx = cv.put(cx, y, f"{val} ", S(C["text"], C["bar"], bold=True)) + 1
        state = "▶ writing" if self.playing else ("✎ editing" if self.editing else "❚❚ paused")
        cv.put(cx + 1, y, state, S(C["green"] if self.playing else C["yellow"], bold=True))
        st = self.step()
        rw = 38
        mh = max(6, h - 2 - (self.cfg["L"] * self.cfg["H"] + 3 if self.layer < 0 else self.cfg["H"] + 3) - 1)
        mh = max(6, min(mh, h - 9))
        lw = w - rw - 3
        ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, mh, "Context · colour = where it looked to pick the highlighted token",
                               C["magenta"], True)
        self.draw_context(cv, ix, iy, iw, ih, st)
        ix2, iy2, iw2, ih2 = panel(cv, x + lw + 2, y + 2, rw, mh, "Next-token guesses", C["magenta"], False)
        if st:
            info = st["info"]
            for k, (tid, pr) in enumerate(info["top"][: max(1, ih2 - 4)]):
                pick = tid == info["next"]
                lab = repr(self.tok.vocab[tid])[:12]
                cv.put(ix2, iy2 + k, ("▶" if pick else " ") + f"{lab:<12}", S(C["yellow"] if pick else C["text"], bold=pick))
                hbar(cv, ix2 + 14, iy2 + k, iw2 - 21, pr, [C["purple"], C["magenta"], C["orange"]])
                cv.put(ix2 + iw2 - 6, iy2 + k, f"{pr * 100:5.1f}%", S(C["sub"]))
            yy = iy2 + ih2 - 3
            V = len(self.tok)
            cert = 1 - info["entropy"] / math.log(V)
            cv.put(ix2, yy, "certainty", S(C["sub"]))
            hbar(cv, ix2 + 10, yy, iw2 - 10, cert, [C["red"], C["yellow"], C["green"]])
            ps = [hh["info"]["p_next"] for hh in self.hist[-(iw2 - 10):]]
            cv.put(ix2, yy + 1, "history", S(C["sub"]))
            ui.spark(cv, ix2 + 10, yy + 1, iw2 - 10, ps, [C["red"], C["yellow"], C["green"]], 0, 1)
            cv.put(ix2, yy + 2, f"token {len(self.hist) if self.cur is None else self.cur + 1}/{len(self.hist)}",
                   S(C["dim"]))
        else:
            for k, ln in enumerate(ui.wrap("Type a prompt and press Enter. The model will write one token at a time "
                                           "and show what it paid attention to.", iw2)):
                cv.put(ix2, iy2 + k, ln, S(C["dim"]))
        hy = y + 2 + mh
        ix, iy, iw, ih = panel(cv, x + 1, hy, w - 2, h - mh - 2, "Attention heads · each row is one head looking back",
                               C["purple"], False, right="brighter = more attention")
        if st:
            self.draw_heads(cv, ix, iy, iw, ih, st)

    def draw_context(self, cv, ix, iy, iw, ih, st):
        upto = st["pos"] if st else len(self.ids) - 1
        wts, off = None, 0
        if st:
            wts = self.weights(st["info"])
            off = st["pos"] - len(wts)
            mx = float(wts.max()) or 1.0
        lines, cur, cxp = [], [], 0
        target_line = 0
        for i, tid in enumerate(self.ids):
            t = self.tok.vocab[tid]
            disp = t.replace("\n", "⏎")
            fg, bg, bold = C["text"], None, False
            if i < self.prompt_len:
                fg = C["sub"]
            if st and off <= i < st["pos"]:
                v = float(wts[i - off]) / mx
                if v > 0.05:
                    bg = heat(0.15 + 0.85 * v)
                    fg = (20, 16, 30) if v > 0.6 else C["text"]
            if st and i == st["pos"]:
                fg, bg, bold = (255, 255, 255), C["magenta"], True
            if i > upto:
                fg, bg = C["faint"], None
            for ch in disp:
                if cxp >= iw:
                    lines.append(cur)
                    cur, cxp = [], 0
                cur.append((ch, S(fg, bg, bold=bold)))
                cxp += 1
            if st and i == st["pos"]:
                target_line = len(lines)
            if t.endswith("\n"):
                lines.append(cur)
                cur, cxp = [], 0
        lines.append(cur)
        start = max(0, min(len(lines) - ih, target_line - ih + 2))
        for k, ln in enumerate(lines[start:start + ih]):
            for j, (ch, s_) in enumerate(ln):
                cv.put(ix + j, iy + k, ch, s_)

    def draw_heads(self, cv, ix, iy, iw, ih, st):
        A = st["info"]["attn"]
        L, H = len(A), A[0].shape[0]
        rows = [(l, hh) for l in (range(L) if self.layer < 0 else [self.layer])
                for hh in (range(H) if self.head < 0 else [self.head])]
        window = st["info"]["window"]
        sw = max(8, iw - 34)
        n = min(len(window), sw)
        for k, (l, hh) in enumerate(rows[:ih]):
            yy = iy + k
            w_ = A[l][hh][-n:]
            cv.put(ix, yy, f"L{l}·h{hh}", S(C["purple"], bold=True))
            mx = float(w_.max()) or 1.0
            for j, v in enumerate(w_):
                cv.put(ix + 7 + j, yy, "█", S(heat(float(v) / mx)))
            j = int(np.argmax(A[l][hh]))
            t = self.tok.vocab[window[j]]
            cv.clip(ix + 8 + n, yy, f"→ {t!r} {A[l][hh][j] * 100:.0f}%", S(C["sub"]), iw - n - 8)

    def key(self, k):
        if self.p is None:
            if k in ("esc", "q", "enter"):
                self.app.pop()
            return
        if self.editing:
            r = self.inp.key(k)
            if r == "submit":
                self.start()
            elif r == "cancel":
                if self.hist:
                    self.editing = False
                else:
                    self.app.pop()
            return
        L, H = self.cfg["L"], self.cfg["H"]
        if k == " ":
            self.playing = not self.playing
            self.cur = None
        elif k in ("right", "n"):
            if self.cur is not None:
                self.cur += 1
                if self.cur >= len(self.hist) - 1:
                    self.cur = None
            else:
                self.playing = False
                self.gen_one()
        elif k == "left":
            self.playing = False
            if self.hist:
                self.cur = len(self.hist) - 1 if self.cur is None else max(0, self.cur - 1)
        elif k == "l":
            self.layer = (self.layer + 2) % (L + 1) - 1
        elif k == "h":
            self.head = (self.head + 2) % (H + 1) - 1
        elif k == "t":
            self.temp = min(2.0, round(self.temp + 0.1, 1))
        elif k == "g":
            self.temp = max(0.1, round(self.temp - 0.1, 1))
        elif k in ("+", "="):
            self.speed = min(30.0, self.speed * 1.5)
        elif k == "-":
            self.speed = max(0.3, self.speed / 1.5)
        elif k in ("i", "/", "e"):
            self.editing, self.playing = True, False
        elif k == "r":
            self.start()
        elif k in ("esc", "q"):
            self.app.pop()

    def hints(self):
        if self.editing:
            return [("type", "prompt"), ("enter", "start writing"), ("esc", "back")]
        return [("space", "play/pause"), ("←→", "inspect / step"), ("l", "layer"), ("h", "head"),
                ("t/g", "temp"), ("+/-", "speed"), ("i", "edit prompt"), ("esc", "back")]


# ------------------------------------------------------------ network
HEADER_NOTES = {
    "host": "which site you want (one IP can host many sites)",
    "user-agent": "which browser or program is asking",
    "accept": "what kinds of content it can handle",
    "accept-encoding": "compression it understands (gzip, br…)",
    "accept-language": "your language preferences",
    "connection": "keep the TCP connection open afterwards, or close it",
    "referer": "the page that linked here",
    "cache-control": "rules about caching",
    "upgrade-insecure-requests": "would rather use https if offered",
    "cookie": "data this site stored in your browser",
    "dnt": "'do not track' preference",
    "pragma": "old-style caching rule",
    "priority": "how urgent this request is to the browser",
}




class NetView(TabView):
    title = "network"
    tab_names = ["Server", "Wire", "DNS", "Sockets"]
    accent = C["orange"]
    DNS_MODES = ["normal (recursive)", "iterative from the root", "mDNS (.local)"]

    def __init__(self, app):
        super().__init__(app)
        self.log_sel = None
        self.url = TextInput("http://localhost:8080/api/status", "http://…")
        self.wire_events, self.wire_busy = [], False
        self.dom = TextInput("example.com", "a domain, optionally with a type: example.com MX")
        self.dns_mode, self.dns_res, self.dns_busy, self.dns_scroll = 0, None, False, 0
        self.sock_t, self.socks, self.ifaces = 0, [], []

    # -------------------------------------------------------- server
    def toggle_server(self):
        a = self.app
        if a.server and a.server.running:
            a.server.stop()
            a.toast("server stopped", C["yellow"])
            return
        a.server = srv.LabServer(8080, backend.Backend(a.focus))
        if a.server.start():
            a.toast("server running on port 8080", C["green"])
        else:
            a.toast(f"could not start: {a.server.error}", C["red"])

    def draw_server(self, cv, x, y, w, h):
        a = self.app
        sv = a.server
        lw = 46
        ix, iy, iw, ih = panel(cv, x + 1, y, lw, h, "Lab web server", C["orange"], True)
        on = sv and sv.running
        cv.put(ix, iy, "● ONLINE" if on else "○ OFFLINE", S(C["green"] if on else C["dim"], bold=True))
        cv.segs(ix + 12, iy, [("press ", S(C["dim"])), ("s", S(C["orange"], bold=True)),
                              (" to " + ("stop" if on else "start"), S(C["dim"]))])
        info = a.sys.get()
        yy = iy + 2
        if on:
            cv.put(ix, yy, "open one of these on your laptop:", S(C["sub"]))
            cv.put(ix, yy + 1, f"http://{info['host']}.local:{sv.port}", S(C["cyan"], bold=True))
            cv.put(ix, yy + 2, f"http://{info['ip']}:{sv.port}", S(C["cyan"], bold=True))
            st = sv.stats
            rows = [("requests", f"{st['requests']:,}"), ("open connections", f"{st['open']}"),
                    ("bytes in", f"{st['bytes_in']:,}"), ("bytes out", f"{st['bytes_out']:,}"),
                    ("up for", ui.fmt_time(time.time() - sv.started))]
            for k, (lab, val) in enumerate(rows):
                cv.put(ix, yy + 4 + k, f"{lab:<18}", S(C["sub"]))
                cv.put(ix + 18, yy + 4 + k, val, S(C["text"], bold=True))
            yy += 10
            if not (sv.backend and sv.backend.can_generate()):
                cv.put(ix, yy, "brain view needs a trained transformer", S(C["yellow"]))
                yy += 1
        notes = ("This server is about 200 lines on raw TCP sockets, no framework. Load the page from another "
                 "device and watch each connection open, send its request, and close.")
        for ln in ui.wrap(notes, iw):
            if yy + 1 < iy + ih:
                yy += 1
                cv.put(ix, yy, ln, S(C["dim"]))
        rx, rw = x + lw + 2, w - lw - 3
        logs = list(sv.log) if sv else []
        reqs = [i for i, e in enumerate(logs) if e["kind"] == "request"]
        dh = min(14, h // 2)
        ix, iy, iw, ih = panel(cv, rx, y, rw, h - dh, "Live connection log", C["orange"], False,
                               right=f"{len(reqs)} requests")
        if self.log_sel is not None and reqs:
            self.log_sel = max(0, min(self.log_sel, len(reqs) - 1))
        sel_i = reqs[self.log_sel] if (self.log_sel is not None and reqs) else (reqs[-1] if reqs else None)
        show = logs[-ih:]
        base = len(logs) - len(show)
        for k, e in enumerate(show):
            yy = iy + k
            tm = time.strftime("%H:%M:%S", time.localtime(e["t"]))
            who = f"{e['addr'][0]}:{e['addr'][1]}" if e["addr"] else ""
            kind = e["kind"]
            icon, col = {"open": ("⇄", C["cyan"]), "request": ("▶", C["magenta"]), "close": ("✓", C["green"]),
                         "error": ("✗", C["red"]), "listen": ("◆", C["orange"]), "stop": ("■", C["dim"])}.get(
                kind, ("·", C["sub"]))
            selected = base + k == sel_i
            bg = C["sel"] if selected else None
            if selected:
                cv.put(ix, yy, " " * iw, S(None, bg))
            cx = cv.put(ix, yy, tm + " ", S(C["dim"], bg))
            cx = cv.put(cx, yy, icon + " ", S(col, bg, bold=True))
            cx = cv.put(cx, yy, f"{who:<22}", S(C["sub"], bg))
            cv.clip(cx, yy, e["text"], S(col if kind == "request" else C["text"], bg), ix + iw - cx)
        ix, iy, iw, ih = panel(cv, rx, y + h - dh, rw, dh, "The raw request, as it arrived", C["magenta"], False)
        if sel_i is not None:
            raw = logs[sel_i].get("raw", "")
            for k, ln in enumerate(raw.split("\r\n")[:ih]):
                name, _, val = ln.partition(":")
                if k == 0:
                    cv.clip(ix, iy, ln + "␍␊", S(C["yellow"], bold=True), iw)
                    continue
                cx = cv.put(ix, iy + k, name, S(C["cyan"]))
                cx = cv.put(cx, iy + k, ":" + val, S(C["text"]))
                cx = cv.put(cx, iy + k, "␍␊", S(C["faint"]))
                note = HEADER_NOTES.get(name.lower())
                if note and cx + 4 < ix + iw:
                    cv.clip(cx + 2, iy + k, "← " + note, S(C["dim"]), ix + iw - cx - 2)
        else:
            cv.put(ix, iy, "no requests yet. start the server and open it in a browser.", S(C["dim"]))

    # -------------------------------------------------------- wire
    def run_wire(self):
        if self.wire_busy:
            return
        self.wire_events, self.wire_busy = [], True

        def go():
            try:
                for ev in wire.fetch(self.url.value.strip()):
                    self.wire_events.append(ev)
            finally:
                self.wire_busy = False
        threading.Thread(target=go, daemon=True).start()

    def draw_wire(self, cv, x, y, w, h):
        self.url.draw(cv, x + 2, y, w - 4, True, C["orange"], "url ›")
        ev = {}
        bodies = []
        for k, d in self.wire_events:
            if k == "body":
                bodies.append(d)
            else:
                ev[k] = d
        lw = max(56, w // 2)
        ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, h - 6, "What happens, step by step", C["orange"], True,
                               right=ui.spinner() + " working" if self.wire_busy else None)
        yy = iy
        if "error" in ev:
            for ln in ui.wrap("✗ " + ev["error"], iw):
                cv.put(ix, yy, ln, S(C["red"], bold=True))
                yy += 1
        if "dns" in ev:
            d = ev["dns"]
            cv.segs(ix, yy, [("① DNS lookup  ", S(C["cyan"], bold=True)), (f"{d['ms']:.1f} ms", S(C["dim"]))])
            ips = ", ".join(f"{ip}" for _, ip in d["ips"][:3])
            cv.clip(ix + 3, yy + 1, f"{self.wire_events[0][1]} → {ips}", S(C["text"]), iw - 3)
            yy += 3
        if "connect" in ev:
            d = ev["connect"]
            cv.segs(ix, yy, [("② TCP handshake  ", S(C["cyan"], bold=True)), (f"{d['ms']:.1f} ms", S(C["dim"]))])
            cv.clip(ix + 3, yy + 1, f"you {d['local'][0]}:{d['local'][1]}  ⇄  {d['remote'][0]}:{d['remote'][1]}",
                    S(C["text"]), iw - 3)
            cv.segs(ix + 3, yy + 2, [("SYN ──▶", S(C["green"])), ("   ◀── SYN-ACK", S(C["yellow"])),
                                     ("   ACK ──▶", S(C["green"])), ("  (one round trip)", S(C["dim"]))])
            yy += 4
        if "sent" in ev:
            cv.put(ix, yy, "③ Request: these exact bytes go out", S(C["cyan"], bold=True))
            for k, ln in enumerate(ev["sent"]["raw"].decode().split("\r\n")[:-2]):
                cx = cv.put(ix + 3, yy + 1 + k, ln, S(C["yellow"] if k == 0 else C["text"]))
                cv.put(cx, yy + 1 + k, "␍␊", S(C["faint"]))
                last = k
            yy += last + 2
            cv.put(ix + 3, yy, "␍␊  (blank line = end of headers)", S(C["faint"]))
            yy += 2
        if "headers" in ev:
            d = ev["headers"]
            fb = ev.get("first_byte", {}).get("ms", 0)
            cv.segs(ix, yy, [("④ Response  ", S(C["cyan"], bold=True)), (f"first byte after {fb:.1f} ms", S(C["dim"]))])
            cv.put(ix + 3, yy + 1, d["status"], S(C["green"], bold=True))
            for k, ln in enumerate(d["headers"][: max(0, iy + ih - yy - 3)]):
                n, _, v = ln.partition(":")
                cx = cv.put(ix + 3, yy + 2 + k, n, S(C["cyan"]))
                cv.clip(cx, yy + 2 + k, ":" + v, S(C["text"]), ix + iw - cx)
        rx, rw = x + lw + 2, w - lw - 3
        ix, iy, iw, ih = panel(cv, rx, y + 2, rw, h - 6, "Body as it arrives", C["magenta"], False,
                               right=f"{sum(len(b['data']) for b in bodies):,} bytes")
        text = b"".join(b["data"] for b in bodies).decode("utf-8", "replace")
        lines = []
        for ln in text.split("\n"):
            lines += ui.wrap(ln, iw) if ln else [""]
        for k, ln in enumerate(lines[-ih:]):
            cv.put(ix, iy + k, ln, S(C["text"] if not ln.startswith("data:") else C["sub"]))
        # waterfall like a browser's devtools
        ix, iy, iw, ih = panel(cv, x + 1, y + h - 4, w - 2, 4, "Timing waterfall", C["orange"], False)
        if "close" in ev:
            dn = ev.get("dns", {}).get("ms", 0)
            cn = ev.get("connect", {}).get("ms", 0)
            fb = ev.get("first_byte", {}).get("ms", 0)
            tot = ev["close"]["ms"]
            dl = max(0.0, tot - dn - cn - fb)
            parts = [("DNS", dn, C["cyan"]), ("connect", cn, C["green"]), ("wait", fb, C["yellow"]),
                     ("download", dl, C["magenta"])]
            bw = iw
            cx = ix
            for name, ms, col in parts:
                n = max(1, int(ms / max(tot, 1e-6) * bw)) if ms > 0 else 0
                cv.put(cx, iy, "█" * n, S(col))
                cx += n
            cx = ix
            for name, ms, col in parts:
                cx = cv.put(cx, iy + 1, f"■ {name} {ms:.1f} ms   ", S(col))
            cv.put(cx, iy + 1, f"total {tot:.1f} ms · {ev['close']['bytes']:,} bytes", S(C["text"], bold=True))

    # -------------------------------------------------------- dns
    def run_dns(self):
        if self.dns_busy:
            return
        parts = self.dom.value.split()
        if not parts:
            return
        name, qtype = parts[0], (parts[1].upper() if len(parts) > 1 else "A")
        self.dns_busy, self.dns_res, self.dns_scroll = True, None, 0
        mode = self.dns_mode

        def go():
            try:
                if mode == 0:
                    self.dns_res = ("normal", dns.resolve(name, qtype))
                elif mode == 1:
                    hops = []
                    self.dns_res = ("iter", hops)
                    for hop in dns.iterative(name, qtype):
                        hops.append(hop)
                else:
                    nm = name if name.endswith(".local") else name + ".local"
                    self.dns_res = ("mdns", dns.mdns(nm, qtype))
            except Exception as e:
                self.dns_res = ("error", str(e))
            finally:
                self.dns_busy = False
        threading.Thread(target=go, daemon=True).start()

    def draw_dns(self, cv, x, y, w, h):
        self.dom.draw(cv, x + 2, y, w - 34, True, C["orange"], "name ›")
        cv.segs(x + w - 31, y, [("↑↓ ", S(C["dim"])), (self.DNS_MODES[self.dns_mode], S(C["orange"], bold=True))])
        res = self.dns_res
        if res is None:
            msg = (ui.spinner() + " asking…") if self.dns_busy else "press enter to look it up"
            lines = [msg, "",
                     "DNS turns names into IP addresses. Your computer asks a resolver (usually your router),",
                     "which asks the root servers, then the .com servers, then the site's own servers.",
                     "Try each mode with ↑↓: normal, iterative (you do every hop yourself), and mDNS,",
                     "which is how 'pi-zero.local' works with no DNS server at all."]
            card(cv, x + 2, y + 2, min(100, w - 4), lines, C["orange"], "DNS from scratch")
            return
        kind, r = res
        if kind == "error":
            card(cv, x + 2, y + 2, min(100, w - 4), [[("✗ ", S(C["red"], bold=True)), (r, S(C["text"]))],
                 "", "No internet from here? Try mDNS mode with your own computer's name."], C["red"], "DNS")
            return
        if kind == "iter":
            ix, iy, iw, ih = panel(cv, x + 1, y + 2, w - 2, h - 2, "Iterative resolution: asking each server yourself",
                                   C["orange"], True, right=(ui.spinner() + " working") if self.dns_busy else None)
            yy = iy
            for hop in r:
                if yy + 2 >= iy + ih:
                    break
                cv.segs(ix, yy, [(f"hop {hop['hop'] + 1}  ", S(C["orange"], bold=True)),
                                 (hop["server"], S(C["text"], bold=True)), (f"  {hop['ip']}", S(C["cyan"])),
                                 (f"  {hop.get('ms', 0):.0f} ms" if "ms" in hop else "", S(C["dim"]))])
                if "error" in hop:
                    cv.put(ix + 4, yy + 1, "✗ " + hop["error"], S(C["red"]))
                elif hop.get("final"):
                    m = hop["msg"]
                    ans = ", ".join(f"{a['type']} {a['data']}" for a in m["answer"][:4]) or m["rcode"]
                    cv.clip(ix + 4, yy + 1, "✓ answer: " + ans, S(C["green"], bold=True), iw - 4)
                else:
                    ns = ", ".join(n.rstrip(".") for n in hop.get("referral", [])[:3])
                    cv.clip(ix + 4, yy + 1, f"↳ doesn't know, but says ask: {ns}", S(C["sub"]), iw - 4)
                    if hop.get("note"):
                        cv.clip(ix + 4, yy + 2, hop["note"], S(C["dim"]), iw - 4)
                        yy += 1
                yy += 3
            return
        if kind == "mdns":
            q, qspans, replies = r["query"], r["qspans"], r["replies"]
            resp, rspans = (replies[0]["resp"], replies[0]["rspans"]) if replies else (b"", [])
            head = (f"answered by {replies[0]['frm'][0]} in {replies[0]['ms']:.0f} ms (multicast 224.0.0.251:5353)"
                    if replies else "no device answered (is the name right? is mDNS allowed on this network?)")
            msg = replies[0]["msg"] if replies else None
        else:
            q, qspans, resp, rspans, msg = r["query"], r["qspans"], r["resp"], r["rspans"], r["msg"]
            head = f"asked {r['server']} over UDP port 53 · {r['ms']:.1f} ms · from your port {r['local'][1]}"
        lw = 76 if w >= 118 else min(78, w // 2 + 6)
        ix, iy, iw, ih = panel(cv, x + 1, y + 2, lw, h - 2, "The packets, byte by byte", C["orange"], True)
        cv.clip(ix, iy, head, S(C["sub"]), iw)
        if msg:
            ans = "  ".join(f"{a['type']} {a['data']}" for a in msg["answer"][:3]) or msg["rcode"]
            cv.clip(ix, iy + 1, "→ " + ans, S(C["green"], bold=True), iw)
        cv.put(ix, iy + 3, f"query · {len(q)} bytes sent", S(C["yellow"], bold=True))
        per = 16 if iw >= 71 else 8
        qrows = (len(q) + per - 1) // per
        hexdump(cv, ix, iy + 4, iw, qrows, q, qspans, DNS_COLORS)
        ry = iy + 5 + qrows
        cv.put(ix, ry, f"response · {len(resp)} bytes received", S(C["yellow"], bold=True))
        hexdump(cv, ix, ry + 1, iw, iy + ih - ry - 2, resp, rspans, DNS_COLORS)
        cx = ix
        for g, col in DNS_COLORS.items():
            cx = cv.put(cx, iy + ih - 1, f"■ {g}  ", S(col))
        rx, rw = x + lw + 2, w - lw - 3
        ix, iy, iw, ih = panel(cv, rx, y + 2, rw, h - 2, "What each part means", C["orange"], False,
                               right="pgup/pgdn scroll")
        rows = [("QUERY", None, None)] + [(f, m, g) for _, _, f, m, g in qspans] + [("RESPONSE", None, None)] + \
               [(f, m, g) for _, _, f, m, g in rspans]
        self.dns_scroll = max(0, min(self.dns_scroll, len(rows) - ih))
        for k, (f, m, g) in enumerate(rows[self.dns_scroll:self.dns_scroll + ih]):
            if m is None:
                cv.put(ix, iy + k, f, S(C["yellow"], bold=True))
                continue
            cv.put(ix, iy + k, "■", S(DNS_COLORS.get(g, C["sub"])))
            cv.put(ix + 2, iy + k, f"{f[:10]:<10}", S(C["text"], bold=True))
            cv.clip(ix + 13, iy + k, m, S(C["sub"]), iw - 13)

    # -------------------------------------------------------- sockets
    def draw_sockets(self, cv, x, y, w, h):
        if time.time() - self.sock_t > 1:
            self.sock_t = time.time()
            self.socks = netinfo.tcp_table()
            self.ifaces = netinfo.interfaces()
            self.gw = netinfo.gateway()
            self.dnss = netinfo.dns_servers()
            self.wf = netinfo.wifi()
        lw = 44
        ix, iy, iw, ih = panel(cv, x + 1, y, lw, h, "This machine on the network", C["orange"], True)
        yy = iy
        for itf in self.ifaces:
            cv.put(ix, yy, itf["name"], S(C["orange"], bold=True))
            cv.put(ix + 8, yy, itf["cidr"], S(C["text"]))
            if itf["mac"]:
                cv.put(ix + 8, yy + 1, "mac " + itf["mac"], S(C["dim"]))
                yy += 1
            yy += 1
        yy += 1
        gw_if, gw_ip = getattr(self, "gw", (None, None))
        cv.segs(ix, yy, [("router  ", S(C["sub"])), (gw_ip or "?", S(C["text"], bold=True)),
                         (f"  via {gw_if}" if gw_if else "", S(C["dim"]))])
        cv.segs(ix, yy + 1, [("dns     ", S(C["sub"])), (", ".join(getattr(self, "dnss", [])[:2]) or "?",
                                                          S(C["text"]))])
        wf = getattr(self, "wf", None)
        if wf:
            cv.put(ix, yy + 2, "wifi    ", S(C["sub"]))
            hbar(cv, ix + 8, yy + 2, 16, wf["quality"] / 70, [C["red"], C["yellow"], C["green"]])
            cv.put(ix + 25, yy + 2, f"{wf['level']:.0f} dBm", S(C["text"]))
        yy += 4
        expl = [("IP", "this machine's address"),
                ("/24", "256 addresses on this network"),
                ("router", "the exit for non-local traffic"),
                ("mac", "network chip's hardware id"),
                ("port", "which program a connection is for")]
        for k, (a_, b_) in enumerate(expl):
            if yy + k < iy + ih:
                cv.segs(ix, yy + k, [(f"{a_:<11}", S(C["cyan"])), (b_, S(C["dim"]))], iw)
        rx, rw = x + lw + 2, w - lw - 3
        ix, iy, iw, ih = panel(cv, rx, y, rw, h, "Live TCP sockets (from /proc/net/tcp)", C["orange"], False,
                               right=f"{len(self.socks)} sockets")
        if not netinfo.LINUX:
            cv.put(ix, iy, "socket table is read from the Linux kernel; run the lab on the Pi to see it.",
                   S(C["dim"]))
            return
        cv.put(ix, iy, f"{'state':<12}{'local address':<26}{'remote address':<26}", S(C["dim"]))
        colors = {"LISTEN": C["cyan"], "ESTABLISHED": C["green"], "TIME_WAIT": C["yellow"],
                  "CLOSE_WAIT": C["orange"], "SYN_RECV": C["magenta"]}
        for k, s_ in enumerate(self.socks[: ih - 4]):
            yy = iy + 1 + k
            hot = s_["lport"] == 8080 or s_["rport"] == 8080
            col = colors.get(s_["state"], C["sub"])
            cv.put(ix, yy, f"{s_['state']:<12}", S(col, bold=hot))
            cv.put(ix + 12, yy, f"{s_['local']}:{s_['lport']}"[:25], S(C["text"] if hot else C["sub"], bold=hot))
            rem = "*" if s_["state"] == "LISTEN" else f"{s_['remote']}:{s_['rport']}"
            cv.put(ix + 38, yy, rem[:25], S(C["text"] if hot else C["sub"]))
        tip = ("LISTEN = waiting for connections. Open the lab page from your laptop and watch ESTABLISHED rows "
               "appear on port 8080, then turn into TIME_WAIT after they close.")
        for k, ln in enumerate(ui.wrap(tip, iw)[:3]):
            cv.put(ix, iy + ih - 3 + k, ln, S(C["dim"]))

    # -------------------------------------------------------- plumbing
    def draw(self, cv, x, y, w, h):
        tabs(cv, x + 2, y, self.tab_names, self.tab, self.accent)
        [self.draw_server, self.draw_wire, self.draw_dns, self.draw_sockets][self.tab](cv, x, y + 2, w, h - 2)

    @property
    def animating(self):
        return True

    def key(self, k):
        if super().key(k):
            return
        if self.tab == 0:
            if k == "s":
                self.toggle_server()
            elif k == "up":
                self.log_sel = (self.log_sel if self.log_sel is not None else 10 ** 6) - 1
            elif k == "down" and self.log_sel is not None:
                self.log_sel += 1
            elif k in ("esc", "q"):
                self.app.pop()
        elif self.tab == 1:
            r = self.url.key(k)
            if r == "submit":
                self.run_wire()
            elif r == "cancel":
                self.app.pop()
        elif self.tab == 2:
            if k == "up":
                self.dns_mode = (self.dns_mode - 1) % 3
            elif k == "down":
                self.dns_mode = (self.dns_mode + 1) % 3
            elif k == "pgdn":
                self.dns_scroll += 5
            elif k == "pgup":
                self.dns_scroll = max(0, self.dns_scroll - 5)
            else:
                r = self.dom.key(k)
                if r == "submit":
                    self.run_dns()
                elif r == "cancel":
                    self.app.pop()
        elif k in ("esc", "q"):
            self.app.pop()

    def hints(self):
        base = [("tab", "next tab"), ("esc", "back")]
        return {0: [("s", "start/stop server"), ("↑↓", "pick a request")],
                1: [("enter", "fetch the url")],
                2: [("enter", "look up"), ("↑↓", "mode"), ("pgup/dn", "scroll")],
                3: []}[self.tab] + base


# ============================================================ the app
class App:
    def __init__(self, focus=None):
        names = list(data.focuses())
        self.focus = focus if focus in names else ("stories" if "stories" in names else names[0])
        self.views, self.job, self.toasts = [], None, []
        self.server, self.index = None, {}
        self.sys = netinfo.SysInfo()
        lpaths.load_all()
        self._art_t, self._art = 0, None
        self.scr = None
        self.push(Home(self))

    def push(self, v):
        self.views.append(v)

    def pop(self):
        self.views.pop()
        if self.views:
            self.views[-1].enter()
            self._art = None

    def set_focus(self, f):
        if self.job and not self.job.done:
            self.toast("finish or stop the running job before switching focus", C["red"])
            return
        self.focus = f
        self._art = None
        self.toast(f"focus: {f}", C["pink"])

    def toast(self, msg, color=None):
        self.toasts.append((time.time(), msg, color or C["green"]))
        self.toasts = self.toasts[-3:]

    def start_job(self, job):
        if self.job and not self.job.done:
            self.toast(f"{self.job.label} is still running (stop it first)", C["red"])
            return False
        self.job = job
        self._art = None
        return True

    def artifacts(self):
        if self._art is None or time.time() - self._art_t > 1.5:
            f = self.focus
            tok = data.exists("bpe", f, "json")
            vocab = None
            if tok:
                try:
                    vocab = len(bpe.load(f))
                except Exception:
                    tok = False
            self._art = dict(bpe=tok, vocab=vocab, w2v=data.exists("w2v", f, "npz"), gpt=data.exists("gpt", f, "npz"))
            self._art_t = time.time()
        return self._art

    def open_tile(self, tid, start=False):
        """Used by the journey: open a workshop screen, optionally starting its training."""
        cls = dict(tok=TokenizerView, emb=EmbedView, search=SearchView, gpt=GPTView, brain=BrainView,
                   net=NetView)[tid]
        self.loading("opening…")
        v = cls(self)
        self.push(v)
        if start and not (self.job and not self.job.done):
            st = self.artifacts()
            if tid == "tok" and not st["bpe"]:
                v.start()
            elif tid == "emb" and not st["w2v"]:
                v.di = v.DIMS.index(64)
                v.start()
            elif tid == "gpt" and not st["gpt"]:
                v.start(False)

    def loading(self, msg):
        """Draw one 'please wait' frame before a slow step (the Pi takes a few seconds)."""
        if not self.scr:
            return
        w, h = self.scr.size()
        cv = ui.Canvas(w, h)
        self.chrome(cv, self.views[-1])
        text = f"{ui.spinner()}  {msg}"
        box(cv, (w - len(text) - 8) // 2, h // 2 - 1, len(text) + 8, 3, C["pink"], None, bg=C["panel"])
        cv.put((w - len(text)) // 2, h // 2, text, S(C["text"], C["panel"], bold=True))
        self.scr.draw(cv)

    def open_chapter(self, i, path=None):
        path = path or next(p for p in learn.PATHS if p.pid == "ai")
        self.loading(f"preparing {path.title}, chapter {i + 1}…")
        try:
            self.push(learn.ChapterView(self, i, path))
        except Exception as e:
            self.toast(f"could not open chapter: {e}", C["red"])

    def write_certificate(self, path):
        prog = learn.load_progress()
        os.makedirs(os.path.join(data.ROOT, "certificates"), exist_ok=True)
        fn = os.path.join(data.ROOT, "certificates", f"{path.pid}.txt")
        chs = "\n".join(f"      ✓ {c.title}" for c in path.chapters)
        lvl = learn.level_of(prog["xp"])[0]
        text = (f"╔{'═' * 62}╗\n║{'ZEROLAB · PATH COMPLETE'.center(62)}║\n╚{'═' * 62}╝\n\n"
                f"   {path.icon}  {path.title}\n   {path.tagline}\n\n{chs}\n\n"
                f"   completed {datetime.date.today().isoformat()} on {socket.gethostname()}"
                f" · level {lvl} · {prog['xp']:,} XP\n")
        with open(fn, "w", encoding="utf-8") as f:
            f.write(text)
        self.toast(f"certificate saved: certificates/{path.pid}.txt", C["pink"])

    def export_share(self):
        prog = learn.load_progress()
        lvl, frac, _ = learn.level_of(prog["xp"])
        lines = ["```", "ZEROLAB · learning on a Raspberry Pi", "",
                 f"level {lvl} · {prog['xp']:,} XP · {learn.streak(prog['days'])}-day streak · "
                 f"{prog['runs']} experiments run", ""]
        for p in learn.PATHS:
            d, t = p.counts(prog)
            n = int(20 * d / max(1, t))
            lines.append(f"{p.icon} {p.title:<24} {'█' * n}{'░' * (20 - n)} {d}/{t}")
        lines += ["", "badges: " + (", ".join(learn.BADGES[b][0] for b in prog["badges"]) or "none yet"), "```", "",
                  "Built with ZeroLab: language models, networking, security and systems, learned hands-on "
                  "on a $15 computer."]
        fn = os.path.join(data.ROOT, "SHARE.md")
        with open(fn, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return fn

    def ensure_server(self):
        if self.server and self.server.running:
            return
        self.server = srv.LabServer(8080, backend.Backend(self.focus))
        if self.server.start():
            self.toast("lab server running on port 8080", C["green"])
        else:
            self.toast(f"could not start: {self.server.error}", C["red"])

    def run_external(self, cmd):
        self.scr.suspend()
        try:
            subprocess.call(cmd)
        except KeyboardInterrupt:
            pass
        self.scr.resume()

    def chrome(self, cv, v):
        w, h = cv.w, cv.h
        cv.fill(0, 0, w, 1, " ", S(None, C["bar"]))
        x = grad_text(cv, 1, 0, " ◆ ZEROLAB ", ui.NEON, round(time.time() * 0.1 % 1, 1), bg=C["bar"])
        crumbs = [vv.title for vv in self.views[1:]]
        for c in crumbs:
            x = cv.put(x, 0, " › ", S(C["dim"], C["bar"]))
            x = cv.put(x, 0, c, S(C["text"], C["bar"], bold=True))
        right = time.strftime(" %H:%M ")
        rx = w - len(right)
        cv.put(rx, 0, right, S(C["sub"], C["bar"]))
        fx = rx - len(self.focus) - 10
        cv.put(fx, 0, " focus ", S(C["sub"], C["bar2"]))
        cv.put(fx + 7, 0, f" {self.focus} ", S(C["panel"], C["pink"], bold=True))
        j = self.job
        if j and not j.done:
            label = f" {ui.spinner()} {j.label} {j.progress * 100:4.1f}% "
            jx = fx - len(label) - 14
            cv.put(jx, 0, label, S(C["yellow"], C["bar"], bold=True))
            hbar(cv, jx + len(label), 0, 12, j.progress, ui.NEON, bg=C["bar"])
        # bottom bar
        cv.fill(0, h - 1, w, 1, " ", S(None, C["bar"]))
        bx = 1
        for key, label in v.hints():
            if bx + len(key) + len(label) + 4 > w - 40:
                break
            bx = ui.keyhint(cv, bx, h - 1, key, label, C["bar"])
        info = self.sys.get()
        sv = "● server · " if self.server and self.server.running else ""
        t = info.get("temp")
        s = f"{info.get('host', '')} · {info.get('ip', '')}" + (f" · {t:.0f}°C" if t else "") + " "
        cv.put(w - len(s) - len(sv) - 1, h - 1, sv, S(C["green"], C["bar"], bold=True))
        cv.put(w - len(s) - 1, h - 1, s, S(C["sub"], C["bar"]))

    def draw_toasts(self, cv):
        now = time.time()
        live = [t for t in self.toasts if now - t[0] < 4.5]
        y = cv.h - 2 - len(live) * 3
        for t0, msg, col in live:
            msg = msg[: cv.w - 10]
            w = len(msg) + 6
            x = cv.w - w - 2
            box(cv, x, y, w, 3, col, None, kind=ui.ROUND, bg=C["panel"])
            cv.put(x + 2, y + 1, "◆ " + msg, S(col, C["panel"], bold=True))
            y += 3

    def run(self):
        for err in lpaths.ERRORS[:2]:
            self.toast(f"lesson file problem: {err}"[:110], C["red"])
        with ui.Screen() as scr:
            self.scr = scr
            keys = ui.Keys()
            while self.views:
                try:
                    v = self.views[-1]
                    busy = self.job and not self.job.done
                    if busy:
                        self.job.tick(0.15)
                        if self.job.done:
                            self._art = None
                            v.enter() if not isinstance(v, Home) else None
                    v.update()
                    w, h = scr.size()
                    cv = ui.Canvas(w, h)
                    if w < 90 or h < 24:
                        msg = f"make the terminal bigger: {w}×{h} (need 90×24)"
                        cv.put(max(0, (w - len(msg)) // 2), h // 2, msg, S(C["yellow"], bold=True))
                    else:
                        self.chrome(cv, v)
                        v.draw(cv, 0, 1, w, h - 2)
                        self.draw_toasts(cv)
                    scr.draw(cv)
                    k = keys.get(0.02 if busy else (0.1 if v.animating else 0.25))
                    if k:
                        v.key(k)
                except KeyboardInterrupt:
                    if self.job and not self.job.done:
                        self.job.stop()
                    elif self.views:
                        self.views.pop()
                except Exception as e:                       # never crash the lab: report and step back
                    self.toast(f"{type(e).__name__}: {e}"[:110], C["red"])
                    if len(self.views) > 1:
                        self.views.pop()
                    else:
                        raise
        if self.job and not self.job.done:
            self.job.stop()
        if self.server and self.server.running:
            self.server.stop()


# ============================================================ command line
def serve(focus, port):
    be = backend.Backend(focus)
    s = srv.LabServer(port, be)
    if not s.start():
        sys.exit(f"could not start: {s.error}")
    ip = netinfo.primary_ip()
    print(f"ZeroLab server · focus {focus}")
    print(f"  open http://{socket.gethostname()}.local:{port}  or  http://{ip}:{port}")
    if not be.can_generate():
        print("  note: no transformer trained for this focus yet (brain view will say so)")
    seen = 0
    try:
        while True:
            time.sleep(0.2)
            logs = list(s.log)
            for e in logs[seen:]:
                who = f"{e['addr'][0]}:{e['addr'][1]}" if e["addr"] else ""
                print(time.strftime("%H:%M:%S"), f"{e['kind']:<8}", f"{who:<22}", e["text"])
            seen = len(logs)
    except KeyboardInterrupt:
        s.stop()


def main():
    ap = argparse.ArgumentParser(description="ZeroLab")
    ap.add_argument("mode", nargs="?", choices=["lab", "serve", "gradcheck"], default="lab")
    ap.add_argument("--focus", default=None)
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    if a.mode == "gradcheck":
        for name, err in gpt.gradcheck():
            print(("✓" if err < 1e-4 else "✗"), f"{name:<10} relative error {err:.1e}")
        return
    if a.mode == "serve":
        names = list(data.focuses())
        serve(a.focus or ("stories" if "stories" in names else names[0]), a.port)
        return
    if not sys.stdout.isatty():
        sys.exit("run the lab in a terminal (over SSH is fine)")
    App(a.focus).run()


if __name__ == "__main__":
    main()
