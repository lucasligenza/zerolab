"""
tlm.learn - the learning engine behind every path.

A Path has Chapters, a Chapter has Steps. A Step shows:
  lesson   a few sentences: what and why
  live     results computed right now (view) or by an experiment you run (act)
  code     the real function that does it, with the important lines lit

Writing a lesson is plain Python. See docs/WRITING_LESSONS.md, or the example in paths/.
"""
import datetime
import importlib.util
import inspect
import json
import math
import os
import re
import time
import types

import numpy as np

from . import data, ui
from .ui import C, TextInput, box, hbar, heat, line_chart, panel
from .ui import style as S
from .widgets import View, hexdump, put_tokens

PROGRESS = os.path.join(data.MODELS, "progress.json")
OLD_JOURNEY = os.path.join(data.MODELS, "journey.json")


# ============================================================ progress, XP, badges
def _today():
    return datetime.date.today().isoformat()


def load_progress():
    try:
        with open(PROGRESS) as f:
            p = json.load(f)
    except (OSError, ValueError):
        p = {}
    p.setdefault("steps", {})
    p.setdefault("n", {})
    p.setdefault("xp", 0)
    p.setdefault("days", [])
    p.setdefault("badges", [])
    p.setdefault("runs", 0)
    if not p.get("migrated") and os.path.exists(OLD_JOURNEY):      # progress from the first journey
        try:
            with open(OLD_JOURNEY) as f:
                old = json.load(f)
            for k, v in old.items():
                key = "ai/" + k.replace("#n", "")
                if k.endswith("#n"):
                    p["n"][key] = v
                else:
                    p["steps"][key] = v
                    p["xp"] += 10 * len(v)
        except (OSError, ValueError):
            pass
        p["migrated"] = True
    return p


def save_progress(p):
    os.makedirs(data.MODELS, exist_ok=True)
    tmp = PROGRESS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(p, f)
    os.replace(tmp, PROGRESS)


BADGES = {
    "first-step": ("First step", "opened your first lesson"),
    "experimenter": ("Experimenter", "ran 10 experiments"),
    "scientist": ("Scientist", "ran 50 experiments"),
    "streak-3": ("On a roll", "learned 3 days in a row"),
    "streak-7": ("Habit", "learned 7 days in a row"),
    "chapter": ("Chapter one", "finished a whole chapter"),
    "ai": ("Model maker", "finished AI from scratch"),
    "ml": ("Model zoo keeper", "finished Machine learning"),
    "net": ("Packet whisperer", "finished Networking"),
    "sec": ("White hat", "finished Cybersecurity"),
    "sys": ("Bare metal", "finished How computers work"),
    "devops": ("Pager-proof", "finished DevOps"),
    "ship": ("Shipper", "finished Ship it"),
    "chain": ("Block builder", "finished Blockchain"),
    "game": ("Game master", "finished Game AI"),
    "vec": ("Nearest neighbour", "finished Vector databases"),
    "cracker": ("Hash cracker", "cracked a password hash"),
    "miner": ("Miner", "mined a block with proof of work"),
    "trainer": ("Coach", "trained an AI to play your game"),
}


def level_of(xp):
    lvl = int(math.sqrt(max(0, xp) / 60)) + 1
    lo, hi = 60 * (lvl - 1) ** 2, 60 * lvl ** 2
    return lvl, (xp - lo) / max(1, hi - lo), hi - xp


def streak(days):
    if not days:
        return 0
    s = set(days)
    d = datetime.date.today()
    if d.isoformat() not in s:
        d -= datetime.timedelta(days=1)
    n = 0
    while d.isoformat() in s:
        n += 1
        d -= datetime.timedelta(days=1)
    return n


def award(app, xp=0, badge=None, run=False):
    """Add XP / a badge / an experiment run; toast anything new."""
    p = load_progress()
    p["xp"] += xp
    if _today() not in p["days"]:
        p["days"].append(_today())
    gives = [badge] if badge else []
    if run:
        p["runs"] += 1
        if p["runs"] >= 10:
            gives.append("experimenter")
        if p["runs"] >= 50:
            gives.append("scientist")
    st = streak(p["days"])
    if st >= 3:
        gives.append("streak-3")
    if st >= 7:
        gives.append("streak-7")
    for b in gives:
        _give(app, p, b)
    save_progress(p)


def _give(app, p, b):
    if b and b not in p["badges"] and b in BADGES:
        p["badges"].append(b)
        p["xp"] += 50
        if app:
            app.toast(f"badge unlocked: {BADGES[b][0]} · {BADGES[b][1]}", C["yellow"])


# ============================================================ code panel
KW = set("def return for in if else elif while import from class with as not and or None True False "
         "lambda yield try except finally break continue pass raise global is del".split())
TOK = re.compile(r"(#.*$)|(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')|(\b\d+\.?\d*(?:e-?\d+)?\b)"
                 r"|(\b[A-Za-z_]\w*\b)|(\s+)|(.)")
_src = {}


def source(obj):
    key = id(obj)
    if key not in _src:
        lines, start = inspect.getsourcelines(obj)
        lines = [ln.rstrip("\n") for ln in lines]
        ind = min((len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()), default=0)
        lines = [ln[ind:] for ln in lines]
        try:
            fn = os.path.relpath(inspect.getsourcefile(obj), data.ROOT)
        except (TypeError, ValueError):
            fn = "?"
        _src[key] = (lines, start, fn, getattr(obj, "__qualname__", ""))
    return _src[key]


def draw_code(cv, x, y, w, h, obj, marks, scroll, accent):
    lines, start, fn, name = source(obj)
    ix, iy, iw, ih = panel(cv, x, y, w, h, f"The code · {name}", accent, False, right=fn)
    hl = [i for i, ln in enumerate(lines) if any(m in ln for m in marks)]
    first = hl[0] if hl else 0
    top = max(0, min(first - ih // 4 + scroll, len(lines) - ih))
    for k in range(ih):
        i = top + k
        if i >= len(lines):
            break
        on = i in hl
        bg = C["sel"] if on else None
        cv.put(ix - 1, iy + k, "▶" if on else " ", S(C["magenta"], bold=True))
        cv.put(ix, iy + k, f"{start + i:>4} ", S(C["dim"] if on else C["faint"], bg))
        cx = ix + 5
        prev = ""
        for m in TOK.finditer(lines[i]):
            t = m.group(0)
            if m.group(1):
                col = (110, 160, 110)
            elif m.group(2):
                col = C["yellow"]
            elif m.group(3):
                col = C["cyan"]
            elif m.group(4):
                col = C["purple"] if t in KW else (C["blue"] if prev in ("def", "class") else C["text"])
            else:
                col = C["sub"]
            if t.strip():
                prev = t
            if cx >= ix + iw:
                break
            cx = cv.put(cx, iy + k, t[: ix + iw - cx], S(col, bg, bold=on and bool(m.group(4))))
        if on and cx < ix + iw:
            cv.put(cx, iy + k, " " * (ix + iw - cx), S(None, bg))


# ============================================================ drawing helpers for lessons
def strip_vals(cv, x, y, vals, w, lo=None, hi=None):
    vals = np.asarray(vals, dtype=float)[:w]
    m = float(np.abs(vals).max()) if len(vals) else 1.0
    m = m or 1.0
    ui.heat_strip(cv, x, y, list(vals), -m if lo is None else lo, m if hi is None else hi)


def kv(cv, x, y, pairs, w=None):
    for k, (a, b) in enumerate(pairs):
        cv.segs(x, y + k, [(f"{a:<18}", S(C["sub"])), (str(b), S(C["text"], bold=True))], w)


def para(cv, x, y, w, text, st=None, maxl=99):
    lines = ui.wrap(text, w)[:maxl]
    for k, ln in enumerate(lines):
        cv.put(x, y + k, ln, st or S(C["sub"]))
    return len(lines)


COLORS = {"text": C["text"], "sub": C["sub"], "dim": C["dim"], "good": C["green"], "warn": C["yellow"],
          "bad": C["red"], "cyan": C["cyan"], "magenta": C["magenta"], "purple": C["purple"],
          "orange": C["orange"], "blue": C["blue"], "pink": C["pink"], "yellow": C["yellow"],
          "red": C["red"], "green": C["green"], "lime": C["lime"]}


def _col(c):
    return COLORS.get(c, c) if isinstance(c, str) else c


class R:
    """
    A result to show in the live panel, built by chaining:

        return (R().text("Hashes are one-way.")
                   .kv("SHA-256", digest)
                   .bar("speed", 0.7, "1.2M hashes/s")
                   .chart([(times, "cyan")]))
    """
    def __init__(self):
        self.items = []

    def _add(self, *it):
        self.items.append(it)
        return self

    def text(self, s, color="sub", bold=False):
        return self._add("text", str(s), color, bold)

    def note(self, s):
        return self.text(s, "dim")

    def good(self, s):
        return self.text(s, "good", True)

    def warn(self, s):
        return self.text(s, "warn", True)

    def bad(self, s):
        return self.text(s, "bad", True)

    def title(self, s, color="text"):
        return self._add("title", str(s), color)

    def kv(self, label, value, color="text"):
        return self._add("kv", str(label), str(value), color)

    def bar(self, label, frac, right="", colors=None, lw=16):
        return self._add("bar", str(label), float(frac if frac == frac else 0), str(right), colors, lw)

    def chart(self, series, h=8, lo=None, hi=None, xmax=None):
        return self._add("chart", series, h, lo, hi, xmax)

    def table(self, headers, rows, widths=None):
        return self._add("table", headers, rows, widths)

    def tokens(self, toks, lines=2):
        return self._add("tokens", list(toks), lines)

    def hex(self, raw, spans=(), palette=None, rows=4):
        return self._add("hex", bytes(raw), list(spans), palette or {}, rows)

    def strip(self, label, vals):
        return self._add("strip", str(label), np.asarray(vals, dtype=float))

    def code(self, text, color="yellow"):
        for ln in str(text).split("\n"):
            self._add("mono", ln, color)
        return self

    def lines(self, segs_lines):
        """Raw lines of [(text, color), ...] for boards, diagrams, ASCII art."""
        for segs in segs_lines:
            self._add("segs", segs)
        return self

    def gap(self, n=1):
        return self._add("gap", n)


def render(cv, x, y, w, h, r):
    yy, end = y, y + h
    for it in r.items:
        if yy >= end:
            break
        kind = it[0]
        if kind == "text":
            for ln in ui.wrap(it[1], w):
                if yy >= end:
                    break
                cv.put(x, yy, ln, S(_col(it[2]), bold=it[3]))
                yy += 1
        elif kind == "title":
            cv.clip(x, yy, it[1], S(_col(it[2]), bold=True), w)
            yy += 1
        elif kind == "kv":
            cv.put(x, yy, f"{it[1][:19]:<20}", S(C["sub"]))
            cv.clip(x + 20, yy, it[2], S(_col(it[3]), bold=True), w - 20)
            yy += 1
        elif kind == "bar":
            label, frac, right, colors, lw = it[1:]
            colors = [_col(c) for c in colors] if colors else ui.NEON
            cv.clip(x, yy, label, S(C["text"]), lw)
            bw = max(4, w - lw - 2 - max(len(right), 1) - 1)
            hbar(cv, x + lw + 1, yy, bw, max(0.0, min(1.0, frac)), colors)
            cv.clip(x + lw + 2 + bw, yy, right, S(C["sub"]), w - lw - 2 - bw)
            yy += 1
        elif kind == "chart":
            series, ch, lo, hi, xmax = it[1:]
            ch = min(ch, end - yy)
            if ch >= 2:
                ser = [(s[0], _col(s[1])) + tuple(s[2:]) for s in series]
                line_chart(cv, x, yy, w, ch, ser, lo, hi, xmax=xmax)
            yy += ch
        elif kind == "table":
            headers, rows, widths = it[1:]
            n = len(headers)
            widths = widths or [max(4, (w - n) // n)] * n
            cx = x
            for hd, wd in zip(headers, widths):
                cv.clip(cx, yy, hd, S(C["dim"]), wd)
                cx += wd + 1
            yy += 1
            for row in rows:
                if yy >= end:
                    break
                cx = x
                for cell, wd in zip(row, widths):
                    txt, col = (cell if isinstance(cell, tuple) else (cell, "text"))
                    cv.clip(cx, yy, str(txt), S(_col(col)), wd)
                    cx += wd + 1
                yy += 1
        elif kind == "tokens":
            yy += put_tokens(cv, x, yy, w, it[1], it[2])
        elif kind == "hex":
            raw, spans, pal, rows = it[1:]
            rows = min(rows, end - yy)
            hexdump(cv, x, yy, w, rows, raw, spans, pal)
            yy += rows
        elif kind == "strip":
            cv.clip(x, yy, it[1], S(C["sub"]), 14)
            strip_vals(cv, x + 15, yy, it[2], w - 15)
            yy += 1
        elif kind == "mono":
            cv.clip(x, yy, it[1], S(_col(it[2])), w)
            yy += 1
        elif kind == "segs":
            cx = x
            for t, c in it[1]:
                if isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], (tuple, type(None))):
                    st = S(c[0], c[1])
                else:
                    st = S(_col(c))
                cx = cv.put(cx, yy, t[: max(0, x + w - cx)], st)
            yy += 1
        elif kind == "gap":
            yy += it[1]
    return yy - y


# ============================================================ structure
class Step:
    def __init__(self, title, lesson="", code=None, marks=(), draw=None, action=None, label=None,
                 enter=None, inp=None, keys=None, update=None, view=None, act=None, hint=None, xp=10):
        self.title, self.lesson, self.code, self.marks = title, lesson, code, marks
        self.draw_fn, self.action, self.label, self.enter = draw, action or act, label, enter
        self.inp, self.keys, self.update, self.view = inp, keys, update, view
        self.hint = hint or []
        self.xp = xp


class Chapter:
    def __init__(self, cid, title, tagline, accent, build, needs=None, n=0):
        self.cid, self.title, self.tagline, self.accent, self.n = cid, title, tagline, accent, n
        self.build, self.needs = build, needs or (lambda app: None)


class Path:
    def __init__(self, pid, title, icon, accent, tagline, chapters, blurb=""):
        self.pid, self.title, self.icon, self.accent = pid, title, icon, accent
        self.tagline, self.chapters, self.blurb = tagline, chapters, blurb

    def counts(self, prog=None):
        prog = prog or load_progress()
        done = total = 0
        for ch in self.chapters:
            key = f"{self.pid}/{ch.cid}"
            n = prog["n"].get(key) or ch.n
            total += n
            done += min(n, len(prog["steps"].get(key, [])))
        return done, total


PATHS = []


def register(path):
    PATHS[:] = [p for p in PATHS if p.pid != path.pid] + [path]
    return path


def load_plugins(folder):
    """Any .py file in folder that defines PATH = learn.Path(...) becomes a path."""
    errors = []
    if not os.path.isdir(folder):
        return errors
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"tlm_plugin_{fn[:-3]}", os.path.join(folder, fn))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if isinstance(getattr(mod, "PATH", None), Path):
                register(mod.PATH)
        except Exception as e:
            errors.append(f"{fn}: {type(e).__name__}: {e}")
    return errors


# ============================================================ views
class PathView(View):
    animating = True

    def __init__(self, app, path):
        super().__init__(app)
        self.path = path
        self.title = path.title.lower()
        self.sel = 0
        self.enter()

    def enter(self):
        self.prog = load_progress()
        for i, ch in enumerate(self.path.chapters):
            key = f"{self.path.pid}/{ch.cid}"
            if len(self.prog["steps"].get(key, [])) < (self.prog["n"].get(key) or ch.n or 1):
                self.sel = i
                break

    def draw(self, cv, x, y, w, h):
        p = self.path
        t = time.time()
        title = " ".join(p.title.upper())
        ui.grad_text(cv, x + max(0, (w - len(title)) // 2), y + 1, title, [p.accent, C["pink"], p.accent],
                     round(t * 0.1 % 1, 1))
        sub = p.tagline
        cv.clip(x + max(0, (w - len(sub)) // 2), y + 2, sub, S(C["dim"]), w)
        cw = min(104, w - 4)
        cx = x + (w - cw) // 2
        yy = y + 4
        if p.blurb and h > 6 + 3 * len(p.chapters):
            n = para(cv, cx + 2, yy, cw - 4, p.blurb, S(C["sub"]), 3)
            yy += n + 1
        rows_fit = max(1, (y + h - yy) // 3)
        top = max(0, min(self.sel - rows_fit + 1, len(p.chapters) - rows_fit))
        for i, ch in enumerate(p.chapters[top:top + rows_fit], start=top):
            sel = i == self.sel
            key = f"{p.pid}/{ch.cid}"
            done = self.prog["steps"].get(key, [])
            total = self.prog["n"].get(key) or ch.n or 1
            frac = min(1.0, len(done) / total)
            need = ch.needs(self.app)
            col = ch.accent
            bg = C["sel"] if sel else None
            box(cv, cx, yy, cw, 3, col if sel else C["faint"], None, kind=ui.HEAVY if sel else ui.ROUND, bg=bg)
            badge = "✓" if frac >= 1 else str(i + 1)
            cv.put(cx + 2, yy + 1, f" {badge:>2} ", S(C["panel"], col, bold=True))
            cv.put(cx + 8, yy + 1, ch.title, S(C["text"] if sel else C["sub"], bg, bold=True))
            cv.clip(cx + 10 + len(ch.title), yy + 1, "· " + ch.tagline, S(C["dim"], bg), cw - 38 - len(ch.title))
            if need:
                cv.clip(cx + cw - 30, yy + 1, "○ " + need, S(C["yellow"], bg), 28)
            else:
                hbar(cv, cx + cw - 24, yy + 1, 14, frac, [ui.dimmed(col, 0.6), col], bg=bg)
                cv.put(cx + cw - 9, yy + 1, f"{min(len(done), total)}/{total}".rjust(6), S(C["sub"], bg))
            yy += 3

    def key(self, k):
        n = len(self.path.chapters)
        if k in ("up", "k"):
            self.sel = (self.sel - 1) % n
        elif k in ("down", "j"):
            self.sel = (self.sel + 1) % n
        elif k in [str(i) for i in range(1, min(10, n + 1))]:
            self.sel = int(k) - 1
            self.open()
        elif k == "enter":
            self.open()
        elif k in ("esc", "q"):
            self.app.pop()

    def open(self):
        ch = self.path.chapters[self.sel]
        need = ch.needs(self.app)
        if need:
            self.app.toast(need, C["yellow"])
            return
        self.app.open_chapter(self.sel, self.path)

    def hints(self):
        return [("↑↓", "choose"), ("enter", "open chapter"), ("1-9", "jump"), ("esc", "back")]


class ChapterView(View):
    animating = True

    def __init__(self, app, i, path):
        super().__init__(app)
        self.path, self.ci = path, i
        self.ch = path.chapters[i]
        self.key_ = f"{path.pid}/{self.ch.cid}"
        self.title = f"chapter {i + 1}"
        self.steps = self.ch.build(app)
        prog = load_progress()
        done = set(prog["steps"].get(self.key_, []))
        prog["n"][self.key_] = len(self.steps)
        save_progress(prog)
        self.i = next((k for k in range(len(self.steps)) if k not in done), 0)
        self.scroll, self.wide = 0, False
        self.running, self.run_t0 = None, 0
        if not prog["badges"]:
            award(app, 0, "first-step")
        self.mark()

    # ---------------------------------------------------- progress
    def mark(self):
        prog = load_progress()
        done = set(prog["steps"].get(self.key_, []))
        if self.i in done:
            return
        done.add(self.i)
        prog["steps"][self.key_] = sorted(done)
        save_progress(prog)
        xp = self.step().xp
        badge = None
        if len(done) == len(self.steps):
            xp += 100
            self.app.toast(f"chapter complete: {self.ch.title} ✓  +100 XP", C["green"])
            badge = "chapter"
            d, t = self.path.counts()
            if d >= t:
                xp += 500
                badge = self.path.pid if self.path.pid in BADGES else "chapter"
                self.app.toast(f"PATH COMPLETE: {self.path.title} ★  +500 XP", C["pink"])
                self.app.write_certificate(self.path)
        award(self.app, xp, badge)

    def step(self):
        return self.steps[self.i]

    # ---------------------------------------------------- running experiments
    def start(self):
        st = self.step()
        if not st.action:
            return
        if self.running:
            self.stop()
            return
        try:
            res = st.action()
        except Exception as e:
            self.app.toast(f"{type(e).__name__}: {e}"[:110], C["red"])
            return
        award(self.app, 15, run=True)
        if isinstance(res, types.GeneratorType):
            self.running, self.run_t0 = res, time.time()

    def stop(self):
        if self.running:
            try:
                self.running.close()
            except Exception:
                pass
            self.running = None

    def update(self):
        st = self.step()
        if st.update:
            st.update()
        if self.running:
            end = time.time() + 0.12
            try:
                while time.time() < end:
                    next(self.running)
            except StopIteration:
                self.running = None
            except Exception as e:
                self.running = None
                self.app.toast(f"{type(e).__name__}: {e}"[:110], C["red"])

    # ---------------------------------------------------- drawing
    def draw(self, cv, x, y, w, h):
        st = self.step()
        acc = self.ch.accent
        cv.put(x + 2, y, f" {self.path.icon} CH {self.ci + 1} ", S(C["panel"], acc, bold=True))
        cx = cv.put(x + 12, y, self.ch.title, S(C["text"], bold=True))
        cx += 3
        for k in range(len(self.steps)):
            cx = cv.put(cx, y, "●" if k == self.i else ("◉" if k < self.i else "○"),
                        S(acc if k <= self.i else C["faint"], bold=k == self.i)) + 1
        tail = f"step {self.i + 1}/{len(self.steps)} · {st.title}"
        if self.running:
            tail = f"{ui.spinner()} running {time.time() - self.run_t0:4.0f}s · " + tail
        cv.clip(cx + 2, y, tail, S(C["yellow"] if self.running else C["sub"]), w - cx - 3)
        code_w = 0 if st.code is None else (w - 4 if self.wide else max(44, int(w * 0.42)))
        left_w = w - 2 if (self.wide or not st.code) else w - code_w - 3
        if not self.wide:
            lesson = ui.wrap(st.lesson, left_w - 4) if st.lesson else []
            lh = len(lesson) + 2 if lesson else 0
            if lh:
                ix, iy, iw, ih = panel(cv, x + 1, y + 2, left_w, lh, st.title, acc, True)
                for k, ln in enumerate(lesson):
                    cv.put(ix, iy + k, ln, S(C["text"]))
            dy = y + 2 + lh
            label = getattr(self.ch, "live_label", None) or "Live · computed on your Pi right now"
            ix, iy, iw, ih = panel(cv, x + 1, dy, left_w, h - 2 - lh, label, acc, not lh)
            try:
                inp = st.inp if isinstance(st.inp, TextInput) else None
                if inp is not None:
                    inp.draw(cv, ix, iy, iw, True, acc, "›")
                    iy, ih = iy + 2, ih - 2
                if st.view:
                    render(cv, ix, iy, iw, ih, st.view())
                elif st.draw_fn:
                    st.draw_fn(cv, ix, iy, iw, ih)
            except Exception as e:
                para(cv, ix, iy, iw, f"✗ {type(e).__name__}: {e}", S(C["red"]))
        if st.code:
            cx_ = x + 1 if self.wide else x + left_w + 2
            draw_code(cv, cx_, y + 2, code_w, h - 2, st.code, st.marks, self.scroll, acc)

    # ---------------------------------------------------- keys
    def _find_input(self, st):
        if isinstance(st.inp, TextInput):
            return st.inp
        fn = st.draw_fn
        for cell in (getattr(fn, "__closure__", None) or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if isinstance(v, dict) and isinstance(v.get(st.inp), TextInput):
                return v[st.inp]
            if isinstance(v, TextInput):
                return v
        return None

    def key(self, k):
        st = self.step()
        if k == "enter":
            self.start()
            return
        if st.inp and isinstance(k, str) and (len(k) == 1 or k == "backspace"):
            target = self._find_input(st)
            if target is not None:
                target.key(k)
                return
        if st.keys and isinstance(k, str):
            try:
                if st.keys(k):
                    return
            except Exception as e:
                self.app.toast(f"{type(e).__name__}: {e}"[:110], C["red"])
                return
        if k in ("right", "n", " "):
            if self.i < len(self.steps) - 1:
                self.stop()
                self.i += 1
                self.scroll = 0
                self.mark()
            else:
                self.app.toast(f"end of chapter {self.ci + 1} · esc for the chapter list", self.ch.accent)
        elif k in ("left", "p"):
            if self.i > 0:
                self.stop()
                self.i -= 1
                self.scroll = 0
        elif k == "pgdn":
            self.scroll += 6
        elif k == "pgup":
            self.scroll -= 6
        elif k == "c":
            self.wide = not self.wide
        elif k in ("esc", "q"):
            self.stop()
            for s_ in self.steps:
                if hasattr(s_, "cleanup"):
                    try:
                        s_.cleanup()
                    except Exception:
                        pass
            self.app.pop()

    def hints(self):
        st = self.step()
        h = [("←→", "steps")]
        if st.action:
            h.append(("enter", "stop" if self.running else (st.label or "run it")))
        if st.inp:
            h.append(("type", "edit"))
        legacy = {"gpt": [("l/h", "layer/head"), ("m", "model")], "gen": [("t/g", "temp")]}
        if st.keys and not st.hint:
            h += legacy.get(self.ch.cid, [])
            if self.ch.cid == "gpt" and st.title.startswith("One step"):
                h.append(("a", "ten steps"))
        h += st.hint
        h += [("pgup/dn", "code"), ("c", "wide code"), ("esc", "chapters")]
        return h
