"""tlm.widgets - shared pieces of the lab's screens: views, background jobs, drawing helpers."""
import time

from . import gpt, ui
from .ui import C, box
from .ui import style as S


def tdisp(t):
    return t.replace("\n", "⏎").replace("\t", "⇥").replace("\r", "␍")


def cdisp(t):
    return tdisp(t).replace(" ", "·")


def put_tokens(cv, x, y, w, toks, max_lines=3, colors=None):
    """Draw tokens as colored chips with wrapping. Returns lines used."""
    colors = colors or ui.CHIP_COLORS
    cx, cy, line = x, y, 0
    for i, t in enumerate(toks):
        s = cdisp(t)
        if cx + len(s) > x + w:
            line += 1
            if line >= max_lines:
                cv.put(cx, cy, "…", S(C["dim"]))
                return line
            cx, cy = x, cy + 1
        bg = colors[i % len(colors)]
        cv.put(cx, cy, s, S(C["text"], bg, bold=True))
        cx += len(s)
    return line + 1


def tabs(cv, x, y, names, active, accent):
    for i, n in enumerate(names):
        label = f" {n} "
        if i == active:
            x = cv.put(x, y, label, S(C["panel"], accent, bold=True))
        else:
            x = cv.put(x, y, label, S(C["sub"], C["bar"]))
        x += 1
    cv.put(x + 1, y, "tab ⇥ switch", S(C["faint"]))


def center(cv, x, w, y, text, st):
    cv.put(x + max(0, (w - len(text)) // 2), y, text, st)


def card(cv, x, y, w, lines, accent, title):
    """A centred explainer card: lines = [(text, style)] or str."""
    h = len(lines) + 4
    box(cv, x, y, w, h, accent, None, kind=ui.ROUND)
    cv.put(x + 2, y, f" ◆ {title} ", S(accent, bold=True))
    for i, ln in enumerate(lines):
        if isinstance(ln, str):
            cv.clip(x + 3, y + 2 + i, ln, S(C["text"]), w - 6)
        else:
            cv.segs(x + 3, y + 2 + i, ln, w - 6)
    return h


def selector(label, value, accent):
    return [(f"{label} ", S(C["sub"])), ("◀ ", S(C["dim"])), (f"{value}", S(accent, bold=True)),
            (" ▶", S(C["dim"]))]


# ============================================================ background jobs
class Job:
    kind = "job"

    def __init__(self, app, label):
        self.app, self.label = app, label
        self.done, self.error, self.state = False, None, {}
        self.t0 = time.time()

    @property
    def progress(self):
        return 0.0

    def tick(self, budget):
        pass

    def stop(self):
        self.done = True


class GenJob(Job):
    """Runs a generator a slice at a time, so the screen stays live."""
    def __init__(self, app, kind, label, gen, on_done=None, on_stop=None, progress=None):
        super().__init__(app, label)
        self.kind, self.gen, self.on_done, self.on_stop = kind, gen, on_done, on_stop
        self._progress = progress or (lambda s: 0.0)

    @property
    def progress(self):
        return self._progress(self.state) if self.state else 0.0

    def tick(self, budget):
        end = time.time() + budget
        try:
            while time.time() < end and not self.done:
                self.state = next(self.gen)
                if self.state.get("done") is True or self.state.get("stage") == "ready":
                    self.finish()
        except StopIteration:
            self.finish()
        except Exception as e:  # keep the lab alive, show the problem
            self.error, self.done = f"{type(e).__name__}: {e}", True
            self.app.toast(f"{self.label} failed: {e}", C["red"])

    def finish(self):
        if not self.done:
            self.done = True
            if self.on_done:
                self.on_done(self.state)

    def stop(self):
        if not self.done:
            self.done = True
            if self.on_stop:
                self.on_stop(self.state)
            try:
                self.gen.close()
            except Exception:
                pass


class GPTJob(Job):
    kind = "gpt"

    def __init__(self, app, focus, preset, steps, resume, init_embed):
        super().__init__(app, "transformer")
        self.tr = gpt.Trainer(focus, preset, steps, resume=resume, init_embed=init_embed)
        self.eval_every = 50
        self.sample, self.first_sample = "", ""
        self.step_ms = None
        self.first_sample = self.tr.sample(40, 0.8)

    @property
    def progress(self):
        return self.tr.step_i / max(1, self.tr.steps)

    def tick(self, budget):
        end = time.time() + budget
        while not self.done:
            t = time.time()
            self.tr.step()
            ms = (time.time() - t) * 1000
            self.step_ms = ms if self.step_ms is None else 0.9 * self.step_ms + 0.1 * ms
            if self.tr.step_i % self.eval_every == 0 or self.tr.step_i >= self.tr.steps:
                self.tr.evaluate()
                self.sample = self.tr.sample(48, 0.8)
            if self.tr.step_i >= self.tr.steps:
                self.done = True
                self.app.toast(f"transformer trained · best val loss {self.tr.best:.3f}", C["green"])
            if time.time() > end:
                break

    def stop(self):
        if not self.done:
            self.done = True
            if not self.tr.vals and self.tr.step_i > 0:
                self.tr.evaluate()
            self.app.toast("training stopped · best model kept", C["yellow"])


# ============================================================ views
class View:
    title = ""
    animating = False

    def __init__(self, app):
        self.app = app

    def enter(self):
        pass

    def update(self):
        pass

    def draw(self, cv, x, y, w, h):
        pass

    def key(self, k):
        if k in ("esc", "q"):
            self.app.pop()

    def hints(self):
        return [("esc", "back")]


class TabView(View):
    tab_names = []
    accent = C["cyan"]

    def __init__(self, app):
        super().__init__(app)
        self.tab = 0

    def key(self, k):
        if k == "tab":
            self.tab = (self.tab + 1) % len(self.tab_names)
            self.on_tab()
        elif k == "btab":
            self.tab = (self.tab - 1) % len(self.tab_names)
            self.on_tab()
        else:
            return False
        return True

    def on_tab(self):
        pass


def hexdump(cv, x, y, w, h, raw, spans, palette):
    group = [None] * len(raw)
    for a, b, _, _, g in spans:
        for i in range(a, min(b, len(raw))):
            group[i] = g
    per = 16 if w >= 71 else 8
    for r in range(0, len(raw), per):
        yy = y + r // per
        if yy >= y + h:
            cv.put(x + w - 9, yy - 1, " … more", S(C["dim"]))
            break
        cx = cv.put(x, yy, f"{r:04x}  ", S(C["faint"]))
        asc = []
        for i in range(r, min(r + per, len(raw))):
            col = palette.get(group[i], C["sub"])
            cx = cv.put(cx, yy, f"{raw[i]:02x} ", S(col))
            asc.append((chr(raw[i]) if 32 <= raw[i] < 127 else "·", col))
        cx = x + 6 + per * 3 + 1
        for ch, col in asc:
            cx = cv.put(cx, yy, ch, S(col))


DNS_COLORS = {"header": C["cyan"], "name": C["green"], "question": C["yellow"], "rr": C["purple"],
              "data": C["magenta"]}
