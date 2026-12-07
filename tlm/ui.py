"""
tlm.ui - a small full-screen terminal UI toolkit. Pure Python, no dependencies.

Works over SSH on a Raspberry Pi and in Windows Terminal.
  Canvas   - a grid of (character, style) cells you draw into
  Screen   - owns the terminal: alternate screen, raw keys, diff-based redraw
  Keys     - cross-platform key reader (arrows, enter, esc, ...)
  helpers  - boxes, gradient text, smooth bars, braille charts, heatmaps
"""
import math
import os
import shutil
import sys
import time

WIN = os.name == "nt"
if WIN:
    import msvcrt
    os.system("")  # turns on ANSI escape handling in older Windows consoles
else:
    import select
    import termios
    import tty


# ------------------------------------------------------------------ color
def _truecolor():
    mode = os.environ.get("TLM_COLORS", "").lower()
    if mode in ("256", "8bit"):
        return False
    if mode in ("truecolor", "24bit", "rgb"):
        return True
    return (os.environ.get("COLORTERM", "") in ("truecolor", "24bit")
            or "WT_SESSION" in os.environ)


TRUECOLOR = _truecolor()


def _to256(r, g, b):
    if abs(r - g) < 12 and abs(g - b) < 12:
        if r < 8:
            return 16
        if r > 246:
            return 231
        return 232 + min(23, round((r - 8) / 238 * 23))
    return 16 + 36 * round(r / 255 * 5) + 6 * round(g / 255 * 5) + round(b / 255 * 5)


BOLD, DIM, ITALIC, UNDER, REVERSE = 1, 2, 4, 8, 16
_SGR = {}


def style(fg=None, bg=None, bold=False, dim=False, italic=False, under=False):
    a = (BOLD if bold else 0) | (DIM if dim else 0) | (ITALIC if italic else 0) | (UNDER if under else 0)
    return (fg, bg, a)


NORMAL = (None, None, 0)


def sgr(st):
    s = _SGR.get(st)
    if s is not None:
        return s
    fg, bg, a = st
    parts = ["0"]
    if a & BOLD:
        parts.append("1")
    if a & DIM:
        parts.append("2")
    if a & ITALIC:
        parts.append("3")
    if a & UNDER:
        parts.append("4")
    if a & REVERSE:
        parts.append("7")
    if fg is not None:
        parts.append("38;2;%d;%d;%d" % fg if TRUECOLOR else "38;5;%d" % _to256(*fg))
    if bg is not None:
        parts.append("48;2;%d;%d;%d" % bg if TRUECOLOR else "48;5;%d" % _to256(*bg))
    s = "\x1b[" + ";".join(parts) + "m"
    _SGR[st] = s
    return s


def lerp(c1, c2, t):
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return (int(c1[0] + (c2[0] - c1[0]) * t), int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t))


def grad(colors, t):
    """Color at position t (0..1) along a list of colors."""
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    if len(colors) == 1:
        return colors[0]
    f = t * (len(colors) - 1)
    i = min(int(f), len(colors) - 2)
    return lerp(colors[i], colors[i + 1], f - i)


def dimmed(c, k=0.45):
    return (int(c[0] * k), int(c[1] * k), int(c[2] * k))


# The lab palette
C = dict(
    text=(222, 222, 238), sub=(150, 150, 178), dim=(96, 96, 124), faint=(58, 58, 82),
    cyan=(0, 224, 255), blue=(70, 130, 255), purple=(150, 95, 255), magenta=(255, 60, 190),
    pink=(255, 120, 200), green=(40, 240, 150), lime=(170, 255, 90), yellow=(255, 215, 50),
    orange=(255, 150, 40), red=(255, 75, 95),
    bar=(24, 20, 44), bar2=(34, 28, 62), sel=(46, 34, 92), panel=(16, 14, 30),
)
NEON = [C["cyan"], C["blue"], C["purple"], C["magenta"]]
SUNSET = [C["purple"], C["magenta"], C["orange"], C["yellow"]]
AURORA = [C["green"], C["cyan"], C["blue"], C["purple"]]
HEAT = [(16, 14, 30), (50, 20, 90), (120, 30, 130), (200, 50, 110), (250, 110, 60),
        (255, 190, 60), (255, 245, 170)]
CHIP_COLORS = [(64, 46, 140), (20, 92, 120), (120, 40, 100), (30, 100, 70), (125, 80, 20),
               (90, 40, 140), (20, 70, 140), (130, 50, 60)]


def heat(t):
    return grad(HEAT, t)


# ------------------------------------------------------------------ canvas
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ch = [[" "] * w for _ in range(h)]
        self.st = [[NORMAL] * w for _ in range(h)]

    def put(self, x, y, s, st=NORMAL):
        st = st or NORMAL
        if 0 <= y < self.h:
            row_c, row_s, w = self.ch[y], self.st[y], self.w
            for i, c in enumerate(s):
                xx = x + i
                if 0 <= xx < w:
                    row_c[xx] = c
                    row_s[xx] = st
        return x + len(s)

    def clip(self, x, y, s, st, maxw):
        """Put text, cut with an ellipsis if longer than maxw."""
        if maxw <= 0:
            return x
        if len(s) > maxw:
            s = s[: max(0, maxw - 1)] + "…"
        return self.put(x, y, s, st)

    def segs(self, x, y, segments, maxw=None):
        end = x + (maxw if maxw is not None else self.w)
        for text, st in segments:
            if x >= end:
                break
            x = self.put(x, y, text[: end - x], st)
        return x

    def fill(self, x, y, w, h, ch=" ", st=NORMAL):
        for yy in range(y, y + h):
            self.put(x, yy, ch * w, st)

    def tint(self, x, y, w, h, bg):
        """Set the background of an area, keeping what is drawn in it."""
        for yy in range(max(0, y), min(self.h, y + h)):
            row = self.st[yy]
            for xx in range(max(0, x), min(self.w, x + w)):
                fg, _, a = row[xx]
                row[xx] = (fg, bg, a)

    def get(self, x, y):
        return self.ch[y][x], self.st[y][x]


ROUND = "╭╮╰╯─│"
HEAVY = "┏┓┗┛━┃"
DOUBLE = "╔╗╚╝═║"
LIGHT = "┌┐└┘─│"


def box(cv, x, y, w, h, color=None, title=None, title_color=None, kind=ROUND, bg=None,
        right_title=None):
    if w < 2 or h < 2:
        return
    color = color or C["faint"]
    st = style(color, bg)
    tl, tr, bl, br, hz, vt = kind
    cv.put(x, y, tl + hz * (w - 2) + tr, st)
    for yy in range(y + 1, y + h - 1):
        cv.put(x, yy, vt, st)
        cv.put(x + w - 1, yy, vt, st)
        if bg is not None:
            cv.put(x + 1, yy, " " * (w - 2), style(None, bg))
    cv.put(x, y + h - 1, bl + hz * (w - 2) + br, st)
    if title:
        t = " " + title + " "
        cv.clip(x + 2, y, t, style(title_color or C["text"], bg, bold=True), w - 4)
    if right_title:
        t = " " + right_title + " "
        if len(t) < w - 6 - (len(title) + 2 if title else 0):
            cv.put(x + w - 2 - len(t), y, t, style(C["sub"], bg))


def panel(cv, x, y, w, h, title, accent=None, active=False, right=None):
    """A rounded panel with a colored title dot. Returns the inner area."""
    accent = accent or C["cyan"]
    border = accent if active else C["faint"]
    box(cv, x, y, w, h, border, None)
    if title:
        cv.put(x + 2, y, " ◆ ", style(accent, bold=True))
        cv.clip(x + 5, y, title + " ", style(C["text"] if active else C["sub"], bold=True), w - 7)
    if right:
        t = " " + right + " "
        if len(t) < w - len(title or "") - 10:
            cv.put(x + w - 2 - len(t), y, t, style(C["dim"]))
    return x + 2, y + 1, w - 4, h - 2


def grad_text(cv, x, y, text, colors, phase=0.0, bold=True, bg=None, span=None):
    span = span or max(1, len(text))
    for i, ch in enumerate(text):
        t = ((i / span) + phase) % 1.0
        t = 1 - abs(1 - 2 * t)  # ping-pong so the gradient loops smoothly
        cv.put(x + i, y, ch, style(grad(colors, t), bg, bold=bold))
    return x + len(text)


_EIGHTHS = " ▏▎▍▌▋▊▉█"


def hbar(cv, x, y, w, frac, colors=None, empty=None, bg=None):
    """Smooth horizontal bar using 1/8 block characters, with a gradient fill."""
    colors = colors or NEON
    frac = 0.0 if frac != frac else max(0.0, min(1.0, frac))
    cells = frac * w
    full = int(cells)
    for i in range(w):
        col = grad(colors, i / max(1, w - 1))
        if i < full:
            cv.put(x + i, y, "█", style(col, bg))
        elif i == full and cells - full > 0.01:
            cv.put(x + i, y, _EIGHTHS[int((cells - full) * 8)], style(col, empty or bg))
        else:
            cv.put(x + i, y, " " if empty else "·", style(C["faint"], empty or bg))


_SPARK = "▁▂▃▄▅▆▇█"


def spark(cv, x, y, w, vals, colors=None, lo=None, hi=None):
    vals = list(vals)[-w:]
    if not vals:
        return
    lo = min(vals) if lo is None else lo
    hi = max(vals) if hi is None else hi
    span = (hi - lo) or 1.0
    colors = colors or NEON
    for i, v in enumerate(vals):
        t = (v - lo) / span
        cv.put(x + i, y, _SPARK[max(0, min(7, int(t * 7.999)))], style(grad(colors, t)))


_BR = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))  # [row][col]


class Braille:
    """A dot canvas: every terminal cell holds 2x4 dots."""
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.bits = [[0] * w for _ in range(h)]
        self.col = [[None] * w for _ in range(h)]

    def dot(self, px, py, color):
        cx, cy = px // 2, py // 4
        if 0 <= cx < self.w and 0 <= cy < self.h and px >= 0 and py >= 0:
            self.bits[cy][cx] |= _BR[py % 4][px % 2]
            self.col[cy][cx] = color

    def line(self, x0, y0, x1, y1, color):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            self.dot(round(x0 + (x1 - x0) * i / n), round(y0 + (y1 - y0) * i / n), color)

    def blit(self, cv, x, y, default=None):
        for yy in range(self.h):
            for xx in range(self.w):
                b = self.bits[yy][xx]
                if b:
                    cv.put(x + xx, y + yy, chr(0x2800 + b), style(self.col[yy][xx] or default))


def line_chart(cv, x, y, w, h, series, lo=None, hi=None, labels=True, xmax=None):
    """series: list of (values, color) or (values, color, xs). With xs, points are
    placed at xs[i] / xmax across the width (so a chart can fill up as training runs)."""
    allv = [v for s in series for v in s[0] if v == v]
    if not allv or w < 8 or h < 2:
        return
    lo = min(allv) if lo is None else lo
    hi = max(allv) if hi is None else hi
    if hi - lo < 1e-9:
        hi = lo + 1e-3
    lw = 6 if labels else 0
    pw, ph = (w - lw) * 2, h * 4
    br = Braille(w - lw, h)
    for s in series:
        vals, color = s[0], s[1]
        xs = s[2] if len(s) > 2 else None
        pts = []
        for i, v in enumerate(vals):
            if v != v:
                continue
            if xs is not None and xmax:
                px = int(min(1.0, xs[i] / xmax) * (pw - 1))
            else:
                px = int(i / max(1, len(vals) - 1) * (pw - 1))
            py = ph - 1 - int((v - lo) / (hi - lo) * (ph - 1))
            pts.append((px, py))
        for j, (px, py) in enumerate(pts):
            if j:
                br.line(pts[j - 1][0], pts[j - 1][1], px, py, color)
            else:
                br.dot(px, py, color)
    if labels:
        cv.put(x, y, f"{hi:5.2f}", style(C["dim"]))
        cv.put(x, y + h - 1, f"{lo:5.2f}", style(C["dim"]))
        for yy in range(h):
            cv.put(x + 5, y + yy, "┤" if yy in (0, h - 1) else "│", style(C["faint"]))
    br.blit(cv, x + lw, y)


def heat_strip(cv, x, y, vals, lo=None, hi=None, ch="█"):
    if not len(vals):
        return
    lo = min(vals) if lo is None else lo
    hi = max(vals) if hi is None else hi
    span = (hi - lo) or 1.0
    for i, v in enumerate(vals):
        cv.put(x + i, y, ch, style(heat((v - lo) / span)))


def chip(cv, x, y, text, fg, bg):
    return cv.put(x, y, f" {text} ", style(fg, bg, bold=True))


def keyhint(cv, x, y, key, label, bg=None):
    x = cv.put(x, y, f" {key} ", style(C["panel"], C["cyan"], bold=True))
    x = cv.put(x, y, f" {label} ", style(C["sub"], bg))
    return x + 1


def wrap(text, w):
    """Simple word wrap that keeps long words."""
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            if len(line) + len(word) + (1 if line else 0) > w:
                if line:
                    out.append(line)
                while len(word) > w:
                    out.append(word[:w])
                    word = word[w:]
                line = word
            else:
                line = (line + " " + word) if line else word
        out.append(line)
    return out


SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def spinner(t=None):
    return SPINNER[int((t or time.time()) * 12) % len(SPINNER)]


def fmt_time(sec):
    sec = int(max(0, sec))
    if sec >= 3600:
        return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
    return f"{sec // 60}m{sec % 60:02d}s"


def human(n):
    for unit in ("", "K", "M", "G"):
        if abs(n) < 1000:
            return f"{n:.0f}{unit}" if unit == "" else f"{n:.1f}{unit}"
        n /= 1000
    return f"{n:.1f}T"


# ------------------------------------------------------------------ text input
class TextInput:
    def __init__(self, value="", placeholder=""):
        self.value, self.pos, self.placeholder = value, len(value), placeholder

    def set(self, v):
        self.value, self.pos = v, len(v)

    def key(self, k):
        if k == "enter":
            return "submit"
        if k == "esc":
            return "cancel"
        if k == "backspace":
            if self.pos:
                self.value = self.value[: self.pos - 1] + self.value[self.pos:]
                self.pos -= 1
        elif k == "delete":
            self.value = self.value[: self.pos] + self.value[self.pos + 1:]
        elif k == "left":
            self.pos = max(0, self.pos - 1)
        elif k == "right":
            self.pos = min(len(self.value), self.pos + 1)
        elif k == "home":
            self.pos = 0
        elif k == "end":
            self.pos = len(self.value)
        elif isinstance(k, str) and len(k) == 1 and k >= " ":
            self.value = self.value[: self.pos] + k + self.value[self.pos:]
            self.pos += 1
        else:
            return None
        return "edit"

    def draw(self, cv, x, y, w, focused=True, accent=None, label=None):
        accent = accent or C["magenta"]
        if label:
            x = cv.put(x, y, label, style(accent, bold=True)) + 1
            w -= len(label) + 1
        cv.put(x, y, " " * w, style(None, C["bar"]))
        start = max(0, self.pos - w + 2)
        shown = self.value[start: start + w - 1]
        if not self.value and self.placeholder:
            cv.clip(x + 1, y, self.placeholder, style(C["dim"], C["bar"], italic=True), w - 2)
        else:
            cv.put(x + 1, y, shown, style(C["text"], C["bar"]))
        if focused and (time.time() * 2) % 2 < 1.4:
            cx = x + 1 + self.pos - start
            under = self.value[self.pos] if self.pos < len(self.value) else " "
            cv.put(cx, y, under, style(C["panel"], accent))


# ------------------------------------------------------------------ keys
_SEQ = {
    "\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
    "\x1bOA": "up", "\x1bOB": "down", "\x1bOC": "right", "\x1bOD": "left",
    "\x1b[5~": "pgup", "\x1b[6~": "pgdn", "\x1b[H": "home", "\x1b[F": "end",
    "\x1b[1~": "home", "\x1b[4~": "end", "\x1bOH": "home", "\x1bOF": "end",
    "\x1b[3~": "delete", "\x1b[Z": "btab", "\x1b[2~": "insert",
}
_WIN = {"H": "up", "P": "down", "K": "left", "M": "right", "I": "pgup", "Q": "pgdn",
        "G": "home", "O": "end", "S": "delete"}


class Keys:
    def __init__(self):
        self.buf = ""

    def _fill(self, timeout):
        if WIN:
            end = time.time() + timeout
            while True:
                if msvcrt.kbhit():
                    while msvcrt.kbhit():
                        c = msvcrt.getwch()
                        if c in ("\x00", "\xe0"):
                            code = msvcrt.getwch()
                            self.buf += "\x00" + code
                        else:
                            self.buf += c
                    return
                if time.time() >= end:
                    return
                time.sleep(0.01)
        else:
            fd = sys.stdin.fileno()
            r, _, _ = select.select([fd], [], [], timeout)
            if r:
                self.buf += os.read(fd, 4096).decode("utf-8", "ignore")

    def get(self, timeout=0.1):
        if not self.buf:
            self._fill(timeout)
        if not self.buf:
            return None
        b = self.buf
        if b[0] == "\x00" and len(b) > 1:          # windows special key
            self.buf = b[2:]
            return _WIN.get(b[1])
        if b[0] == "\x1b":
            if len(b) == 1 and not WIN:
                self._fill(0.03)
                b = self.buf
            for seq in sorted(_SEQ, key=len, reverse=True):
                if b.startswith(seq):
                    self.buf = b[len(seq):]
                    return _SEQ[seq]
            if len(b) > 1 and b[1] in "[O":         # unknown sequence: swallow it
                i = 2
                while i < len(b) and not (b[i].isalpha() or b[i] == "~"):
                    i += 1
                self.buf = b[i + 1:]
                return None
            self.buf = b[1:]
            return "esc"
        self.buf = b[1:]
        c = b[0]
        if c in ("\r", "\n"):
            return "enter"
        if c in ("\x7f", "\x08"):
            return "backspace"
        if c == "\t":
            return "tab"
        if c == "\x03":
            raise KeyboardInterrupt
        return c


# ------------------------------------------------------------------ screen
class Screen:
    def __init__(self):
        self.prev = None
        self.size_prev = None
        self._old = None

    def __enter__(self):
        if not WIN and sys.stdin.isatty():
            fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        sys.stdout.flush()
        return self

    def __exit__(self, *exc):
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        if self._old is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
        return False

    def suspend(self):
        self.__exit__(None, None, None)

    def resume(self):
        self.__enter__()
        self.prev = None

    @staticmethod
    def size():
        s = shutil.get_terminal_size((100, 32))
        return s.columns, s.lines

    def draw(self, cv):
        out = []
        size = (cv.w, cv.h)
        if self.prev is None or size != self.size_prev:
            out.append("\x1b[0m\x1b[2J")
            self.prev = None
        self.size_prev = size
        new_prev = []
        for y in range(cv.h):
            rc, rs = cv.ch[y], cv.st[y]
            key = (tuple(rc), tuple(rs))
            new_prev.append(key)
            if self.prev is not None and self.prev[y] == key:
                continue
            n = cv.w - 1 if y == cv.h - 1 else cv.w   # never touch the last cell (avoids scrolling)
            out.append("\x1b[%d;1H" % (y + 1))
            cur = None
            run = []
            for x in range(n):
                s = rs[x]
                if s != cur:
                    if run:
                        out.append("".join(run))
                        run = []
                    out.append(sgr(s))
                    cur = s
                run.append(rc[x])
            if run:
                out.append("".join(run))
        out.append("\x1b[0m")
        self.prev = new_prev
        data = "".join(out)
        try:
            sys.stdout.write(data)
            sys.stdout.flush()
        except (BlockingIOError, InterruptedError):
            self.prev = None


# ------------------------------------------------------------------ big type
BANNER = [
    "███████╗███████╗██████╗  ██████╗ ",
    "╚══███╔╝██╔════╝██╔══██╗██╔═══██╗",
    "  ███╔╝ █████╗  ██████╔╝██║   ██║",
    " ███╔╝  ██╔══╝  ██╔══██╗██║   ██║",
    "███████╗███████╗██║  ██║╚██████╔╝",
    "╚══════╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ",
]
LAB = [
    "██╗      █████╗ ██████╗ ",
    "██║     ██╔══██╗██╔══██╗",
    "██║     ███████║██████╔╝",
    "██║     ██╔══██║██╔══██╗",
    "███████╗██║  ██║██████╔╝",
    "╚══════╝╚═╝  ╚═╝╚═════╝ ",
]

BANNER_W = len(BANNER[0]) + 2 + len(LAB[0])
# Smaller logos for shorter terminals: three rows of double lines, then two rows of half blocks.
MEDIUM = [
    "╔═╗╔═╗╦═╗╔═╗  ╦  ╔═╗╔╗ ",
    "╔═╝║╣ ╠╦╝║ ║  ║  ╠═╣╠╩╗",
    "╚═╝╚═╝╩╚═╚═╝  ╩═╝╩ ╩╚═╝",
]
SMALL = [
    "▀▀█ █▀▀ █▀█ █▀█  █   ▄▀█ █▄▄",
    "█▄▄ ██▄ █▀▄ █▄█  █▄▄ █▀█ █▄█",
]
SMALL_W = len(SMALL[0])


def big_banner(cv, x, y, phase, compact=False, reveal=1.0, glint=None, rows=None):
    """Draws ZEROLAB with a moving gradient. 'Solid' blocks glow, shadow lines are dim.

    reveal (0..1) writes the logo on from left to right behind a bright pen; glint is a time in seconds
    that sweeps a diagonal shine across it every few seconds."""
    rows = rows or (SMALL if compact else [a + "  " + b for a, b in zip(BANNER, LAB)])
    compact = compact or rows is not None and len(rows) < 6
    width = len(rows[0])
    pen = reveal * (width + 8) - 4                      # the pen's column (it starts and ends off the logo)
    shine = None if glint is None else ((glint % 7.0) / 1.1) * (width + 12) - 6
    for r, line in enumerate(rows):
        for i, ch in enumerate(line):
            if ch == " ":
                continue
            ahead = i + r * 0.6 - pen                   # slanted, like a stroke
            if ahead > 0:
                continue                                 # not written yet
            t = ((i / width) * 0.9 + r * 0.03 + phase) % 1.0
            t = 1 - abs(1 - 2 * t)
            col = grad(NEON + [C["pink"]], t)
            solid = compact or ch == "█"
            if not solid:
                col = dimmed(col, 0.5)
            if ahead > -3 and reveal < 1:               # fresh ink: white-hot at the pen tip
                col = lerp(col, (255, 255, 255), (ahead + 3) / 3)
            if shine is not None and solid:
                d = abs(i - r * 1.5 - shine)
                if d < 3:
                    col = lerp(col, (255, 255, 255), 0.7 * (1 - d / 3))
            cv.put(x + i, y + r, ch, style(col, bold=solid))
    if 0 < reveal < 1:                                   # the pen itself
        px = x + int(pen)
        if x <= px < x + width:
            cv.put(px, y + len(rows) - 1, "▌", style((255, 255, 255), bold=True))
    return width
