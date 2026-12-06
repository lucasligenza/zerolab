#!/usr/bin/env python3
"""
TinyLM - a tiny character-level language model in pure NumPy,
sized to train on a Raspberry Pi Zero 2 W (512MB RAM).

Run with no arguments for a menu:
    python3 tinylm.py

Or use commands directly:
    python3 tinylm.py list                     # show focuses and trained models
    python3 tinylm.py train  --focus names
    python3 tinylm.py continue --focus names    # keep training the saved model
    python3 tinylm.py sample --focus names --n 30
    python3 tinylm.py play   --focus names      # interactive: type prompts, watch it write
    python3 tinylm.py train  --focus my_lyrics # any data/custom/my_lyrics.txt

Model: neural language model (character embeddings -> 2 tanh layers with a
residual -> softmax), hand-written backprop, Adam optimizer. ~170K-400K params.
"""
import argparse, glob, os, sys, time, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
CUSTOM = os.path.join(DATA, "custom")
MODELS = os.path.join(ROOT, "models")

# Presets picked because they give recognisable results at this tiny size.
#   kind "lines": every line is one item (a name, a title...) -> samples are new items
#   kind "text":  free-flowing text -> samples are a passage
PRESETS = {
    "names": dict(
        title="Baby names: invents new, realistic-sounding first names",
        url="https://raw.githubusercontent.com/karpathy/makemore/master/names.txt",
        kind="lines", ctx=8, emb=16, hid=256, steps=15000),
    "shakespeare": dict(
        title="Shakespeare: plays with character names, verse and line breaks",
        url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        kind="text", ctx=16, emb=24, hid=256, steps=20000),
    "stories": dict(
        title="Kids' stories: simple 'Once upon a time...' stories (TinyStories)",
        url="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        kind="text", ctx=24, emb=24, hid=384, steps=25000,
        ascii=True, max_chars=2_000_000),
}

# ---------------------------------------------------------------- focuses
def custom_focuses():
    out = {}
    for path in sorted(glob.glob(os.path.join(CUSTOM, "*.txt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.lower() == "readme":
            continue
        out[name] = dict(title=f"Your text: data/custom/{os.path.basename(path)}",
                         path=path, custom=True)
    return out

def all_focuses():
    f = dict(PRESETS)
    f.update(custom_focuses())
    return f

def load_focus_text(name, cfg):
    if cfg.get("custom"):
        with open(cfg["path"], encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    else:
        os.makedirs(DATA, exist_ok=True)
        path = os.path.join(DATA, f"{name}.txt")
        if not os.path.exists(path):
            print(f"downloading {name} data ...", flush=True)
            req = urllib.request.Request(cfg["url"], headers={"User-Agent": "tinylm"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as fh:
                # read only what we need (TinyStories is ~19MB, we keep ~2MB)
                limit = cfg.get("max_chars", 0) * 2 or None
                fh.write(r.read(limit) if limit else r.read())
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    text = text.replace("\r\n", "\n").replace("<|endoftext|>", "\n")
    if cfg.get("ascii"):
        text = text.encode("ascii", "ignore").decode()
    if cfg.get("max_chars"):
        text = text[: cfg["max_chars"]]
    return text

def resolve_settings(cfg, text, a):
    """Fill model size and kind for custom files; command-line flags win."""
    s = dict(kind=cfg.get("kind"), ctx=cfg.get("ctx"), emb=cfg.get("emb"),
             hid=cfg.get("hid"), steps=cfg.get("steps"))
    if s["kind"] is None:  # custom file: guess from line lengths
        lines = [l for l in text.split("\n") if l.strip()]
        avg = sum(map(len, lines)) / max(1, len(lines))
        s["kind"] = "lines" if avg < 40 else "text"
        s.update(ctx=10 if s["kind"] == "lines" else 16, emb=24, hid=256,
                 steps=15000 if len(text) < 300_000 else 20000)
    for k in ("ctx", "emb", "hid", "steps"):
        if getattr(a, k, None):
            s[k] = getattr(a, k)
    return s

# ---------------------------------------------------------------- model
PARAM_KEYS = ("C", "W1", "b1", "W2", "b2", "W3", "b3")

def init_params(vocab, ctx, emb, hid, rng):
    f = np.float32
    return {
        "C":  (rng.standard_normal((vocab, emb)) * 0.5).astype(f),
        "W1": (rng.standard_normal((ctx * emb, hid)) / np.sqrt(ctx * emb)).astype(f),
        "b1": np.zeros(hid, f),
        "W2": (rng.standard_normal((hid, hid)) / np.sqrt(hid)).astype(f),
        "b2": np.zeros(hid, f),
        "W3": (rng.standard_normal((hid, vocab)) / np.sqrt(hid) * 0.1).astype(f),
        "b3": np.zeros(vocab, f),
    }

def forward(p, X):
    B = X.shape[0]
    x = p["C"][X].reshape(B, -1)
    h1 = np.tanh(x @ p["W1"] + p["b1"])
    a2 = np.tanh(h1 @ p["W2"] + p["b2"])
    h2 = h1 + a2                       # residual connection
    logits = h2 @ p["W3"] + p["b3"]
    return logits, (X, x, h1, a2, h2)

def loss_and_grads(p, X, Y):
    logits, (X, x, h1, a2, h2) = forward(p, X)
    B = X.shape[0]
    logits = logits - logits.max(1, keepdims=True)
    probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
    loss = -np.log(probs[np.arange(B), Y] + 1e-9).mean()

    d = probs; d[np.arange(B), Y] -= 1; d /= B
    g = {"W3": h2.T @ d, "b3": d.sum(0)}
    dh2 = d @ p["W3"].T
    da2 = dh2 * (1 - a2 * a2)
    g["W2"] = h1.T @ da2; g["b2"] = da2.sum(0)
    dh1 = dh2 + da2 @ p["W2"].T
    dp1 = dh1 * (1 - h1 * h1)
    g["W1"] = x.T @ dp1; g["b1"] = dp1.sum(0)
    dx = (dp1 @ p["W1"].T).reshape(B, X.shape[1], -1)
    dC = np.zeros_like(p["C"]); np.add.at(dC, X, dx)
    g["C"] = dC
    return loss, g

def get_batch(data, ctx, bs, rng, pad=None):
    ix = rng.integers(0, len(data) - ctx - 1, bs)
    X = np.stack([data[i:i + ctx] for i in ix])
    if pad is not None:
        # "lines" mode: everything before the latest line break becomes padding,
        # so training contexts look exactly like the start of a fresh sample
        pos = np.arange(ctx)
        last = np.max(np.where(X == pad, pos, -1), axis=1)
        X[pos[None, :] < last[:, None]] = pad
    return X, data[ix + ctx]

def eval_loss(p, data, ctx, rng, pad=None, batches=20, bs=256):
    tot = 0.0
    for _ in range(batches):
        X, Y = get_batch(data, ctx, bs, rng, pad)
        logits, _ = forward(p, X)
        logits = logits - logits.max(1, keepdims=True)
        lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        tot += -lp[np.arange(len(Y)), Y].mean()
    return tot / batches

# ---------------------------------------------------------------- terminal UI
import shutil

COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
LIVE = sys.stdout.isatty()
GRAD = [51, 45, 39, 33, 63, 99, 135, 171, 207, 201]   # cyan -> magenta
SPARK = "▁▂▃▄▅▆▇█"

def paint(t, code):
    return f"\x1b[{code}m{t}\x1b[0m" if COLOR and code else t

def fg(n, bold=False):
    return f"{'1;' if bold else ''}38;5;{n}"

DIM, BOLD = "2", "1"

def width():
    return max(40, shutil.get_terminal_size((80, 24)).columns - 1)

def render(segs, w):
    """segs = [(text, ansi_code)]; truncate by visible width so nothing wraps."""
    out, n = [], 0
    for t, code in segs:
        if n >= w:
            break
        t = t[: w - n]; n += len(t)
        out.append(paint(t, code))
    return "".join(out)

def say(segs):
    print(render(segs if isinstance(segs, list) else [(segs, "")], width()))

def rule(title="", color=fg(39)):
    w = width()
    if not title:
        return [("─" * w, color)]
    left = f"─── {title} "
    return [(left, color), ("─" * max(0, w - len(left)), color)]

BANNER = [
    r" _____ _             _     __  __ ",
    r"|_   _(_)_ __  _   _| |   |  \/  |",
    r"  | | | | '_ \| | | | |   | |\/| |",
    r"  | | | | | | | |_| | |___| |  | |",
    r"  |_| |_|_| |_|\__, |_____|_|  |_|",
    r"               |___/              ",
]

def banner():
    print()
    for i, line in enumerate(BANNER):
        say([("  " + line, fg(GRAD[min(i * 2, len(GRAD) - 1)], True))])
    say([("  a tiny language model, trained from scratch on your Pi", DIM)])
    print()

def conf_color(pr):
    return fg(82) if pr > 0.6 else fg(220) if pr > 0.3 else fg(208) if pr > 0.1 else fg(196)

def legend():
    return [("  confidence: ", DIM), ("■ sure ", fg(82)), ("■ likely ", fg(220)),
            ("■ unsure ", fg(208)), ("■ guessing", fg(196))]

def bar(frac, w):
    filled = int(frac * w)
    segs = []
    for i in range(w):
        if i < filled:
            segs.append(("█", fg(GRAD[int(i / max(1, w) * len(GRAD))])))
        else:
            segs.append(("░", "38;5;238"))
    return segs

def sparkline(vals, w):
    vals = vals[-w:]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return "".join(SPARK[int((v - lo) / span * (len(SPARK) - 1))] for v in vals)

def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"

class Dashboard:
    """Redraws a fixed-height block in place."""
    def __init__(self, height):
        self.h, self.drawn = height, False
    def draw(self, lines):
        w = width()
        lines = (lines + [[]] * self.h)[: self.h]
        buf = [f"\x1b[{self.h}F"] if self.drawn else []
        for segs in lines:
            buf.append("\x1b[2K" + render(segs, w) + "\n")
        sys.stdout.write("".join(buf)); sys.stdout.flush()
        self.drawn = True

# ---------------------------------------------------------------- generation
def generate(p, chars, ctx, kind, temp, rng, prompt="", n=200, lines=1, max_line=40):
    """Returns a list of (char, probability). For kind 'lines' stops after `lines` lines."""
    stoi = {c: i for i, c in enumerate(chars)}
    nl = stoi.get("\n", 0)
    hist = [nl] * ctx + [stoi[c] for c in prompt if c in stoi]
    out, made, cur = [], 0, 0
    for _ in range(n if kind == "text" else lines * (max_line + 1)):
        logits, _ = forward(p, np.array([hist[-ctx:]]))
        z = logits[0] / temp; z -= z.max()
        pr = np.exp(z); pr /= pr.sum()
        i = int(rng.choice(len(chars), p=pr))
        hist.append(i); out.append((chars[i], float(pr[i])))
        if kind == "lines":
            cur += 1
            if i == nl or cur >= max_line:
                made += 1; cur = 0
                if i != nl:
                    out.append(("\n", 1.0)); hist.append(nl)
                if made >= lines:
                    break
                hist = [nl] * ctx + [stoi[c] for c in prompt if c in stoi]
    return out

def preview_lines(gen, kind, prompt, w, rows=3):
    """Turn generated (char, prob) into colored dashboard rows."""
    if kind == "lines":
        items, cur = [], [(prompt, fg(250))] if prompt else []
        for ch, pr in gen:
            if ch == "\n":
                items.append(cur); cur = [(prompt, fg(250))] if prompt else []
            else:
                cur.append((ch, conf_color(pr)))
        rowsegs, out, n = [("  ", "")], [], 2
        for it in items:
            ln = sum(len(t) for t, _ in it) + 3
            if n + ln > w and len(rowsegs) > 1:
                out.append(rowsegs); rowsegs, n = [("  ", "")], 2
            rowsegs += it + [(" · ", "38;5;240")]; n += ln
        out.append(rowsegs)
        return out[:rows]
    rowsegs, out, n = [("  ", "")], [], 2
    for ch, pr in gen:
        t = "⏎ " if ch == "\n" else ch
        if n + len(t) > w:
            out.append(rowsegs); rowsegs, n = [("  ", "")], 2
            if len(out) >= rows:
                break
        rowsegs.append((t, "38;5;240" if ch == "\n" else conf_color(pr))); n += len(t)
    if len(out) < rows:
        out.append(rowsegs)
    return out[:rows]

# ---------------------------------------------------------------- train
def train(name, a):
    focuses = all_focuses()
    if name not in focuses:
        sys.exit(f"unknown focus '{name}'. Try: python3 tinylm.py list")
    cfg = focuses[name]
    text = load_focus_text(name, cfg)
    s = resolve_settings(cfg, text, a)
    rng = np.random.default_rng(1337)
    if s["kind"] == "lines":
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        rng.shuffle(lines)                               # fair train/val split
        text = "\n" + "\n".join(lines) + "\n"
    if len(text) < 5 * s["ctx"] + 100:
        sys.exit("not enough text to train on - add more to the file.")

    os.makedirs(MODELS, exist_ok=True)
    ckpt = os.path.join(MODELS, f"{name}.npz")
    resume = getattr(a, "resume", False)
    ck = None
    if resume:
        if not os.path.exists(ckpt):
            say([(f"  no saved model for '{name}' yet - training from scratch", fg(214))])
            resume = False
        else:
            ck = np.load(ckpt)
    if resume:
        # keep the saved model's size and alphabet; flags that change shape are ignored
        chars = list(ck["chars"])
        s["ctx"], s["kind"] = int(ck["ctx"]), str(ck["kind"])
        s["emb"], s["hid"] = ck["C"].shape[1], ck["W1"].shape[1]
        s["steps"] = a.steps or max(5000, s["steps"] // 2)
        known = set(chars)
        text = "".join(c for c in text if c in known)
        if any(getattr(a, k, None) for k in ("ctx", "emb", "hid")):
            say([("  note   --ctx/--emb/--hid are ignored when continuing "
                  "(the saved model's size is kept)", fg(214))])
    else:
        chars = sorted(set(text))
        if os.path.exists(ckpt):                         # keep the old model, just in case
            os.replace(ckpt, os.path.join(MODELS, f"{name}.prev.npz"))
            say([("  backup ", DIM), (f"previous model moved to models/{name}.prev.npz", fg(250))])
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int32)
    pad = stoi["\n"] if s["kind"] == "lines" else None
    n = int(0.9 * len(data)); tr, va = data[:n], data[n:]
    if len(va) < s["ctx"] + 2:
        tr = va = data
    if resume:
        p = {k: ck[k].astype(np.float32) for k in PARAM_KEYS}
        done_before = int(ck["total_steps"]) if "total_steps" in ck.files else 0
    else:
        p = init_params(len(chars), s["ctx"], s["emb"], s["hid"], rng)
        done_before = 0
    nparams = sum(v.size for v in p.values())

    title = f"continuing · {name}" if resume else f"training · {name}"
    say(rule(title, fg(201)))
    say([("  data   ", DIM), (f"{len(text):,} characters", fg(255)), ("  ·  vocab ", DIM),
         (f"{len(chars)}", fg(255)), ("  ·  mode ", DIM), (s["kind"], fg(255))])
    say([("  model  ", DIM), (f"{nparams:,} parameters", fg(255)), ("  ·  ", DIM),
         (f"{s['steps']:,} steps", fg(255)), ("  ·  context ", DIM), (f"{s['ctx']} chars", fg(255))])
    if len(text) < 50_000:
        say([("  note   under ~50K characters it mostly memorises; more text = better results",
              fg(214))])
    print()

    m = {k: np.zeros_like(v) for k, v in p.items()}
    v_ = {k: np.zeros_like(v) for k, v in p.items()}
    adam_t = 0
    if resume and "adam_t" in ck.files:                 # pick the optimizer up where it was
        m = {k: ck["m_" + k] for k in p}; v_ = {k: ck["v_" + k] for k in p}
        adam_t = int(ck["adam_t"])
    b1, b2 = 0.9, 0.999
    best, vhist, loss, vl, saved_at = 1e9, [], float("nan"), float("nan"), 0
    lr0 = a.lr * (0.3 if resume else 1.0)                # gentler when continuing
    if resume:
        best = eval_loss(p, va, s["ctx"], np.random.default_rng(1), pad, batches=8)
        vhist.append(best)
        say([("  start  ", DIM), (f"picking up from val loss {best:.3f}", fg(82)),
             (f"  ({done_before:,} steps of training so far)" if done_before else "", DIM)])
        say([("  safety ", DIM), ("the saved model is only replaced if this run beats it", fg(250))])
        print()
    srng = np.random.default_rng(7)

    def save(step):
        np.savez(ckpt, chars=np.array(chars), ctx=s["ctx"], kind=s["kind"],
                 total_steps=done_before + step, adam_t=adam_t + step,
                 **p, **{"m_" + k: m[k] for k in p}, **{"v_" + k: v_[k] for k in p})

    def snapshot():
        g = generate(p, chars, s["ctx"], s["kind"], 0.8, srng, n=240, lines=12, max_line=24)
        return g

    first_preview = snapshot()
    preview = first_preview
    dash = Dashboard(11)
    t0 = last_draw = time.time()
    step = 0

    def draw(final=False):
        w = width()
        el = time.time() - t0
        sps = step / el if el > 0 else 0
        eta = (s["steps"] - step) / sps if sps > 0 else 0
        frac = step / s["steps"]
        bw = max(10, w - 12)
        status = ("done" if final else "stopped" if stopped else "learning")
        lines = [
            [("  ", "")] + bar(frac, bw) + [(f" {frac * 100:5.1f}%", fg(255, True))],
            [("  step ", DIM), (f"{step:,}/{s['steps']:,}", fg(255)),
             ("   speed ", DIM), (f"{sps:5.1f} steps/s", fg(255)),
             ("   elapsed ", DIM), (fmt_time(el), fg(255)),
             ("   eta ", DIM), (fmt_time(eta) if not final else "—", fg(255))],
            [("  loss  ", DIM), ("train ", DIM), (f"{loss:.3f}", fg(45, True)),
             ("   val ", DIM), (f"{vl:.3f}", fg(207, True)),
             ("   best ", DIM), (f"{best:.3f}" if best < 1e9 else "—", fg(82, True)),
             (f"  ✓ saved @ {saved_at:,}" if saved_at else "", fg(82))],
            [("  curve ", DIM), (sparkline(vhist, max(10, w - 30)), fg(207)),
             ("  (val loss, lower = smarter)", DIM)],
            [],
            rule(f"what it writes at step {step:,}", fg(39)),
        ]
        lines += preview_lines(preview, s["kind"], "", w, rows=3)
        while len(lines) < 9:
            lines.append([])
        lines.append([])
        if final or stopped:
            lines.append([(f"  {status} ✓", fg(82, True))])
        else:
            lines.append([("  learning… ", fg(201)), ("Ctrl+C to stop early (best model is kept)", DIM)])
        dash.draw(lines)

    stopped = False
    if LIVE:
        sys.stdout.write("\x1b[?25l")                   # hide cursor
    try:
        for step in range(1, s["steps"] + 1):
            lr = lr0 * (0.1 ** (step / s["steps"]))     # smooth decay to lr/10
            X, Y = get_batch(tr, s["ctx"], a.bs, rng, pad)
            loss, g = loss_and_grads(p, X, Y)
            for k in p:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v_[k] = b2 * v_[k] + (1 - b2) * g[k] * g[k]
                t = adam_t + step
                mh = m[k] / (1 - b1 ** t); vh = v_[k] / (1 - b2 ** t)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            if step % a.every == 0 or step == s["steps"]:
                vl = eval_loss(p, va, s["ctx"], rng, pad, batches=8)
                vhist.append(vl)
                if vl < best:
                    best, saved_at = vl, step
                    save(step)
                preview = snapshot()
                if not LIVE:
                    print(f"step {step:6d} | train {loss:.3f} | val {vl:.3f} | best {best:.3f}",
                          flush=True)
            if LIVE and time.time() - last_draw > 0.25:
                draw(); last_draw = time.time()
    except KeyboardInterrupt:
        stopped = True
    finally:
        if LIVE:
            draw(final=not stopped)
            sys.stdout.write("\x1b[?25h")               # show cursor
            sys.stdout.flush()

    if not saved_at:
        print()
        if resume:
            say([("  this run didn't beat the saved model, so the saved model is unchanged.", fg(214))])
            say([("  it may be as good as this size gets - try training from scratch with --hid 384", DIM)])
        else:
            say([("  stopped before the first checkpoint - nothing saved.", fg(214))])
        return False
    print()
    say(rule("before vs after", fg(201)))
    if resume:
        say([("  where it left off  ", fg(214, True)), (f"(val loss {vhist[0]:.3f})", DIM)])
    else:
        say([("  step 0  ", fg(196, True)), ("(random brain)", DIM)])
    for row in preview_lines(first_preview, s["kind"], "", width(), rows=2):
        say(row)
    say([(f"  now ({done_before + step:,} steps total)  ", fg(82, True)), (f"(val loss {best:.3f})", DIM)])
    for row in preview_lines(preview, s["kind"], "", width(), rows=2):
        say(row)
    print()
    say([("  saved → ", DIM), (f"models/{name}.npz", fg(82, True))])
    return True

# ---------------------------------------------------------------- sample
def typewrite(gen, kind, prompt, seen, delay):
    """Print generated text char by char, colored by confidence."""
    def out(t):
        sys.stdout.write(t); sys.stdout.flush()
    if kind == "lines":
        cur, segs = prompt, []
        out("  " + paint(prompt, fg(250)))
        for ch, pr in gen:
            if ch == "\n":
                tag = paint("  ★ new", fg(51)) if cur.strip() and cur.strip() not in seen else \
                      paint("  (from training data)", "38;5;240")
                out(tag + "\n")
                cur = prompt
                out("  " + paint(prompt, fg(250)) if prompt else "  ")
                continue
            cur += ch
            out(paint(ch, conf_color(pr)))
            if delay: time.sleep(delay)
        out("\r\x1b[2K" if LIVE else "\n")
    else:
        out("  " + paint(prompt, fg(250, True)))
        for ch, pr in gen:
            out(paint(ch, conf_color(pr)) if ch != "\n" else "\n  ")
            if delay: time.sleep(delay)
        out("\n")

def load_model(name):
    ckpt = os.path.join(MODELS, f"{name}.npz")
    if not os.path.exists(ckpt):
        sys.exit(f"no trained model for '{name}' yet. Run: python3 tinylm.py train --focus {name}")
    ck = np.load(ckpt)
    p = {k: ck[k] for k in PARAM_KEYS}
    return p, list(ck["chars"]), int(ck["ctx"]), str(ck["kind"])

def sample(name, a, interactive=False):
    p, chars, ctx, kind = load_model(name)
    seen = set()
    if kind == "lines":
        try:
            cfg = all_focuses().get(name)
            if cfg:
                seen = {l.strip() for l in load_focus_text(name, cfg).split("\n")}
        except Exception:
            pass
    rng = np.random.default_rng()
    delay = 0 if a.fast or not LIVE else (0.025 if kind == "lines" else 0.012)

    def run(prompt):
        gen = generate(p, chars, ctx, kind, a.temp, rng, prompt=prompt,
                       n=a.n or 600, lines=a.n or 12)
        typewrite(gen, kind, prompt, seen, delay)

    print()
    say(rule(f"{name} · temperature {a.temp}", fg(39)))
    say(legend())
    print()
    run(a.prompt)
    if not interactive:
        return
    hint = ("the start of a name, e.g. ja" if kind == "lines" else "a few words for it to continue")
    print()
    say([("  your turn: type ", DIM), (hint, fg(255)), (" · Enter = surprise me · ", DIM),
         ("t=1.2", fg(220)), (" = change temperature · ", DIM), ("q", fg(220)), (" = quit", DIM)])
    while True:
        print()
        try:
            q = input(paint("  › ", fg(201, True)))
        except (EOFError, KeyboardInterrupt):
            print(); break
        if q.strip().lower() in ("q", "quit", "exit"):
            break
        if q.strip().startswith("t="):
            try:
                a.temp = max(0.1, float(q.strip()[2:]))
                say([(f"  temperature → {a.temp}", fg(220))])
            except ValueError:
                pass
            continue
        print()
        run(q)

# ---------------------------------------------------------------- menu
def list_focuses():
    fs = all_focuses()
    say(rule("pick a focus", fg(39)))
    for i, (name, cfg) in enumerate(fs.items(), 1):
        trained = os.path.exists(os.path.join(MODELS, f"{name}.npz"))
        say([(f"  {i:>2}  ", fg(51, True)),
             ("● " if trained else "○ ", fg(82) if trained else "38;5;240"),
             (f"{name:<14}", fg(255, True)), (cfg["title"], DIM)])
    say([("      ● trained   ○ not yet · drop a .txt in data/custom/ to add your own", "38;5;240")])
    return fs

def ask(q, default=""):
    try:
        r = input(paint(f"  {q} › ", fg(201))).strip()
    except (EOFError, KeyboardInterrupt):
        print(); sys.exit(0)
    return r or default

def menu(a):
    banner()
    fs = list_focuses()
    names = list(fs)
    print()
    pick = ask("focus (number or name)")
    name = names[int(pick) - 1] if pick.isdigit() and 0 < int(pick) <= len(names) else pick
    if name not in fs:
        sys.exit("not a valid choice.")
    trained = os.path.exists(os.path.join(MODELS, f"{name}.npz"))
    if trained:
        action = ask("[p]lay with it, [c]ontinue training, or [t]rain from scratch (default: play)",
                     "p").lower()
    else:
        action = ask("[t]rain (default) or [p]lay", "t").lower()
    print()
    if action.startswith("c"):
        a.resume = True
        if train(name, a) and ask("play with it now? [Y/n]", "y").lower().startswith("y"):
            sample(name, a, interactive=True)
    elif action.startswith("t"):
        if train(name, a) and ask("play with it now? [Y/n]", "y").lower().startswith("y"):
            sample(name, a, interactive=True)
    else:
        sample(name, a, interactive=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TinyLM: train a tiny language model on a focus.")
    ap.add_argument("mode", nargs="?", choices=["train", "continue", "sample", "play", "list"])
    ap.add_argument("--focus", help="preset name or a data/custom/<name>.txt file name")
    ap.add_argument("--steps", type=int, help="training steps (default depends on focus)")
    ap.add_argument("--ctx", type=int, help="characters of context the model sees")
    ap.add_argument("--emb", type=int, help="embedding size")
    ap.add_argument("--hid", type=int, help="hidden layer size (bigger = smarter, slower)")
    ap.add_argument("--bs", type=int, default=64, help="batch size")
    ap.add_argument("--lr", type=float, default=3e-3, help="learning rate")
    ap.add_argument("--every", type=int, default=250, help="eval/preview/save every N steps")
    ap.add_argument("--n", type=int, default=0, help="samples (lines) or characters (text)")
    ap.add_argument("--temp", type=float, default=0.8, help="0.5 = safe, 1.2 = wild")
    ap.add_argument("--prompt", default="", help="text to start generating from")
    ap.add_argument("--fast", action="store_true", help="no typewriter effect")
    ap.add_argument("--resume", action="store_true", help="continue training the saved model")
    a = ap.parse_args()
    if a.mode is None:
        menu(a)
    elif a.mode == "list":
        banner(); list_focuses()
    elif not a.focus:
        sys.exit("add --focus <name>  (see: python3 tinylm.py list)")
    elif a.mode in ("train", "continue"):
        a.resume = a.resume or a.mode == "continue"
        banner(); train(a.focus, a)
    else:
        sample(a.focus, a, interactive=(a.mode == "play"))
