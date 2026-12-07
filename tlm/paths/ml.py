"""Machine learning: the classic model types, each built from scratch in NumPy and watched while it learns.

Every model here is small enough to read in the code panel and fast enough to train live on a Pi Zero 2 W.
The plots use half-block characters, so each text cell holds two pixels: the shaded background is what the
model predicts at that spot, and the symbols are the training data.
"""
import math
import re
import time

import numpy as np

from .. import ui
from ..learn import Chapter, Path, R, Step
from ..ui import C, TextInput

ACC = C["lime"]
BG = C["panel"]
COL_A, COL_B = C["cyan"], C["magenta"]
PAL = [C["cyan"], C["magenta"], C["yellow"], C["green"], C["orange"], C["blue"], C["pink"], C["purple"]]
PW, PH = 38, 11          # plot size in cells (38 x 22 pixels)
LO, HI = -1.25, 1.25     # every dataset is scaled into this square


def pause(seconds):
    """Wait without freezing the screen: the lab redraws between yields."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        yield


# ============================================================ datasets
def blobs(n=160, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    centers = np.array([[-0.45, -0.35], [0.45, 0.35]])
    return centers[y] + rng.normal(0, 0.27, (n, 2)), y


def moons(n=200, noise=0.18, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = rng.uniform(0, math.pi, n)
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    X = (X - [0.5, 0.25]) * [0.8, 1.1] + rng.normal(0, noise, (n, 2))
    return X, y


def circles(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    r = np.where(y == 0, 0.35, 0.9) + rng.normal(0, 0.09, n)
    t = rng.uniform(0, 2 * math.pi, n)
    return np.c_[r * np.cos(t), r * np.sin(t)], y


def spiral(n=180, turns=1.6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = rng.uniform(0.12, 1, n)                     # distance from the centre
    a = t * turns * 2 * math.pi + y * math.pi       # the second arm is the first, rotated half a turn
    return np.c_[t * np.cos(a), t * np.sin(a)] * 1.1 + rng.normal(0, 0.03, (n, 2)), y


def split(X, y, test=0.3, seed=1):
    """Hold some data back. A model is only as good as its score on data it never trained on."""
    idx = np.random.default_rng(seed).permutation(len(X))
    k = int(len(X) * (1 - test))
    return X[idx[:k]], y[idx[:k]], X[idx[k:]], y[idx[k:]]


def acc(pred, y):
    return float(np.mean(np.asarray(pred) == y))


# ============================================================ the plot
def grid(W=PW, H=PH):
    xs = LO + (np.arange(W) + 0.5) / W * (HI - LO)
    ys = HI - (np.arange(2 * H) + 0.5) / (2 * H) * (HI - LO)
    gx, gy = np.meshgrid(xs, ys)
    return np.c_[gx.ravel(), gy.ravel()]


def plot(X=None, y=None, prob=None, region=None, curves=(), marks=None, W=PW, H=PH):
    """Draw data and what a model believes. prob(G) -> P(class 1); region(G) -> class ids (any number)."""
    pix = [[BG] * W for _ in range(2 * H)]
    zx = int((0 - LO) / (HI - LO) * W)
    for r in range(2 * H):                                  # faint axes
        pix[r][zx] = ui.lerp(BG, C["faint"], 0.7)
    for c in range(W):
        pix[H][c] = ui.lerp(BG, C["faint"], 0.7)
    G = grid(W, H)
    if prob is not None or region is not None:
        if prob is not None:
            p = np.asarray(prob(G), float).reshape(2 * H, W)
            cls = (p >= 0.5).astype(int)
            conf = np.abs(p - 0.5) * 2
        else:
            cls = np.asarray(region(G), int).reshape(2 * H, W)
            conf = np.full(cls.shape, 0.6)
        edge = np.zeros(cls.shape, bool)
        edge[:, 1:] |= cls[:, 1:] != cls[:, :-1]
        edge[1:, :] |= cls[1:, :] != cls[:-1, :]
        pal = [COL_A, COL_B] if prob is not None else PAL
        for r in range(2 * H):
            for c in range(W):
                col = pal[cls[r, c] % len(pal)]
                pix[r][c] = ui.lerp(BG, col, 0.45 if edge[r, c] else 0.08 + 0.2 * conf[r, c])
    for xs, ys, col in curves:                               # lines and curves, joined column to column
        col = C.get(col, col)
        prev = None
        for xv, yv in zip(xs, ys):
            c = int((xv - LO) / (HI - LO) * W)
            r = int((HI - yv) / (HI - LO) * 2 * H)
            if 0 <= c < W:
                lo_, hi_ = (r, r) if prev is None else (min(r, prev), max(r, prev))
                for rr in range(max(lo_, 0), min(hi_, 2 * H - 1) + 1):
                    pix[rr][c] = col
            prev = r
    pts = {}
    if X is not None:
        cx = ((X[:, 0] - LO) / (HI - LO) * W).astype(int)
        cy = ((HI - X[:, 1]) / (HI - LO) * H).astype(int)
        for i in range(len(X)):
            if 0 <= cx[i] < W and 0 <= cy[i] < H:
                k = 0 if y is None else int(y[i])
                if y is None:
                    pts[(int(cx[i]), int(cy[i]))] = ("•", C["text"])
                elif region is not None:
                    pts[(int(cx[i]), int(cy[i]))] = ("●", PAL[k % len(PAL)])
                else:
                    pts[(int(cx[i]), int(cy[i]))] = ("●" if k == 0 else "◆", COL_A if k == 0 else COL_B)
    for (mx, my), (ch, col) in (marks or {}).items():
        c, r = int((mx - LO) / (HI - LO) * W), int((HI - my) / (HI - LO) * H)
        if 0 <= c < W and 0 <= r < H:
            pts[(c, r)] = (ch, col)
    rows = []
    for r in range(H):
        segs = []
        for c in range(W):
            top, bot = pix[2 * r][c], pix[2 * r + 1][c]
            if (c, r) in pts:
                ch, col = pts[(c, r)]
                segs.append((ch, (C.get(col, col) if isinstance(col, str) else col, ui.lerp(top, bot, 0.5))))
            else:
                segs.append(("▀", (top, bot)))
        rows.append(segs)
    return rows


def legend(a="class A", b="class B"):
    return [[("● ", COL_A), (a + "   ", "sub"), ("◆ ", COL_B), (b + "   ", "sub"),
             ("shading = the model's guess", "dim")]]


# ============================================================ 1. regression
def linreg_step(w, b, x, y, lr):
    """One step of gradient descent on mean squared error."""
    pred = w * x + b
    err = pred - y
    loss = np.mean(err ** 2)
    dw = 2 * np.mean(err * x)              # how the loss changes if w grows a little
    db = 2 * np.mean(err)
    return w - lr * dw, b - lr * db, loss


def line_data(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 40)
    return x, 0.7 * x - 0.15 + rng.normal(0, 0.16, 40)


def ch_regression(app):
    x, yv = line_data()
    ctx = {"w": -0.8, "b": 0.6, "loss": []}

    def a1():
        ctx.update(w=-0.8, b=0.6, loss=[])
        for _ in range(70):
            ctx["w"], ctx["b"], loss = linreg_step(ctx["w"], ctx["b"], x, yv, 0.15)
            ctx["loss"].append(float(loss))
            yield from pause(0.06)

    def v1():
        r = R().text("Supervised learning, the simplest case: predict a number from a number. The model is a "
                     "line, y = w·x + b. Training = nudging w and b downhill on the error. Enter: start from a "
                     "bad guess and watch it learn.")
        xs = np.linspace(LO, HI, 60)
        r.gap().lines(plot(np.c_[x, yv], None, curves=[(xs, ctx["w"] * xs + ctx["b"], C["yellow"])]))
        r.kv("w, b", f"{ctx['w']:+.3f}, {ctx['b']:+.3f}   (truth: +0.700, -0.150)", "yellow")
        if ctx["loss"]:
            r.kv("error (MSE)", f"{ctx['loss'][-1]:.4f} after {len(ctx['loss'])} steps", "good")
            r.chart([(ctx["loss"], "lime")], 3, lo=0)
        return r

    def a2():
        ctx["lr"] = {}
        for lr in (0.02, 0.4, 1.05):
            w, b, curve = -0.8, 0.6, []
            for _ in range(40):
                w, b, loss = linreg_step(w, b, x, yv, lr)
                curve.append(min(float(loss), 2.0))
                ctx["lr"][lr] = curve
                yield from pause(0.02)

    def v2():
        r = R().text("The learning rate is how big each step downhill is. Too small: slow. Too big: it "
                     "overshoots the valley and the error explodes. Enter: try three.")
        runs = ctx.get("lr", {})
        if runs:
            cols = {0.02: "blue", 0.4: "good", 1.05: "bad"}
            r.gap().chart([(c, cols[lr]) for lr, c in runs.items()], 8, lo=0, hi=2.0)
            for lr, c in runs.items():
                verdict = "diverging!" if c[-1] >= c[0] else ("barely moved" if c[-1] > 0.1 else "converged")
                r.kv(f"lr = {lr}", f"final error {c[-1]:.3f} · {verdict}", cols[lr])
            r.gap().note("Every model in this path, and the transformer in the AI path, is trained this way. "
                         "Picking the learning rate is most of the art.")
        return r

    return [
        Step("Fit a line (try it!)", "", linreg_step, ("dw = ", "db = ", "return w - lr"), view=v1, act=a1,
             label="train for 70 steps"),
        Step("The learning rate (try it!)", "", linreg_step, ("return w - lr",), view=v2, act=a2,
             label="race three learning rates"),
    ]


# ============================================================ 2. classification
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logreg_train(X, y, steps=1, w=None, b=0.0, lr=1.0):
    """Logistic regression: a line through the plane, squashed into a probability."""
    w = np.zeros(2) if w is None else w
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        w = w - lr * X.T @ (p - y) / len(y)            # the gradient of cross-entropy loss
        b = b - lr * np.mean(p - y)
    return w, b


def ch_classify(app):
    ctx = {}

    def run(data, key):
        X, y = data
        w, b = np.array([0.0, -1.5]), 0.0
        for i in range(60):
            w, b = logreg_train(X, y, 1, w, b, 2.0)
            ctx[key] = (w, b, acc(sigmoid(X @ w + b) > 0.5, y))
            yield from pause(0.05)

    def view(data, key, text):
        X, y = data
        r = R().text(text)
        st = ctx.get(key)
        prob = (lambda G: sigmoid(G @ st[0] + st[1])) if st else None
        r.gap().lines(plot(X, y, prob=prob)).lines(legend())
        if st:
            r.kv("accuracy", f"{st[2] * 100:.0f}%", "good" if st[2] > 0.9 else "bad")
            r.kv("the line", f"{st[0][0]:+.2f}·x {st[0][1]:+.2f}·y {st[1]:+.2f} = 0", "yellow")
        return r

    d1, d2 = blobs(), circles()
    return [
        Step("Draw a boundary (try it!)", "", logreg_train, ("sigmoid(X @ w + b)", "w = w - lr"),
             view=lambda: view(d1, "a", "Classification: predict a category. Logistic regression draws one "
                                         "straight line and says how sure it is on each side (brighter = more "
                                         "sure). Enter: train it."),
             act=lambda: run(d1, "a"), label="train logistic regression"),
        Step("When a line isn't enough (try it!)", "", logreg_train, ("sigmoid(X @ w + b)",),
             view=lambda: view(d2, "b", "Now one class is inside the other. No straight line can separate a "
                                         "circle. Enter: watch the same model fail. The next chapters fix this "
                                         "three different ways."),
             act=lambda: run(d2, "b"), label="train it on circles"),
    ]


# ============================================================ 3. k-nearest neighbours
def knn_predict(Xtr, ytr, Q, k):
    """No training at all: find the k closest known points and let them vote."""
    d = ((Q[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
    return ytr[nearest].mean(1)                        # fraction of neighbours voting class 1


def ch_knn(app):
    Xtr, ytr, Xte, yte = split(*moons(240, 0.25))
    ctx = {"k": 1, "sweep": []}

    def keys(k):
        if k in ("+", "="):
            ctx["k"] = min(41, ctx["k"] + 2)
        elif k == "-":
            ctx["k"] = max(1, ctx["k"] - 2)
        else:
            return False
        return True

    def a():
        ctx["sweep"] = []
        for k in range(1, 42, 2):
            ctx["k"] = k
            tr = acc(knn_predict(Xtr, ytr, Xtr, k) > 0.5, ytr)
            te = acc(knn_predict(Xtr, ytr, Xte, k) > 0.5, yte)
            ctx["sweep"].append((k, tr, te))
            yield from pause(0.25)

    def v():
        k = ctx["k"]
        r = R().text("k-NN: to classify a point, ask its k nearest neighbours. Press + / - to change k, or "
                     "Enter to sweep it. Small k memorises every noisy point; large k blurs everything.")
        r.gap().lines(plot(Xtr, ytr, prob=lambda G: knn_predict(Xtr, ytr, G, k)))
        tr = acc(knn_predict(Xtr, ytr, Xtr, k) > 0.5, ytr)
        te = acc(knn_predict(Xtr, ytr, Xte, k) > 0.5, yte)
        r.kv(f"k = {k}", f"train {tr * 100:.0f}% · test {te * 100:.0f}%", "good" if te > 0.85 else "warn")
        if len(ctx["sweep"]) > 2:
            r.chart([([s[1] for s in ctx["sweep"]], "dim"), ([s[2] for s in ctx["sweep"]], "lime")], 3)
            best = max(ctx["sweep"], key=lambda s: s[2])
            r.note(f"grey = train, green = test. Best test score at k = {best[0]}. k = 1 scores 100% on train: "
                   "that's memorising, not learning.")
        return r

    return [Step("Ask the neighbours (try it!)", "", knn_predict, ("argpartition", "mean(1)"), view=v, act=a,
                 label="sweep k from 1 to 41", keys=keys, hint=[("+ -", "change k")])]


# ============================================================ 4. decision trees and forests
def gini(counts):
    n = counts.sum(-1, keepdims=True)
    p = counts / np.maximum(n, 1)
    return 1 - (p ** 2).sum(-1)


def best_split(X, y, feats=(0, 1)):
    """Try every threshold on every feature; keep the one that makes the two sides purest."""
    best = (1e9, None, None)
    for f in feats:
        order = np.argsort(X[:, f])
        xs, ys = X[order, f], y[order]
        left = np.cumsum(np.eye(2)[ys], 0)[:-1]         # class counts left of each cut
        right = left[-1] + np.eye(2)[ys[-1]] - left
        n = np.arange(1, len(ys))
        score = (n * gini(left) + (len(ys) - n) * gini(right)) / len(ys)
        score[xs[1:] == xs[:-1]] = 1e9                  # can't cut between equal values
        i = int(np.argmin(score))
        if score[i] < best[0]:
            best = (score[i], f, (xs[i] + xs[i + 1]) / 2)
    return best


def grow(X, y, depth, min_leaf=2):
    """A tree is a stack of yes/no questions. Stop when pure, small, or deep enough."""
    p = float(np.mean(y)) if len(y) else 0.5
    if depth == 0 or len(y) < 2 * min_leaf or p in (0.0, 1.0):
        return p
    score, f, t = best_split(X, y)
    if f is None:
        return p
    m = X[:, f] < t
    return (f, t, grow(X[m], y[m], depth - 1, min_leaf), grow(X[~m], y[~m], depth - 1, min_leaf))


def tree_predict(node, Q):
    if not isinstance(node, tuple):
        return np.full(len(Q), node)
    f, t, lo, hi = node
    m = Q[:, f] < t
    out = np.empty(len(Q))
    out[m], out[~m] = tree_predict(lo, Q[m]), tree_predict(hi, Q[~m])
    return out


def rules(node, ind="", out=None):
    out = [] if out is None else out
    if not isinstance(node, tuple):
        out.append([(ind + "→ ", "dim"), (f"class {'B' if node >= 0.5 else 'A'}  ({node * 100:.0f}% B)",
                                         "magenta" if node >= 0.5 else "cyan")])
        return out
    f, t, lo, hi = node
    out.append([(ind, "dim"), (f"if {'xy'[f]} < {t:+.2f}:", "yellow")])
    rules(lo, ind + "  ", out)
    out.append([(ind, "dim"), ("else:", "yellow")])
    rules(hi, ind + "  ", out)
    return out


def forest(X, y, n=25, depth=6, seed=0):
    """Bagging: many trees, each trained on a random resample of the data. They vote."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        idx = rng.integers(0, len(X), len(X))           # bootstrap: sample with replacement
        yield grow(X[idx], y[idx], depth)


def ch_trees(app):
    Xtr, ytr, Xte, yte = split(*moons(400, 0.3, seed=5))
    ctx = {"tree": None, "trees": []}

    def a1():
        ctx["log"] = []
        for d in range(1, 10):
            t = grow(Xtr, ytr, d)
            ctx["tree"], ctx["d"] = t, d
            ctx["log"].append((d, acc(tree_predict(t, Xtr) > 0.5, ytr), acc(tree_predict(t, Xte) > 0.5, yte)))
            yield from pause(0.7)

    def v1():
        r = R().text("A decision tree asks yes/no questions like 'is x < 0.3?'. Each question cuts the plane "
                     "with a straight edge, so the regions are rectangles. Enter: grow it deeper and deeper.")
        t = ctx["tree"]
        r.gap().lines(plot(Xtr, ytr, prob=(lambda G: tree_predict(t, G)) if t is not None else None))
        if ctx.get("log"):
            d, tr, te = ctx["log"][-1]
            r.kv(f"depth {d}", f"train {tr * 100:.0f}% · test {te * 100:.0f}%", "good" if te >= tr - 0.05 else "warn")
            if d <= 2:
                r.lines(rules(t))
            else:
                r.chart([([l[1] for l in ctx["log"]], "dim"), ([l[2] for l in ctx["log"]], "lime")], 3)
                r.note("grey = train, green = test. Train keeps rising; test stops. The deep tree is carving "
                       "out boxes around single noisy points: overfitting.")
        return r

    def a2():
        ctx["trees"], ctx["flog"] = [], []
        for t in forest(Xtr, ytr, 30):
            ctx["trees"].append(t)
            vote = lambda Q: np.mean([tree_predict(tt, Q) for tt in ctx["trees"]], 0)
            ctx["flog"].append(acc(vote(Xte) > 0.5, yte))
            yield from pause(0.15)

    def v2():
        r = R().text("One deep tree is jumpy. Bagging trains many, each on a different random sample of the "
                     "data, and averages their votes, so the mistakes cancel out. A random forest also gives "
                     "each question a random subset of features. Enter: plant 30 trees.")
        trees = ctx["trees"]
        prob = (lambda G: np.mean([tree_predict(t, G) for t in trees], 0)) if trees else None
        r.gap().lines(plot(Xtr, ytr, prob=prob))
        if trees:
            if "single" not in ctx:
                ctx["single"] = acc(tree_predict(grow(Xtr, ytr, 6), Xte) > 0.5, yte)
            single = ctx["single"]
            r.kv(f"{len(trees)} trees", f"test {ctx['flog'][-1] * 100:.0f}%  (one depth-6 tree: {single * 100:.0f}%)",
                 "good")
            r.chart([(ctx["flog"], "lime")], 3)
            r.note("Forests and their cousin, gradient-boosted trees (XGBoost, LightGBM), still win most "
                   "contests on spreadsheet-style data.")
        return r

    return [
        Step("Grow a tree (try it!)", "", best_split, ("gini(left)", "np.argmin(score)"), view=v1, act=a1,
             label="grow depth 1 → 9"),
        Step("A forest of trees (try it!)", "", forest, ("bootstrap", "yield grow"), view=v2, act=a2,
             label="plant 30 trees"),
    ]


# ============================================================ 5. neural networks
class MLP:
    """A small neural network: layers of weighted sums, each bent by tanh. Trained by backprop + Adam."""
    def __init__(self, sizes=(2, 24, 24, 1), seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, 1 / math.sqrt(a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, X):
        hs = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            hs.append(np.tanh(z) if i < len(self.W) - 1 else sigmoid(z))
        return hs

    def step(self, X, y, lr=0.02):
        hs = self.forward(X)
        p = hs[-1][:, 0]
        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        g = ((p - y) / len(y))[:, None]                 # gradient at the output
        gW, gb = [], []
        for i in range(len(self.W) - 1, -1, -1):        # backprop: walk the layers in reverse
            gW.insert(0, hs[i].T @ g)
            gb.insert(0, g.sum(0))
            if i:
                g = (g @ self.W[i].T) * (1 - hs[i] ** 2)   # through tanh
        self.t += 1
        for k, (p_, g_) in enumerate(zip(self.W + self.b, gW + gb)):   # Adam update
            self.m[k] = 0.9 * self.m[k] + 0.1 * g_
            self.v[k] = 0.999 * self.v[k] + 0.001 * g_ ** 2
            p_ -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
        return float(loss)

    def prob(self, Q):
        return self.forward(Q)[-1][:, 0]


def ch_nn(app):
    X, y = spiral()
    ctx = {}

    def a1():
        net = MLP()
        ctx.update(net=net, loss=[], it=0)
        for i in range(60):
            for _ in range(25):
                ctx["loss"].append(net.step(X, y))
            ctx["it"] = (i + 1) * 25
            yield

    def v1():
        r = R().text("Two interleaved spirals: hopeless for a line, hard for a tree. A neural network stacks "
                     "layers of simple units and learns its own curved boundary. 2 inputs → 24 → 24 → 1. "
                     "Enter: train it with backpropagation.")
        net = ctx.get("net")
        r.gap().lines(plot(X, y, prob=net.prob if net else None))
        if net:
            r.kv(f"step {ctx['it']:,}", f"accuracy {acc(net.prob(X) > 0.5, y) * 100:.0f}% · "
                                        f"loss {ctx['loss'][-1]:.3f}", "good")
            r.chart([(ctx["loss"][::5], "lime")], 3, lo=0)
        return r

    def a2():
        ctx["sizes"] = []
        for sizes in ((2, 1), (2, 3, 1), (2, 8, 1), (2, 24, 1), (2, 24, 24, 1)):
            net = MLP(sizes)
            for i in range(1500):
                net.step(X, y)
                if i % 50 == 0:
                    yield
            ctx["sizes"].append((sizes, acc(net.prob(X) > 0.5, y), sum(w.size for w in net.W + net.b), net))
            yield

    def v2():
        r = R().text("How big must the network be? Each hidden unit adds one bend to the boundary. Enter: "
                     "train five shapes for 1,500 steps each.")
        rows = ctx.get("sizes", [])
        if rows:
            r.gap().lines(plot(X, y, prob=rows[-1][3].prob, H=8))
            r.table(["layers", "weights", "accuracy"],
                    [(" → ".join(map(str, s)), f"{n:,}", (f"{a_ * 100:.0f}%", "good" if a_ > 0.95 else "warn"))
                     for s, a_, n, _ in rows], [16, 8, 9])
            r.note("2 → 1 has no hidden layer: it is logistic regression, so it fails like chapter 2.")
        return r

    return [
        Step("Train a neural net (try it!)", "", MLP.step, ("hs[i].T @ g", "1 - hs[i] ** 2", "Adam"), view=v1,
             act=a1, label="train 1,500 steps"),
        Step("Width and depth (try it!)", "", MLP.forward, ("np.tanh(z)",), view=v2, act=a2,
             label="compare five network sizes"),
    ]


# ============================================================ 6. naive Bayes
SPAM = """win a free iphone now click here
claim your prize money today limited offer
cheap pills discount buy now
you have won a cash reward click the link
urgent your account is suspended verify your password now
earn money fast from home no experience
exclusive deal free gift card claim now
congratulations you are selected for a free cruise
lowest price guaranteed order now free shipping
act now limited time offer win big
get rich quick crypto investment double your money
your loan is approved click to receive cash
free trial no credit card needed click here
hot singles in your area click now
final notice payment required verify account"""

HAM = """are we still on for lunch tomorrow
can you send me the slides from the meeting
the pi finished training overnight check the loss
happy birthday hope you have a great day
running late be there in ten minutes
did you push the fix to the repo
thanks for the help with the project
dinner at my place on saturday
here are the notes from class today
can you review my pull request when you get a chance
the meeting moved to three pm
let me know when you get home
i uploaded the photos from the trip
what time does the game start tonight
reminder dentist appointment on friday"""


def words(text):
    return re.findall(r"[a-z']+", text.lower())


class NaiveBayes:
    """Count words per class. A message's score is the sum of each word's log-odds. 'Naive' = words are
    treated as independent clues."""
    def __init__(self, docs, labels, alpha=1.0):
        self.vocab = sorted({w for d in docs for w in words(d)})
        idx = {w: i for i, w in enumerate(self.vocab)}
        counts = np.full((2, len(self.vocab)), alpha)              # Laplace smoothing: never zero
        for d, l in zip(docs, labels):
            for w in words(d):
                counts[l, idx[w]] += 1
        self.idx = idx
        self.logp = np.log(counts / counts.sum(1, keepdims=True))
        self.prior = np.log(np.bincount(labels, minlength=2) / len(labels))

    def clues(self, text):
        return [(w, float(self.logp[1, self.idx[w]] - self.logp[0, self.idx[w]]))
                for w in words(text) if w in self.idx]

    def p_spam(self, text):
        score = self.prior[1] - self.prior[0] + sum(c for _, c in self.clues(text))
        return float(sigmoid(score))


def ch_bayes(app):
    docs = SPAM.split("\n") + HAM.split("\n")
    labels = np.array([1] * len(SPAM.split("\n")) + [0] * len(HAM.split("\n")))
    nb = NaiveBayes(docs, labels)
    inp = TextInput("congrats you won a free gift click here", "a message")

    def v1():
        r = R().text(f"A spam filter from {len(docs)} example messages and pure counting: how often each word "
                     "shows up in spam vs normal mail. No gradients, no training loop. These are the most "
                     "telling words it found:")
        lo = nb.logp[1] - nb.logp[0]
        order = np.argsort(lo)
        r.gap().title("spammy", "magenta")
        r.tokens([f"{nb.vocab[i]} ×{math.exp(lo[i]):.1f}" for i in order[::-1][:10]], 2)
        r.title("normal", "cyan")
        r.tokens([f"{nb.vocab[i]} ×{math.exp(-lo[i]):.1f}" for i in order[:10]], 2)
        r.note("×4 means the word is 4 times more likely in that kind of message. Early Gmail-era filters "
               "worked like this, and it's still a strong baseline for text.")
        return r

    def v2():
        text = inp.value
        p = nb.p_spam(text)
        r = R().text("Type any message. Each known word pushes the score toward spam (pink) or normal (blue); "
                     "unknown words are ignored.")
        segs = []
        for w, c in nb.clues(text):
            segs.append((f" {w}{'+' if c > 0 else '−'}{abs(c):.1f} ", (C["panel"], ui.lerp(C["panel"], COL_B if c > 0
                         else COL_A, min(1.0, 0.25 + abs(c) / 2.5)))))
            segs.append((" ", "dim"))
        r.gap().lines([segs[:16]] if segs else [[("(no known words yet)", "dim")]])
        r.gap().bar("P(spam)", p, f"{p * 100:.1f}%", ["cyan", "magenta"], 10)
        r.title("SPAM" if p > 0.5 else "not spam", "magenta" if p > 0.5 else "good")
        r.gap().note("Try 'can you click the link in the meeting notes'. Real filters also use sender, links "
                     "and thousands of examples, but the math is the same.")
        return r

    return [
        Step("Learn by counting", "", NaiveBayes.__init__, ("counts[l, idx[w]] += 1", "np.log"), view=v1),
        Step("Classify your own message", "Type a message.", NaiveBayes.p_spam, ("sum(c for",), view=v2, inp=inp),
    ]


# ============================================================ 7. clustering
def kmeans2d(X, k, seed=0):
    """Unsupervised: no labels. Guess k centres, assign points, move centres to the mean, repeat."""
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), k, replace=False)].copy()
    while True:
        assign = np.argmin(((X[:, None] - cent[None]) ** 2).sum(-1), 1)
        new = np.array([X[assign == j].mean(0) if np.any(assign == j) else cent[j] for j in range(k)])
        inertia = float(((X - new[assign]) ** 2).sum())
        yield new, assign, inertia
        if np.allclose(new, cent):
            return
        cent = new


def ch_cluster(app):
    rng = np.random.default_rng(4)
    centers = np.array([[-0.6, 0.55], [0.55, 0.6], [-0.5, -0.55], [0.6, -0.45]])
    X = centers[rng.integers(0, 4, 220)] + rng.normal(0, 0.2, (220, 2))
    ctx = {}

    def a1():
        ctx["log"] = []
        for cent, assign, inertia in kmeans2d(X, 4, seed=7):
            ctx["km"] = (cent, assign)
            ctx["log"].append(inertia)
            yield from pause(0.8)

    def v1():
        r = R().text("No labels this time: just 220 dots. k-means finds groups on its own. ✚ marks each "
                     "centre. Enter: watch the centres slide into place.")
        km = ctx.get("km")
        if km:
            cent, assign = km
            region = lambda G: np.argmin(((G[:, None] - cent[None]) ** 2).sum(-1), 1)
            r.gap().lines(plot(X, assign, region=region, marks={tuple(c): ("✚", C["text"]) for c in cent}))
            r.kv(f"round {len(ctx['log'])}", f"total distance² {ctx['log'][-1]:.1f}", "good")
        else:
            r.gap().lines(plot(X, None))
        return r

    def a2():
        ctx["elbow"] = []
        for k in range(1, 9):
            *_, last = kmeans2d(X, k, seed=7)
            ctx["elbow"].append((k, last[2]))
            ctx["best"] = (k, last)
            yield from pause(0.2)

    def v2():
        r = R().text("But how many groups? Try k = 1 to 8 and plot the leftover distance. It drops fast until "
                     "k matches the real structure, then flattens: the 'elbow'. Enter: find it.")
        el = ctx.get("elbow", [])
        if el:
            hi = el[0][1]
            r.gap()
            for k, inertia in el:
                r.bar(f"k = {k}", inertia / hi, f"{inertia:7.1f}", ["lime", "green"], 8)
            r.gap().note("The elbow is at 4, the number of blobs we generated. Real data is rarely this tidy. "
                         "The same algorithm built the vector index in the Vector databases path.")
        return r

    return [
        Step("k-means (try it!)", "", kmeans2d, ("np.argmin(", ".mean(0)"), view=v1, act=a1,
             label="run k-means"),
        Step("How many clusters? (try it!)", "", kmeans2d, ("inertia",), view=v2, act=a2,
             label="try k = 1 to 8"),
    ]


# ============================================================ 8. overfitting
def poly_fit(x, y, degree, lam=0.0):
    """Least squares on powers of x: 1, x, x², ... Ridge (lam > 0) punishes huge coefficients."""
    A = np.vander(x, degree + 1)
    return np.linalg.solve(A.T @ A + lam * np.eye(degree + 1), A.T @ y)


def ch_overfit(app):
    rng = np.random.default_rng(2)
    xtr = np.sort(rng.uniform(-1, 1, 14))
    f = lambda x: 0.8 * np.sin(2.6 * x)
    ytr = f(xtr) + rng.normal(0, 0.15, 14)
    xte = rng.uniform(xtr[0], xtr[-1], 200)           # new points from the same range
    yte = f(xte) + rng.normal(0, 0.15, 200)
    ctx = {"deg": 1, "lam": 0.0, "sweep": []}

    def mse(c, x, y):
        return float(np.mean((np.polyval(c, x) - y) ** 2))

    def keys(k):
        if k in ("+", "="):
            ctx["deg"] = min(13, ctx["deg"] + 1)
        elif k == "-":
            ctx["deg"] = max(0, ctx["deg"] - 1)
        elif k == "r":
            ctx["lam"] = 0.0 if ctx["lam"] else 0.01
        else:
            return False
        return True

    def a():
        ctx["sweep"] = []
        for d in range(0, 14):
            ctx["deg"] = d
            c = poly_fit(xtr, ytr, d, ctx["lam"])
            ctx["sweep"].append((d, mse(c, xtr, ytr), mse(c, xte, yte)))
            yield from pause(0.4)
        yield from pause(1.0)
        ctx["deg"] = min(ctx["sweep"], key=lambda s_: s_[2])[0]    # settle on the best degree

    def v():
        d, lam = ctx["deg"], ctx["lam"]
        c = poly_fit(xtr, ytr, d, lam)
        xs = np.linspace(-1.05, 1.05, 80)
        r = R().text("14 noisy points from a smooth wave. Fit polynomials of growing degree (+ / -, or Enter to "
                     "sweep). Low degree is too stiff (underfitting); high degree threads every point and goes "
                     "wild in between (overfitting). Press r to toggle ridge regularization.")
        r.gap().lines(plot(np.c_[xtr, ytr], None, curves=[(xs, np.clip(np.polyval(c, xs), -1.3, 1.3), C["yellow"]),
                                                          (xs, f(xs), ui.lerp(BG, C["green"], 0.45))]))
        tr, te = mse(c, xtr, ytr), mse(c, xte, yte)
        r.kv(f"degree {d}" + (" + ridge" if lam else ""), f"train error {tr:.3f} · test error {te:.3f}",
             "good" if te < 0.05 else "warn" if te < 0.15 else "bad")
        sw = ctx["sweep"]
        if len(sw) > 2:
            r.chart([([min(s[1], 0.4) for s in sw], "dim"), ([min(s[2], 0.4) for s in sw], "lime")], 3, lo=0)
            r.note("grey = train error, always falling. green = test error: a U shape. The bottom of the U is "
                   "the sweet spot. Dim green curve = the truth.")
        return r

    return [Step("Underfit, overfit (try it!)", "", poly_fit, ("np.vander", "lam * np.eye"), view=v, act=a,
                 label="sweep degree 0 → 13", keys=keys, hint=[("+ -", "degree"), ("r", "ridge")])]


# ============================================================ 9. the map
def ch_map(app):
    def v1():
        return (R().text("The families of machine learning, and where each one lives in ZeroLab:", "text", True)
                .gap()
                .table(["family", "learns from", "examples", "where"], [
                    (("supervised", "lime"), "inputs + answers", "regression, classifiers", "this path"),
                    (("unsupervised", "yellow"), "inputs only", "k-means, PCA", "ch 7, Vector DBs"),
                    (("self-supervised", "cyan"), "raw text/images", "GPT, word2vec", "AI from scratch"),
                    (("reinforcement", "magenta"), "rewards", "Q-learning, AlphaGo", "Game AI"),
                    (("generative", "pink"), "examples to imitate", "LLMs, diffusion", "AI from scratch"),
                ], [16, 20, 23, 16])
                .gap().text("Choosing a model, roughly:", "text", True)
                .kv("table of numbers", "start with a random forest or gradient boosting")
                .kv("few examples", "logistic regression, naive Bayes, k-NN")
                .kv("images, audio, text", "neural networks (and pretrained ones)")
                .kv("no labels", "clustering, embeddings + vector search")
                .kv("must explain itself", "a small decision tree or a linear model"))

    def v2():
        return (R().text("Everything you built here, in the libraries people use at work:", "text", True).gap()
                .table(["you built", "scikit-learn", "chapter"], [
                    ("linreg_step", "LinearRegression / SGDRegressor", "1"),
                    ("logreg_train", "LogisticRegression", "2"),
                    ("knn_predict", "KNeighborsClassifier", "3"),
                    ("grow / forest", "DecisionTree / RandomForest", "4"),
                    ("MLP", "MLPClassifier (or PyTorch)", "5"),
                    ("NaiveBayes", "MultinomialNB", "6"),
                    ("kmeans2d", "KMeans", "7"),
                    ("poly_fit(lam)", "PolynomialFeatures + Ridge", "8"),
                ], [16, 32, 8])
                .gap().note("Next steps: try the same models in scikit-learn on a real dataset (Kaggle has free "
                            "notebooks with GPUs), or add a chapter here: SVMs, PCA, gradient boosting and "
                            "CNNs are all open for contributors. See CONTRIBUTING.md."))

    return [Step("The map of ML", "", None, view=v1), Step("In real libraries", "", None, view=v2)]


PATH = Path("ml", "Machine learning", "✺", ACC,
            "regression, trees, forests, k-NN, neural nets, Bayes, clustering: every classic model, live",
            [
                Chapter("reg", "Fit a line", "gradient descent and learning rates", ACC, ch_regression, n=2),
                Chapter("cls", "Classification", "logistic regression and its limits", C["cyan"], ch_classify, n=2),
                Chapter("knn", "Nearest neighbours", "learning by memory", C["blue"], ch_knn, n=1),
                Chapter("trees", "Trees and forests", "questions, overfitting, voting", C["green"], ch_trees, n=2),
                Chapter("nn", "Neural networks", "curved boundaries from simple units", C["purple"], ch_nn, n=2),
                Chapter("bayes", "Naive Bayes", "a spam filter from counting", C["magenta"], ch_bayes, n=2),
                Chapter("cluster", "Clustering", "finding groups with no labels", C["yellow"], ch_cluster, n=2),
                Chapter("fit", "Overfitting", "the one idea behind every model", C["orange"], ch_overfit, n=1),
                Chapter("map", "The map", "which model when, and real libraries", C["pink"], ch_map, n=2),
            ],
            "Every classic family of machine learning built from scratch in NumPy and trained live: linear and "
            "logistic regression, k-NN, decision trees, random forests, neural networks, naive Bayes, k-means, "
            "and the overfitting that haunts them all.")
