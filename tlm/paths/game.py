"""Game AI: build a game, play it, then teach an AI to play it with Q-learning."""
import os
import time

import numpy as np

from .. import data
from ..learn import Chapter, Path, R, Step, award
from ..ui import C

ACC = C["cyan"]
QFILE = os.path.join(data.MODELS, "catch_q.npy")


# ============================================================ the game
class Catch:
    """A ball falls; move the 2-wide paddle to catch it. State = (ball x, ball y, paddle x)."""
    W, H = 7, 9

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.reset()

    def reset(self):
        self.bx = int(self.rng.integers(self.W))
        self.by = 0
        self.px = self.W // 2 - 1
        return self.state()

    def state(self):
        return (self.bx, self.by, self.px)

    def step(self, action):                     # 0 = left, 1 = stay, 2 = right
        self.px = min(max(self.px + action - 1, 0), self.W - 2)
        self.by += 1
        if self.by == self.H - 1:               # ball reached the paddle row
            caught = self.px <= self.bx <= self.px + 1
            return self.state(), (1.0 if caught else -1.0), True
        return self.state(), 0.0, False


def board(env, q=None):
    rows = []
    for y in range(env.H):
        segs = [("│", "dim")]
        for x in range(env.W):
            if (x, y) == (env.bx, env.by):
                segs.append(("◖◗", "yellow"))
            elif y == env.H - 1 and env.px <= x <= env.px + 1:
                segs.append(("██", "cyan"))
            else:
                segs.append((" ·", (C["faint"], None)))
        segs.append(("│", "dim"))
        rows.append(segs)
    rows.append([("└" + "──" * env.W + "┘", "dim")])
    return rows


# ============================================================ Q-learning
def new_q():
    return np.zeros((Catch.W, Catch.H, Catch.W - 1, 3))


def choose(q, s, eps, rng):
    """Epsilon-greedy: usually the best known move, sometimes a random one to keep exploring."""
    if rng.random() < eps:
        return int(rng.integers(3))
    return int(np.argmax(q[s]))


def q_update(q, s, a, r, s2, done, alpha=0.1, gamma=0.95):
    """Bellman update: nudge Q(s,a) toward reward + discounted best future value."""
    target = r if done else r + gamma * np.max(q[s2])
    old = q[s][a]
    q[s][a] = old + alpha * (target - old)
    return old, target, q[s][a]


def train(q, episodes=4000, rng=None):
    rng = rng or np.random.default_rng()
    env = Catch(rng)
    wins = []
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (episodes * 0.6))   # explore a lot at first, then exploit
        s, done = env.reset(), False
        while not done:
            a = choose(q, s, eps, rng)
            s2, r, done = env.step(a)
            q_update(q, s, a, r, s2, done)
            s = s2
        wins.append(r > 0)
        if ep % 40 == 0:
            yield ep, eps, wins, env


# ============================================================ chapters
def ch_build(app):
    ctx = {"env": Catch(), "score": [0, 0], "pending": 1}

    def a_play():
        env = ctx["env"]
        ctx["score"] = [0, 0]
        for _ in range(10):
            env.reset()
            done = False
            while not done:
                t0 = time.time()
                while time.time() - t0 < 0.35:
                    yield
                _, r, done = env.step(ctx["pending"])
                ctx["pending"] = 1
            ctx["score"][0 if r > 0 else 1] += 1
        ctx["over"] = True

    def keys(k):
        if k in ("left", "a"):
            ctx["pending"] = 0
            return True
        if k in ("right", "d"):
            ctx["pending"] = 2
            return True
        return False

    def v1():
        return (R().text("Every game AI starts with an environment: a state, actions, and rewards. Ours is "
                         "'Catch': a ball falls from a random column, you move a paddle left or right, +1 for a "
                         "catch, -1 for a miss. That's the whole Catch class on the right.")
                .gap().lines(board(Catch())))

    def v2():
        r = R().text("Your turn. Enter starts 10 balls. Steer with ← → (or a / d). While a game is running, "
                     "the arrow keys steer instead of changing steps.")
        r.gap().lines(board(ctx["env"]))
        c, m = ctx["score"]
        r.gap().kv("caught", c, "good").kv("missed", m, "bad")
        return r

    return [
        Step("The game", "", Catch, ("def step", "caught ="), view=v1),
        Step("Play it yourself (try it!)", "", Catch.step, ("self.px = min",), view=v2, act=a_play,
             label="play 10 balls", keys=keys, hint=[("← →", "steer")]),
    ]


def ch_random(app):
    ctx = {}

    def a():
        rng = np.random.default_rng()
        env = Catch(rng)
        wins = 0
        for ep in range(1, 501):
            env.reset()
            done = False
            while not done:
                _, r, done = env.step(int(rng.integers(3)))
            wins += r > 0
            if ep % 25 == 0:
                ctx["rand"] = (ep, wins)
                yield

    def v():
        r = R().text("Before training anything, measure a baseline: a player that presses random buttons. "
                     "Enter: 500 games.")
        if "rand" in ctx:
            ep, w = ctx["rand"]
            r.gap().kv("games", ep).bar("catch rate", w / ep, f"{100 * w / ep:.0f}%", ["red", "yellow"])
            r.note("Roughly what you'd get by chance. Anything learned has to beat this.")
        return r

    return [Step("A random player (try it!)", "", Catch.step, ("def step",), view=v, act=a, label="play 500 games")]


def ch_q(app):
    rng = np.random.default_rng(3)
    ctx = {"q": new_q(), "env": Catch(rng), "log": None}

    def a():
        env, q = ctx["env"], ctx["q"]
        if env.by >= env.H - 1 or ctx.get("done"):
            env.reset()
            ctx["done"] = False
        s = env.state()
        act = choose(q, s, 0.3, rng)
        s2, r, done = env.step(act)
        old, target, new = q_update(q, s, act, r, s2, done)
        ctx["log"] = (s, act, r, s2, done, old, target, new)
        ctx["done"] = done

    def v():
        r = R().text("Q-learning keeps a table: for every situation (state) and move (action), how good is it "
                     "in the long run? After each move: Q ← Q + α·(reward + γ·best Q of the next state − Q). "
                     "Enter: one move and one update.")
        r.gap().lines(board(ctx["env"]))
        lg = ctx["log"]
        if lg:
            s, act, rew, s2, done, old, target, new = lg
            r.gap().kv("state (ball x,y, paddle)", s).kv("action", ["left", "stay", "right"][act])
            r.kv("reward", rew, "good" if rew > 0 else ("bad" if rew < 0 else "text"))
            r.kv("target", f"{target:+.3f}" + ("   (game over: just the reward)" if done else "   = reward + 0.95·max Q(next)"))
            r.kv("Q update", f"{old:+.3f} → {new:+.3f}", "cyan")
        r.note(f"The table has {ctx['q'].size:,} numbers, one per (state, action).")
        return r

    return [Step("One update, by hand (try it!)", "", q_update, ("target = ", "q[s][a] = "), view=v, act=a,
                 label="one move + update")]


def ch_train(app):
    ctx = {}

    def a():
        q = new_q()
        ctx["curve"] = []
        last = None
        for ep, eps, wins, env in train(q):
            if len(wins) >= 100:
                ctx["curve"].append(sum(wins[-100:]) / 100)
            ctx["now"] = (ep, eps, env)
            last = wins
            yield
        np.save(QFILE, q)
        rate = sum(last[-200:]) / 200 if last else 0
        ctx["final"] = rate
        if rate > 0.85:
            award(app, 0, "trainer")

    def v():
        r = R().text("4,000 games. At first it explores randomly (ε near 1), then increasingly trusts its table. "
                     "Enter to train and watch the catch rate climb.")
        if "now" in ctx:
            ep, eps, env = ctx["now"]
            r.gap().kv("game", f"{ep:,} / 4,000").bar("exploring (ε)", eps, f"{eps:.2f}", ["purple", "magenta"])
            if ctx["curve"]:
                r.bar("catch rate", ctx["curve"][-1], f"{100 * ctx['curve'][-1]:.0f}%", ["red", "yellow", "green"])
                r.chart([(ctx["curve"], "green")], 6, lo=0, hi=1)
            if "final" in ctx:
                r.good(f"✓ trained: {100 * ctx['final']:.0f}% catch rate. Saved to models/catch_q.npy")
        return r

    return [Step("Train it (try it!)", "", train, ("eps = max", "q_update(q, s, a"), view=v, act=a,
                 label="train 4,000 games")]


def ch_watch(app):
    ctx = {"env": Catch()}

    def a():
        if not os.path.exists(QFILE):
            ctx["msg"] = "train it in the previous chapter first"
            return
        q = np.load(QFILE)
        env = ctx["env"]
        ctx["score"] = [0, 0]
        for _ in range(12):
            s, done = env.reset(), False
            while not done:
                ctx["qv"] = q[s].copy()
                t0 = time.time()
                while time.time() - t0 < 0.25:
                    yield
                s, r, done = env.step(int(np.argmax(q[s])))
            ctx["score"][0 if r > 0 else 1] += 1

    def v1():
        r = R().text("The trained agent, playing greedily. Beside the board is its 'brain': the Q-value of each "
                     "move in the current state. It picks the biggest. Enter: watch 12 games.")
        if ctx.get("msg"):
            return r.warn(ctx["msg"])
        r.gap().lines(board(ctx["env"]))
        if "qv" in ctx:
            qv = ctx["qv"]
            r.gap()
            for name, val in zip(("left", "stay", "right"), qv):
                best = val == qv.max()
                r.bar(("▶ " if best else "  ") + name, (val + 1) / 2, f"{val:+.2f}", ["red", "yellow", "green"], 9)
            c, m = ctx["score"]
            r.kv("caught / missed", f"{c} / {m}", "good")
        return r

    def v2():
        return (R().text("Make it yours: ideas, from easy to hard", "text", True).gap()
                .kv("1. rewards", "give -0.01 per move: does it learn to move less?")
                .kv("2. bigger board", "Catch.W = 11: the table grows; does it still learn?")
                .kv("3. two balls", "the state space explodes: this is where tables stop working")
                .kv("4. a neural net", "replace the table with a small network (deep Q-learning, DQN)")
                .kv("5. your game", "write any game with reset() and step(action) and plug it in")
                .gap().note("All the code is in tlm/paths/game.py. Step 4 is how DeepMind's Atari agents "
                            "worked, and step 5 is how you'd train an AI to play the game you build."))

    return [
        Step("Watch it play (try it!)", "", choose, ("np.argmax(q[s])",), view=v1, act=a, label="watch 12 games"),
        Step("Make it yours", "", None, view=v2),
    ]


PATH = Path("game", "Game AI", "◈", ACC,
            "build a game, then train an AI to master it with reinforcement learning",
            [
                Chapter("build", "Build the game", "states, actions, rewards", ACC, ch_build, n=2),
                Chapter("random", "A random player", "the baseline", C["dim"], ch_random, n=1),
                Chapter("q", "Q-learning", "the Bellman update by hand", C["purple"], ch_q, n=1),
                Chapter("train", "Train it", "4,000 games, live", C["green"], ch_train, n=1),
                Chapter("watch", "Watch it play", "inside the agent's head", C["yellow"], ch_watch, n=2),
            ],
            "Reinforcement learning from zero: build 'Catch', play it yourself, then train an agent with "
            "Q-learning on your Pi and watch its brain decide each move.")
