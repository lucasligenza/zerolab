"""Ship it: Git internals, tests and CI, and running your project as a homelab service."""
import glob
import hashlib
import os
import py_compile
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

from .. import data, netinfo
from ..learn import Chapter, Path, R, Step
from ..ui import C, TextInput

ACC = C["green"]


# ============================================================ 1. git
def blob_hash(text):
    """Exactly how Git names a file's contents: SHA-1 of 'blob <size>\\0<bytes>'."""
    raw = text.encode()
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def git(*args):
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, cwd=data.ROOT)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def toy_commit(message, tree, parent):
    """A commit is a tiny text file: tree, parent, message. Its hash covers all of it."""
    body = f"tree {tree}\nparent {parent}\n\n{message}\n"
    return hashlib.sha1(body.encode()).hexdigest()


def ch_git(app):
    inp = TextInput("hello from my Pi\n", "file contents")
    ctx = {"edit": False}

    def v1():
        h = blob_hash(inp.value)
        r = R().text("Git doesn't store files by name. It stores contents, named by their own SHA-1 hash, in "
                     ".git/objects. Same contents = same name, so nothing is ever stored twice.")
        r.gap().kv("contents", repr(inp.value)).kv("Git's name for it", h, "cyan")
        r.kv("stored at", f".git/objects/{h[:2]}/{h[2:]}")
        real = None
        try:
            real = subprocess.run(["git", "hash-object", "--stdin"], input=inp.value, capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        if real:
            r.kv("real git says", real, "good" if real == h else "bad").good("✓ identical: you just reimplemented "
                                                                              "part of Git")
        else:
            r.note("Install git (sudo apt install git) to check against the real thing.")
        return r

    def a2():
        ctx["edit"] = not ctx["edit"]

    def v2():
        r = R().text("Each commit records its parent's hash, so history is a chain: change anything old and every "
                     "later hash changes. (Sound familiar? The blockchain path uses the same idea.) "
                     "Enter: secretly edit commit 2.")
        msgs = ["first commit", "add tokenizer" + (" (edited!)" if ctx["edit"] else ""), "add transformer",
                "add brain view"]
        parent = "0" * 40
        r.gap()
        for i, m in enumerate(msgs):
            h = toy_commit(m, blob_hash(m), parent)
            changed = ctx["edit"] and i >= 1
            r.lines([[(f"  {h[:10]} ", "bad" if changed else "cyan"), (f"← {parent[:10]}  ", "dim"),
                      (m, "warn" if changed else "text")]])
            parent = h
        if ctx["edit"]:
            r.gap().bad("Every hash from commit 2 onward changed: tampering is obvious.")
        log = git("log", "--oneline", "-6")
        if log:
            r.gap().title("this project's real history:", "yellow").code(log.strip(), "sub")
        return r

    return [
        Step("Content-addressed storage", "Type file contents.", blob_hash, ("hashlib.sha1",), view=v1, inp=inp),
        Step("Commits form a chain (try it!)", "", toy_commit, ("parent {parent}",), view=v2, act=a2,
             label="tamper with commit 2"),
    ]


# ============================================================ 2. tests and CI
def pipeline():
    """A tiny CI runner: the same stages GitHub Actions runs, one after another. Stops at the first failure."""
    root = data.ROOT
    files = [f for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True) if "/." not in f]
    yield "lint", "running", f"compiling {len(files)} files"
    for f in files:
        py_compile.compile(f, doraise=True)
    yield "lint", "pass", f"{len(files)} files compile"
    yield "test", "running", "python -m unittest"
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=root,
                       capture_output=True, text=True, timeout=600)
    last = (r.stderr.strip().splitlines() or ["?"])[-1]
    yield "test", "pass" if r.returncode == 0 else "fail", last
    if r.returncode != 0:
        return
    yield "build", "running", "packaging"
    os.makedirs(os.path.join(root, "dist"), exist_ok=True)
    out = os.path.join(root, "dist", "zerolab.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + glob.glob(os.path.join(root, "*.md")) + glob.glob(os.path.join(root, "tlm", "web", "*")):
            z.write(f, os.path.relpath(f, root))
    yield "build", "pass", f"dist/zerolab.zip ({os.path.getsize(out) / 1024:.0f} KB)"
    yield "deploy", "pass", "ready: copy the zip anywhere and unzip"


def ch_ci(app):
    ctx = {"stages": {}, "t": {}}

    def a1():
        ctx["stages"], ctx["t"] = {}, {}
        t0 = time.time()
        for stage, status, detail in pipeline():
            ctx["stages"][stage] = (status, detail)
            ctx["t"][stage] = time.time() - t0
            yield

    def v1():
        r = R().text("Continuous integration: every change automatically gets linted, tested and built, so "
                     "broken code never reaches 'production'. Enter: run this project's real pipeline on the Pi.")
        icons = {"running": ("…", "warn"), "pass": ("✓", "good"), "fail": ("✗", "bad")}
        r.gap()
        for stage in ("lint", "test", "build", "deploy"):
            if stage in ctx["stages"]:
                st, detail = ctx["stages"][stage]
                ic, col = icons[st]
                r.lines([[(f" {ic} {stage:<8}", col), (f"{ctx['t'][stage]:6.1f}s  ", "dim"), (detail, "text")]])
            else:
                r.lines([[(f" · {stage}", "dim")]])
        r.gap().note("The tests (tests/test_core.py) check the tokenizer, every transformer gradient, the DNS "
                     "parser, and that the security lessons' attacks work only against the vulnerable code.")
        return r

    def v2():
        path = os.path.join(data.ROOT, ".github", "workflows", "ci.yml")
        if not os.path.exists(path):
            path = os.path.join(data.ROOT, "ci", "github-ci.yml")
        r = R().text("Push this project to GitHub and the same pipeline runs on GitHub's machines, on 3 Python "
                     "versions, for every push and pull request. This file is all it takes:")
        try:
            with open(path) as f:
                r.gap().code(f.read().rstrip(), "yellow")
        except OSError:
            r.warn("ci.yml not found")
        r.gap().note("on: when to run · jobs: what to run · runs-on: which machine · steps: the commands. "
                     "A green check appears next to every commit.")
        return r

    return [
        Step("Run the pipeline (try it!)", "", pipeline, ("py_compile.compile", "unittest", "zipfile"), view=v1,
             act=a1, label="run CI on the Pi"),
        Step("GitHub Actions", "", None, view=v2),
    ]


# ============================================================ 3. homelab
def make_unit(user, root, port=8080):
    """A systemd unit: tells Linux how to start, stop and restart your program."""
    return f"""[Unit]
Description=ZeroLab web server
After=network-online.target
Wants=network-online.target

[Service]
User={user}
WorkingDirectory={root}
ExecStart=/usr/bin/python3 {root}/lab.py serve --port {port}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
"""


def health_check(url, seconds=20):
    """What monitoring tools do: poll an endpoint, record latency and failures."""
    t_end = time.time() + seconds
    while time.time() < t_end:
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                ok = r.status == 200
        except OSError:
            ok = False
        yield ok, (time.perf_counter() - t0) * 1000
        time.sleep(0.5)


def ch_homelab(app):
    user = os.environ.get("USER", "pi")
    ctx = {}

    def a1():
        os.makedirs(os.path.join(data.ROOT, "deploy"), exist_ok=True)
        p = os.path.join(data.ROOT, "deploy", "zerolab.service")
        with open(p, "w") as f:
            f.write(make_unit(user, data.ROOT))
        ctx["written"] = p

    def v1():
        r = R().text("Right now the lab server dies when you close SSH. A service starts at boot, restarts if it "
                     "crashes, and logs to the system journal. Enter writes the unit file; then install it:")
        r.gap().code(make_unit(user, data.ROOT).rstrip(), "yellow")
        if ctx.get("written"):
            r.gap().good(f"✓ written to {os.path.relpath(ctx['written'], data.ROOT)}")
        r.gap().code("sudo cp deploy/zerolab.service /etc/systemd/system/", "cyan")
        r.code("sudo systemctl enable --now zerolab", "cyan")
        r.code("journalctl -u zerolab -f        # watch its logs", "cyan")
        return r

    def a2():
        app.ensure_server()
        ctx["hc"] = []
        for ok, ms in health_check("http://127.0.0.1:8080/api/status"):
            ctx["hc"].append((ok, ms))
            yield

    def v2():
        r = R().text("Monitoring: poll the service every half second for 20 s and record whether it answered "
                     "and how fast. Enter starts the lab server if needed, then checks it.")
        hc = ctx.get("hc", [])
        if hc:
            ups = sum(1 for ok, _ in hc if ok)
            r.gap().kv("checks", len(hc)).kv("uptime", f"{100 * ups / len(hc):.1f}%", "good" if ups == len(hc) else "warn")
            r.kv("latency", f"{hc[-1][1]:.1f} ms now, {max(m for _, m in hc):.1f} ms worst")
            r.chart([([m for _, m in hc], "green")], 6, lo=0)
        return r

    def v3():
        ip = netinfo.primary_ip()
        return (R().text("Where to take your homelab next (all of it runs on cheap hardware like this Pi):")
                .gap().kv("remote access", "Tailscale or WireGuard: reach the Pi from anywhere, no open ports")
                .kv("reverse proxy", "Caddy: nice names and automatic HTTPS in front of your services")
                .kv("containers", "Docker: run other people's services without installing them")
                .kv("monitoring", "Uptime Kuma: the health check above, with a dashboard and alerts")
                .kv("backups", "rsync or restic to another machine: the SD card WILL die someday")
                .kv("dashboard", "Homepage or Dashy: one page linking all your services")
                .gap().note(f"Your Pi is at {ip}. Give it a fixed address (DHCP reservation in your router) "
                            "before you build on it."))

    return [
        Step("Run it as a service (try it!)", "", make_unit, ("ExecStart", "Restart=on-failure"), view=v1, act=a1,
             label="write the unit file"),
        Step("Health checks (try it!)", "", health_check, ("urllib.request.urlopen",), view=v2, act=a2,
             label="monitor the lab server"),
        Step("Grow your homelab", "", None, view=v3),
    ]


PATH = Path("ship", "Ship it", "⚙", ACC,
            "Git internals, tests, CI/CD and homelab services: how software reaches production",
            [
                Chapter("git", "Git from the inside", "content hashes and commit chains", C["orange"], ch_git, n=2),
                Chapter("ci", "Tests and CI", "lint → test → build → deploy", ACC, ch_ci, n=2),
                Chapter("homelab", "Homelab services", "systemd, monitoring, what's next", C["cyan"], ch_homelab,
                        n=3),
            ],
            "The production-engineering side: reimplement part of Git, run a real CI pipeline over this "
            "project's own tests, and turn the lab into a monitored service that starts at boot.")
