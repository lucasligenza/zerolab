"""
DevOps: containers from the inside, infrastructure as code, deployments behind a load balancer you
write yourself, observability, SLOs, and chaos, all running live on your Pi.
"""
import collections
import copy
import hashlib
import io
import json
import os
import random
import signal
import socket
import tarfile
import threading
import time
import urllib.request

import numpy as np

from .. import data
from ..learn import Chapter, Path, R, Step
from ..ui import C, TextInput

ACC = C["purple"]
LINUX = os.path.exists("/proc/self/status")


# ============================================================ 1. containers
def namespaces():
    """A container is just a process with its own view of the system (namespaces) and limits (cgroups)."""
    ns = {}
    if os.path.isdir("/proc/self/ns"):
        for n in sorted(os.listdir("/proc/self/ns")):
            try:
                ns[n] = os.readlink(f"/proc/self/ns/{n}")
            except OSError:
                pass
    try:
        with open("/proc/self/cgroup") as f:
            cg = f.read().strip()
    except OSError:
        cg = "?"
    return ns, cg


def limited_child(limit_mb=64, want_mb=128):
    """Fork a child, cap its memory with setrlimit (like a container's memory limit), then try to exceed it."""
    import resource
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        resource.setrlimit(resource.RLIMIT_AS, (limit_mb << 20, limit_mb << 20))
        try:
            blob = bytearray(want_mb << 20)
            msg = f"allocated {len(blob) >> 20} MB?!"
        except MemoryError:
            msg = f"MemoryError: asked for {want_mb} MB, limit is {limit_mb} MB"
        os.write(w, msg.encode())
        os._exit(0)
    os.close(w)
    os.waitpid(pid, 0)
    with os.fdopen(r) as f:
        return pid, f.read()


def layer(files):
    """An image layer is a tar of files, named by the SHA-256 of its bytes. Same files = same layer."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in sorted(files.items()):
            raw = content.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(raw), 0        # fixed time: reproducible builds
            tar.addfile(info, io.BytesIO(raw))
    return "sha256:" + hashlib.sha256(buf.getvalue()).hexdigest(), len(buf.getvalue())


def ch_containers(app):
    ctx = {"ver": 1}

    def v1():
        ns, cg = namespaces()
        r = R().text("Docker isn't magic: a container is an ordinary Linux process that the kernel gives its own "
                     "namespaces (what it can see: processes, network, files, hostname) and cgroups (how much CPU "
                     "and memory it may use). Here are this process's:")
        if not ns:
            return r.warn("Linux only: run this on the Pi.")
        r.gap()
        for k, v in ns.items():
            r.kv(k, v, "cyan")
        r.gap().kv("cgroup", cg.splitlines()[-1] if cg else "?")
        r.note("A process inside a container shows different numbers for some of these. That's the whole trick.")
        return r

    def a2():
        if not hasattr(os, "fork"):
            ctx["lim"] = (None, "needs Linux (run it on the Pi)")
            return
        ctx["lim"] = limited_child()

    def v2():
        r = R().text("'docker run --memory 64m' asks the kernel to cap the process. Enter: fork a child, cap it "
                     "at 64 MB, and have it try to grab 128 MB.")
        if "lim" in ctx:
            pid, msg = ctx["lim"]
            r.gap().kv("child pid", pid or "-").kv("result", msg, "good" if "MemoryError" in msg else "warn")
            r.note("setrlimit limits one process. cgroups (what Docker and Kubernetes use) limit whole groups of "
                   "processes, and can also cap CPU, disk I/O and process counts.")
        return r

    def a3():
        ctx["ver"] += 1

    def v3():
        base = {"etc/os-release": "Debian 12", "usr/bin/python3": "python binary…"}
        deps = {"usr/lib/numpy/__init__.py": "numpy…"}
        code = {"app/lab.py": f"print('ZeroLab v{ctx['ver']}')"}
        r = R().text("An image is a stack of layers, one per Dockerfile step. Layers are content-addressed (like "
                     "Git), so when you change only your code, only the last layer is new: the rest are reused "
                     "from cache. Enter: change the code and rebuild.")
        r.gap()
        for step, files in (("FROM python:3.11-slim", base), ("RUN pip install numpy", deps),
                            ("COPY . /app", code)):
            digest, size = layer(files)
            new = step.startswith("COPY")
            r.lines([[(f"  {step:<24}", "text"), (digest[:23] + "…", "warn" if new and ctx["ver"] > 1 else "cyan"),
                      (f"  {size:,} B", "dim"), ("  ← rebuilt" if new and ctx["ver"] > 1 else "  cached", "dim")]])
        r.gap().note("This is why a Dockerfile copies requirements first and your code last: code changes "
                     "often, dependencies don't.")
        return r

    return [
        Step("A container is a process", "", namespaces, ("/proc/self/ns", "/proc/self/cgroup"), view=v1),
        Step("Resource limits (try it!)", "", limited_child, ("setrlimit", "MemoryError"), view=v2, act=a2,
             label="fork a capped child"),
        Step("Images are layers (try it!)", "", layer, ("hashlib.sha256(buf.getvalue())", "info.mtime"), view=v3,
             act=a3, label="change the code, rebuild"),
    ]


# ============================================================ 2. infrastructure as code
STATE = os.path.join(data.MODELS, "devops_state.json")


def plan(desired, actual):
    """Compare what you declared with what exists. Like 'terraform plan'."""
    changes = []
    for name, spec in desired.items():
        if name not in actual:
            changes.append(("+", name, spec))
        elif actual[name] != spec:
            changes.append(("~", name, {k: (actual[name].get(k), v) for k, v in spec.items()
                                        if actual[name].get(k) != v}))
    for name in actual:
        if name not in desired:
            changes.append(("-", name, actual[name]))
    return changes


def apply(desired, actual):
    """Make reality match the declaration, then remember it. Running it twice changes nothing."""
    for op, name, spec in plan(desired, actual):
        if op == "-":
            del actual[name]
        else:
            actual[name] = copy.deepcopy(desired[name])
    with open(STATE, "w") as f:
        json.dump(actual, f, indent=1)
    return actual


def ch_iac(app):
    rep = TextInput("3", "web replicas")

    def load():
        try:
            with open(STATE) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def desired():
        try:
            n = max(0, min(20, int(rep.value or 0)))
        except ValueError:
            n = 1
        d = {"network/lab": {"cidr": "10.0.0.0/24"},
             "service/web": {"image": "zerolab:2", "replicas": n, "port": 8080},
             "service/db": {"image": "postgres:16", "replicas": 1}}
        if n == 0:
            d.pop("service/web")
        return d

    def a():
        os.makedirs(data.MODELS, exist_ok=True)
        apply(desired(), load())

    def v():
        actual, want = load(), desired()
        changes = plan(want, actual)
        r = R().text("Infrastructure as code: you declare WHAT should exist (Terraform, Kubernetes YAML, "
                     "Ansible), and a tool works out HOW to get there. Type a replica count above (0 removes "
                     "the service), read the plan, press Enter to apply. Apply twice: nothing changes.")
        r.gap().title("desired (your code):", "yellow").code(json.dumps(want, indent=None)[:200], "sub")
        r.gap().title("plan:", "yellow")
        if not changes:
            r.good("  no changes. Reality matches the code (idempotent).")
        for op, name, spec in changes:
            col = {"+": "good", "~": "warn", "-": "bad"}[op]
            r.lines([[(f"  {op} {name:<14}", col), (json.dumps(spec)[:70], "text")]])
        r.gap().kv("state file", os.path.relpath(STATE, data.ROOT)).kv("resources in state", len(actual))
        return r

    return [Step("Plan and apply (try it!)", "Type a number, read the plan, Enter applies it.", plan,
                 ("changes.append((\"+\"", "changes.append((\"~\"", "changes.append((\"-\""), view=v, act=a,
                 label="apply the plan", inp=rep)]


# ============================================================ 3. deployments
class Backend:
    """One instance of a web service: answers every request with its name and version."""
    def __init__(self, port, version, slow=0.0):
        self.port, self.version, self.slow, self.alive = port, version, slow, True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))             # port 0 = let the OS pick a free one
        self.port = self.sock.getsockname()[1]
        self.sock.listen(32)
        self.sock.settimeout(0.3)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while self.alive:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                conn.settimeout(2)
                conn.recv(4096)
                if self.slow and random.random() < 0.1:
                    time.sleep(self.slow)                # sometimes slow, like real services
                body = f"{self.version} from :{self.port}".encode()
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(body)).encode() +
                             b"\r\nConnection: close\r\n\r\n" + body)
            except OSError:
                pass
            finally:
                conn.close()

    def stop(self):
        self.alive = False
        _close(self.sock)


def _close(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)                   # wakes up a thread blocked in accept()
    except OSError:
        pass
    sock.close()


class LoadBalancer:
    """Accepts each request and forwards it to a healthy backend, picked by weighted round robin."""
    def __init__(self, port=0):
        self.backends, self.weights = [], {}
        self.down = set()
        self.i = 0
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(64)
        self.sock.settimeout(0.3)
        self.running = True
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._health, daemon=True).start()

    def pick(self):
        with self.lock:
            pool = [b for b in self.backends if b.port not in self.down]
            pool = [b for b in pool for _ in range(self.weights.get(b.port, 1))]
            if not pool:
                return None
            self.i += 1
            return pool[self.i % len(pool)]

    def _health(self):
        while self.running:                               # probe every backend twice a second
            for b in list(self.backends):
                try:
                    socket.create_connection(("127.0.0.1", b.port), timeout=0.3).close()
                    self.down.discard(b.port)
                except OSError:
                    self.down.add(b.port)
            time.sleep(0.5)

    def _accept(self):
        while self.running:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._proxy, args=(conn,), daemon=True).start()

    def _proxy(self, conn):
        try:
            conn.settimeout(3)
            req = conn.recv(4096)
            for _ in range(2):                            # one retry on another backend
                b = self.pick()
                if b is None:
                    break
                try:
                    up = socket.create_connection(("127.0.0.1", b.port), timeout=2)
                    up.sendall(req)
                    resp = b""
                    while True:
                        chunk = up.recv(4096)
                        if not chunk:
                            break
                        resp += chunk
                    up.close()
                    conn.sendall(resp)
                    return
                except OSError:
                    self.down.add(b.port)                 # passive health check: mark it and retry
            conn.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except OSError:
            pass
        finally:
            conn.close()

    def stop(self):
        self.running = False
        _close(self.sock)


class Fleet:
    """Everything for the deployment chapters: backends, the load balancer, and steady traffic."""
    def __init__(self):
        self.lb = LoadBalancer()
        self.log = collections.deque(maxlen=4000)       # (time, version or 'error', latency ms)
        self.on = True
        threading.Thread(target=self._traffic, daemon=True).start()

    def add(self, version, slow=0.0):
        b = Backend(0, version, slow)
        with self.lb.lock:
            self.lb.backends.append(b)
        return b

    def remove(self, b):
        with self.lb.lock:
            if b in self.lb.backends:
                self.lb.backends.remove(b)
            self.lb.down.discard(b.port)
            self.lb.weights.pop(b.port, None)
        b.stop()

    def _traffic(self):
        while self.on:
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.lb.port}/", timeout=3) as r:
                    who = r.read().decode().split()[0]
            except Exception:
                who = "error"
            self.log.append((time.time(), who, (time.perf_counter() - t0) * 1000))
            time.sleep(0.04)

    def recent(self, seconds=3):
        now = time.time()
        return [x for x in list(self.log) if now - x[0] < seconds]

    def stop(self):
        self.on = False
        for b in list(self.lb.backends):
            b.stop()
        self.lb.stop()


_FLEET = {}


def fleet():
    if "f" not in _FLEET:
        f = Fleet()
        for _ in range(3):
            f.add("v1", slow=0.25)
        _FLEET["f"] = f
    return _FLEET["f"]


def stop_fleet():
    f = _FLEET.pop("f", None)
    if f:
        f.stop()


def traffic_view(r, f):
    rec = f.recent(3)
    total = len(rec) or 1
    counts = collections.Counter(w for _, w, _ in rec)
    r.gap().title(f"live traffic, last 3 s ({len(rec)} requests through the load balancer on :{f.lb.port})",
                  "yellow")
    for who in sorted(counts):
        col = {"v1": "cyan", "v2": "green", "error": "bad"}.get(who, "text")
        r.bar(who, counts[who] / total, f"{100 * counts[who] / total:5.1f}%", [col, col], 8)
    r.gap().title("backends:", "dim")
    for b in list(f.lb.backends):
        down = b.port in f.lb.down
        w = f.lb.weights.get(b.port, 1)
        r.lines([[(f"  :{b.port}  ", "text"), (b.version, "green" if b.version == "v2" else "cyan"),
                  (f"  weight {w}", "dim"), ("  DOWN" if down else "  healthy", "bad" if down else "good")]])
    errs = [x for x in f.log if x[1] == "error"]
    r.kv("errors since start", len(errs), "good" if not errs else "bad")
    return r


def rolling_update(f, version="v2"):
    """Replace instances one at a time, waiting for each new one to be healthy. No downtime."""
    for old in [b for b in list(f.lb.backends) if b.version != version]:
        new = f.add(version, slow=0.25)
        while new.port in f.lb.down or not _healthy(new.port):
            yield f"starting :{new.port}"
        yield f"draining :{old.port}"
        f.remove(old)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            yield f"replaced :{old.port} → :{new.port}"


def _healthy(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def ch_deploy(app):
    ctx = {"status": ""}

    def a1():
        fleet()

    def v1():
        r = R().text("Real services run several identical instances behind a load balancer, so one can fail or "
                     "be replaced without users noticing. Enter starts 3 instances of v1, a load balancer written "
                     "in this file, and a steady stream of test traffic.")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    def a2():
        f = fleet()
        for msg in rolling_update(f):
            ctx["status"] = msg
            yield
        ctx["status"] = "rollout complete"

    def v2():
        r = R().text("Rolling update: start one v2, wait until it's healthy, drain one v1, repeat. Watch the "
                     "traffic shift to v2 with zero errors. Enter to roll out.")
        if ctx["status"]:
            r.gap().kv("rollout", ctx["status"], "warn" if "complete" not in ctx["status"] else "good")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    def a3():
        f = fleet()
        old = [b for b in f.lb.backends if b.version == "v1"]
        new = [b for b in f.lb.backends if b.version == "v2"]
        if not new:
            new = [f.add("v2", slow=0.25)]
        if not old:
            old = [f.add("v1", slow=0.25) for _ in range(2)]
        w_old = max(1, round(9 * len(new) / len(old)))   # old versions get ~90% of the total weight
        for b in old:
            f.lb.weights[b.port] = w_old
        for b in new:
            f.lb.weights[b.port] = 1

    def v3():
        r = R().text("Canary: send a small slice of traffic (~10%) to the new version, watch its errors and "
                     "latency, and only then roll out fully. If the canary sickens, you've hurt a few users, not "
                     "all of them. Enter: set up a v1 / v2 canary.")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    def a4():
        f = fleet()
        target = "v1" if any(b.version == "v2" and f.lb.weights.get(b.port, 1) > 1 for b in f.lb.backends) else "v2"
        if not any(b.version == target for b in f.lb.backends):
            for _ in range(2):
                f.add(target, slow=0.25)
        for b in f.lb.backends:
            f.lb.weights[b.port] = 10 if b.version == target else 0
        ctx["bg"] = target

    def v4():
        r = R().text("Blue-green: keep two full environments, flip ALL traffic at once by changing the router, "
                     "and flip back instantly if something breaks. Enter flips between v1 and v2.")
        if ctx.get("bg"):
            r.gap().kv("live environment", ctx["bg"], "good")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    steps = [
        Step("A load balancer (try it!)", "", LoadBalancer, ("def pick", "def _proxy", "self.down.add(b.port)"),
             view=v1, act=a1, label="start 3 instances + load balancer"),
        Step("Rolling update (try it!)", "", rolling_update, ("_healthy(new.port)", "f.remove(old)"), view=v2,
             act=a2, label="roll out v2"),
        Step("Canary release (try it!)", "", LoadBalancer.pick, ("self.weights.get",), view=v3, act=a3,
             label="90/10 canary"),
        Step("Blue-green (try it!)", "", LoadBalancer.pick, ("pool = ",), view=v4, act=a4, label="flip traffic"),
    ]
    steps[0].cleanup = stop_fleet
    return steps


# ============================================================ 4. observability
def percentiles(values, ps=(50, 90, 95, 99)):
    """Averages hide pain. Percentiles say: 99% of requests were at least this fast."""
    if not values:
        return {}
    arr = np.sort(np.asarray(values))
    return {p: float(arr[min(len(arr) - 1, int(len(arr) * p / 100))]) for p in ps}


def ch_obs(app):
    slo = TextInput("99.9", "availability target, %")
    ctx = {}

    def a1():
        fleet()

    def v1():
        r = R().text("The three pillars: logs (what happened), metrics (numbers over time) and traces (one "
                     "request's journey). Here are metrics from the live test traffic. 10% of requests hit a "
                     "slow path, so the average looks fine while some users wait. Enter starts traffic if needed.")
        if "f" not in _FLEET:
            return r
        lat = [ms for _, who, ms in _FLEET["f"].recent(20) if who != "error"]
        if len(lat) < 10:
            return r.note("collecting…")
        pc = percentiles(lat)
        r.gap().kv("requests (20 s)", len(lat)).kv("average", f"{np.mean(lat):.1f} ms")
        for p, v in pc.items():
            r.bar(f"p{p}", v / max(pc.values()), f"{v:.1f} ms", ["green", "yellow", "red"], 6)
        hist = np.histogram(lat, bins=40)[0]
        r.gap().text("latency histogram:", "dim").strip("", hist - hist.mean())
        r.note("Dashboards show p95/p99 for this reason: they're the users who complain.")
        return r

    def v2():
        try:
            target = max(0.0, min(99.9999, float(slo.value))) / 100
        except ValueError:
            target = 0.999
        budget = (1 - target) * 30 * 24 * 60
        r = R().text("An SLO is a promise: 'available 99.9% of the time'. The 0.1% left over is the error "
                     "budget: you can spend it on risky deploys. When it's gone, you stop shipping and fix "
                     "reliability. Type a target.")
        r.gap().kv("target", f"{target * 100:.4g}%").kv("allowed downtime", f"{budget:,.1f} min / 30 days", "cyan")
        r.kv("per day", f"{budget / 30 * 60:,.1f} s")
        if "f" in _FLEET:
            rec = list(_FLEET["f"].log)
            if rec:
                err = sum(1 for _, w, _ in rec if w == "error") / len(rec)
                burn = err / max(1e-9, 1 - target)
                r.gap().kv("error rate now", f"{err * 100:.3f}%")
                r.bar("budget burn", min(1.0, burn), f"{burn:.1f}× the allowed rate",
                      ["green", "yellow", "red"], 13)
        r.gap().note("Each extra 9 cuts the budget tenfold: 99.99% leaves about 4 minutes a month.")
        return r

    def v3():
        r = R().text("Alerts should fire on symptoms users feel, and only when sustained. This rule checks the "
                     "live traffic every second: 'p95 latency over 150 ms for 5 checks in a row, or any errors'.")
        if "f" not in _FLEET:
            return r.warn("start traffic in step 1")
        hist = ctx.setdefault("p95", collections.deque(maxlen=60))
        now = time.time()
        if now - ctx.get("t", 0) > 1:
            ctx["t"] = now
            lat = [ms for _, w, ms in _FLEET["f"].recent(1) if w != "error"]
            hist.append(percentiles(lat).get(95, 0) if lat else 0)
        firing = len(hist) >= 5 and all(v > 150 for v in list(hist)[-5:])
        errs = sum(1 for _, w, _ in _FLEET["f"].recent(5) if w == "error")
        r.gap().chart([(list(hist), "yellow")], 6, lo=0)
        r.kv("p95 now", f"{hist[-1]:.0f} ms" if hist else "-")
        if firing or errs:
            r.bad(f"🔔 ALERT: {'p95 high' if firing else ''} {'errors: ' + str(errs) if errs else ''}".replace("🔔 ", "! "))
        else:
            r.good("✓ quiet: no alert")
        r.note("Try the chaos chapter next, and come back to see this fire.")
        return r

    return [
        Step("Metrics and percentiles (try it!)", "", percentiles, ("np.sort",), view=v1, act=a1,
             label="start traffic"),
        Step("SLOs and error budgets", "Type an availability target.", None, view=v2, inp=slo),
        Step("Alerts", "", percentiles, ("def percentiles",), view=v3),
    ]


# ============================================================ 5. chaos
def kill_random(f):
    """Chaos engineering: break something on purpose, in a controlled way, and check the system copes."""
    alive = [b for b in f.lb.backends if b.alive]
    if not alive:
        return None
    victim = random.choice(alive)
    victim.stop()                                         # the process 'crashes'; the LB still lists it
    return victim.port


def ch_chaos(app):
    ctx = {"killed": []}

    def a1():
        f = fleet()
        port = kill_random(f)
        if port:
            ctx["killed"].append((time.strftime("%H:%M:%S"), port))

    def a2():
        f = fleet()
        dead = [b for b in f.lb.backends if not b.alive]
        for b in dead:
            f.remove(b)
            f.add(b.version, slow=0.25)                   # what an orchestrator (Kubernetes) does for you

    def v1():
        r = R().text("Kill an instance without warning. The load balancer's health checks should notice within "
                     "half a second and route around it, and its retry should hide the failure from users. "
                     "Enter kills one (again and again: how many can you lose?).")
        for t, p in ctx["killed"][-5:]:
            r.text(f"{t}  killed :{p}", "bad")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    def v2():
        r = R().text("Self-healing: an orchestrator notices dead instances and starts replacements to get back to "
                     "the declared count (infrastructure as code again). Enter replaces every dead instance.")
        if "f" in _FLEET:
            traffic_view(r, _FLEET["f"])
        return r

    def v3():
        return (R().text("When things break for real, teams write a blameless postmortem. A template:", "text").gap()
                .kv("summary", "what users saw, and for how long")
                .kv("timeline", "detected → mitigated → resolved, with times")
                .kv("root cause", "keep asking 'why' (the 5 whys), and blame systems, not people")
                .kv("what went well", "e.g. health checks routed around the dead instance in 0.5 s")
                .kv("what went badly", "e.g. no alert fired; nobody knew for 10 minutes")
                .kv("action items", "each with an owner and a date")
                .gap().note("Practise on the chaos step above: kill two instances, write the postmortem in "
                            "data/notes/, then search it in the AI path."))

    steps = [
        Step("Kill an instance (try it!)", "", kill_random, ("victim.stop()",), view=v1, act=a1,
             label="kill a random instance"),
        Step("Self-healing (try it!)", "", LoadBalancer._health, ("self.down.add",), view=v2, act=a2,
             label="replace dead instances"),
        Step("The postmortem", "", None, view=v3),
    ]
    steps[0].cleanup = stop_fleet
    return steps


def _live(ch, label):
    ch.live_label = label
    return ch


PATH = Path("devops", "DevOps", "⟳", ACC,
            "containers, infrastructure as code, zero-downtime deploys, observability and chaos",
            [
                Chapter("cont", "Containers from the inside", "namespaces, limits, image layers", C["cyan"],
                        ch_containers, n=3),
                Chapter("iac", "Infrastructure as code", "declare, plan, apply", C["green"], ch_iac, n=1),
                _live(Chapter("deploy", "Deployments", "load balancing, rolling, canary, blue-green", ACC,
                              ch_deploy, n=4), "Live · real servers running on this Pi"),
                _live(Chapter("obs", "Observability", "percentiles, SLOs, error budgets, alerts", C["yellow"],
                              ch_obs, n=3), "Live · metrics from real traffic"),
                _live(Chapter("chaos", "Chaos and incidents", "break it on purpose, heal it, write it up",
                              C["red"], ch_chaos, n=3), "Live · real servers running on this Pi"),
            ],
            "Run a small production system on your Pi: a load balancer you wrote, several instances, steady "
            "traffic. Then deploy new versions with zero downtime, measure it like an SRE, and break it on "
            "purpose.")
