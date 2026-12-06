"""How computers work: processes, memory, caches, cores, heat, storage and GPUs, measured on your Pi."""
import multiprocessing as mp
import os
import platform
import subprocess
import tempfile
import threading
import time

import numpy as np

from .. import data, netinfo
from ..learn import Chapter, Path, R, Step
from ..ui import C

try:
    import resource                                     # Linux/macOS only
except ImportError:
    resource = None

ACC = C["lime"]
LINUX = platform.system() == "Linux"


def read_status(pid="self"):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                out[k] = v.strip()
    except OSError:
        pass
    return out


# ============================================================ 1. processes
def ancestry():
    """Walk from this process up to PID 1 (the first process the kernel starts)."""
    chain, pid = [], str(os.getpid())
    while pid and pid != "0":
        st = read_status(pid)
        if not st:
            break
        chain.append((pid, st.get("Name", "?")))
        pid = st.get("PPid")
    return chain


def fork_children(n=3):
    """fork() copies this whole process. Both copies continue from the same line."""
    r, w = os.pipe()
    kids = []
    for i in range(n):
        pid = os.fork()
        if pid == 0:                                    # we are the child
            os.close(r)
            os.write(w, f"{i}:{os.getpid()}:{os.getppid()}\n".encode())
            os._exit(0)                                 # leave immediately
        kids.append(pid)                                # we are the parent
    os.close(w)
    for pid in kids:
        os.waitpid(pid, 0)                              # collect the child (or it becomes a zombie)
    with os.fdopen(r) as f:
        return [line.strip().split(":") for line in f if line.strip()]


def top_processes(n=10):
    rows = []
    for pid in os.listdir("/proc") if LINUX else []:
        if pid.isdigit():
            st = read_status(pid)
            rss = st.get("VmRSS", "0 kB").split()[0]
            if rss.isdigit():
                rows.append((int(rss), pid, st.get("Name", "?"), st.get("Threads", "?")))
    return sorted(rows, reverse=True)[:n]


def ch_proc(app):
    ctx = {}

    def v1():
        st = read_status()
        r = R().text("A program on disk becomes a process when the OS loads it: its own memory, an ID, open "
                     "files, and at least one thread. This is the lab itself, read from /proc/self/status:")
        r.gap()
        for k in ("Name", "Pid", "PPid", "Threads", "VmSize", "VmRSS", "State"):
            r.kv(k, st.get(k, "?"))
        r.gap().title("family tree, up to the first process:", "yellow")
        for pid, name in ancestry():
            r.lines([[(f"  {pid:>7}  ", "dim"), (name, "cyan")]])
        return r

    def a2():
        if not hasattr(os, "fork"):
            ctx["kids"] = "fork() doesn't exist on Windows: it uses spawn instead. Run the lab on the Pi."
            return
        ctx["kids"] = fork_children()

    def v2():
        r = R().text("Unix makes new processes by fork(): an instant copy of the parent. The child then usually "
                     "calls exec() to become a different program. That's what your shell does for every command. "
                     f"Enter: fork 3 children. (Parent PID {os.getpid()})")
        k = ctx.get("kids")
        if isinstance(k, str):
            return r.warn(k)
        if k:
            r.gap()
            for i, pid, ppid in k:
                r.lines([[(f"  child {i}  ", "text"), (f"pid {pid}", "green"), (f"   parent {ppid}", "dim")]])
            r.gap().note("Each child got a new PID but the same parent. waitpid() collected their exit status.")
        return r

    def v3():
        rows = top_processes()
        r = R().text("Every running program, and how much real memory (resident set) it's using right now:")
        if not rows:
            return r.warn("Linux only")
        hi = rows[0][0] or 1
        r.gap()
        for rss, pid, name, thr in rows:
            r.bar(f"{name[:14]} ({pid})", rss / hi, f"{rss / 1024:.1f} MB · {thr} thr", ["green", "lime"], 22)
        return r

    return [
        Step("You are a process", "", ancestry, ("read_status(pid)", "st.get(\"PPid\")"), view=v1),
        Step("fork() (try it!)", "", fork_children, ("os.fork()", "os.waitpid"), view=v2, act=a2,
             label="fork 3 children"),
        Step("Who's using the Pi", "", top_processes, ("VmRSS",), view=v3),
    ]


# ============================================================ 2. memory
def rss_mb():
    st = read_status()
    v = st.get("VmRSS", "0 kB").split()[0]
    return int(v) / 1024 if v.isdigit() else 0.0


def lazy_memory(mb=24, steps=12):
    """Ask for memory, then touch it a slice at a time. RAM is only used once you touch it."""
    before = rss_mb()
    faults0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt if resource else 0
    arr = np.empty(mb * 1024 * 1024 // 8)              # virtual: reserved, not yet real
    yield before, rss_mb(), 0, 0
    chunk = len(arr) // steps
    for i in range(steps):
        arr[i * chunk:(i + 1) * chunk] = 1.0            # writing forces real pages to be mapped in
        faults = (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults0) if resource else 0
        yield before, rss_mb(), (i + 1) / steps, faults
    del arr


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                out[k] = int(v.split()[0]) / 1024
    except OSError:
        pass
    return out


def ch_mem(app):
    ctx = {}

    def a1():
        ctx["pts"] = []
        for before, now, frac, faults in lazy_memory():
            ctx["pts"].append(now)
            ctx["last"] = (before, now, frac, faults)
            yield
            time.sleep(0.15)

    def v1():
        r = R().text("Programs see 'virtual memory': a private address space. The OS only gives it real RAM "
                     "one 4 KB page at a time, the first time each page is touched (a 'page fault'). Enter: "
                     "reserve 24 MB, then touch it slice by slice.")
        if "last" in ctx:
            before, now, frac, faults = ctx["last"]
            r.gap().bar("touched", frac, f"{frac * 24:.0f} of 24 MB", ["green", "lime"])
            r.kv("resident memory", f"{now:.1f} MB (started {before:.1f})", "cyan").kv("page faults", f"{faults:,}")
            r.chart([(ctx["pts"], "lime")], 6)
            r.note("Right after the reserve, memory barely moved. Each touched slice costs ~512 page faults.")
        return r

    def v2():
        m = meminfo()
        r = R().text("The whole machine's memory, from /proc/meminfo. 'Available' counts file cache that can be "
                     "freed instantly, which is why Linux looks 'full' but isn't.")
        if not m:
            return r.warn("Linux only")
        tot = m.get("MemTotal", 1)
        r.gap().kv("total", f"{tot:.0f} MB")
        for k, col in (("MemAvailable", "green"), ("Cached", "cyan"), ("MemFree", "lime")):
            r.bar(k, m.get(k, 0) / tot, f"{m.get(k, 0):.0f} MB", [col, col], 14)
        r.kv("swap", f"{m.get('SwapTotal', 0):.0f} MB total, {m.get('SwapTotal', 0) - m.get('SwapFree', 0):.0f} used")
        r.kv("page size", f"{os.sysconf('SC_PAGE_SIZE')} bytes" if hasattr(os, "sysconf") else "?")
        return r

    return [
        Step("Virtual memory (try it!)", "", lazy_memory, ("np.empty", "arr[i * chunk"), view=v1, act=a1,
             label="reserve and touch 24 MB"),
        Step("The machine's memory", "", meminfo, ("/proc/meminfo",), view=v2),
    ]


# ============================================================ 3. caches
def access_time(size_bytes, n=300_000, rng=None):
    """Average time to read one random element from an array of the given size."""
    rng = rng or np.random.default_rng(0)
    arr = np.ones(max(1, size_bytes // 4), dtype=np.int32)
    idx = rng.integers(0, len(arr), n).astype(np.intp)  # random order defeats the prefetcher
    arr[idx].sum()                                      # warm up
    t0 = time.perf_counter()
    for _ in range(3):
        arr[idx].sum()
    return (time.perf_counter() - t0) / (3 * n) * 1e9


def ch_cache(app):
    ctx = {}
    sizes = [2 ** k for k in range(12, 25)]               # 4 KB .. 16 MB

    def a():
        ctx["res"] = []
        for s in sizes:
            ctx["res"].append((s, access_time(s)))
            yield

    def v():
        r = R().text("The CPU is far faster than RAM, so it keeps recently used data in small, fast caches. The "
                     "Pi Zero 2 W's cores each have 32 KB of L1, and share 512 KB of L2. Enter: read random "
                     "elements from arrays of growing size and time each read.")
        res = ctx.get("res", [])
        if res:
            r.gap()
            hi = max(t for _, t in res)
            for s, t in res:
                lab = f"{s // 1024} KB" if s < 1 << 20 else f"{s >> 20} MB"
                tag = " ← fits in L1" if s <= 32 * 1024 else (" ← fits in L2" if s <= 512 * 1024 else "")
                r.bar(lab, t / hi, f"{t:5.1f} ns{tag}", ["green", "yellow", "red"], 8)
            r.gap().note("When the array stops fitting in a cache, every read waits for the next level. Same code, "
                         "several times slower. GPUs and fast software are designed around this.")
        return r

    return [Step("Feel the caches (try it!)", "", access_time, ("rng.integers", "arr[idx].sum()"), view=v, act=a,
                 label="sweep 4 KB → 16 MB")]


# ============================================================ 4. parallelism
def busy(n):
    s = 0
    for i in range(n):
        s += i * i % 7
    return s


def race(n=600_000, workers=4):
    """Same work three ways: one after another, threads, processes."""
    t0 = time.perf_counter()
    for _ in range(workers):
        busy(n)
    seq = time.perf_counter() - t0
    yield "sequential", seq
    t0 = time.perf_counter()
    ts = [threading.Thread(target=busy, args=(n,)) for _ in range(workers)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    yield "4 threads", time.perf_counter() - t0
    t0 = time.perf_counter()
    with mp.Pool(workers) as pool:
        pool.map(busy, [n] * workers)
    yield "4 processes", time.perf_counter() - t0


def ch_par(app):
    ctx = {}

    def a():
        ctx["res"] = []
        for name, t in race():
            ctx["res"].append((name, t))
            yield

    def v():
        r = R().text(f"This Pi has {os.cpu_count()} cores. Python threads take turns holding the GIL (global "
                     "interpreter lock), so CPU-heavy threads don't run in parallel. Separate processes each have "
                     "their own interpreter. Enter: the same work, three ways.")
        res = ctx.get("res", [])
        if res:
            base = res[0][1]
            hi = max(t for _, t in res)
            r.gap()
            for name, t in res:
                r.bar(name, t / hi, f"{t:.2f} s  ({base / t:.1f}× speed)", ["green", "yellow", "red"], 13)
            r.gap().note("NumPy, and other code written in C, release the GIL, so threads do help there.")
        return r

    return [Step("Threads vs processes (try it!)", "", race, ("threading.Thread", "mp.Pool"), view=v, act=a,
                 label="race them")]


# ============================================================ 5. heat
def cpu_freq():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            return int(f.read()) / 1000
    except (OSError, ValueError):
        return None


def throttled():
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1]
    except (OSError, subprocess.SubprocessError):
        return None


def _burn(stop):
    while not stop.is_set():
        busy(20_000)


def stress(seconds=40, cool=12):
    """Load every core, then let it cool, sampling temperature and clock speed."""
    stop = mp.Event()
    procs = [mp.Process(target=_burn, args=(stop,), daemon=True) for _ in range(os.cpu_count() or 1)]
    [p.start() for p in procs]
    t0 = time.time()
    try:
        while time.time() - t0 < seconds + cool:
            if time.time() - t0 >= seconds and not stop.is_set():
                stop.set()
            yield time.time() - t0, netinfo.cpu_temp(), cpu_freq(), not stop.is_set()
            time.sleep(0.5)
    finally:
        stop.set()
        [p.join(timeout=2) for p in procs]


def ch_heat(app):
    ctx = {}

    def a():
        ctx["temp"], ctx["freq"] = [], []
        for t, temp, freq, loaded in stress():
            ctx["temp"].append(temp or 0)
            ctx["freq"].append(freq or 0)
            ctx["now"] = (t, temp, freq, loaded)
            yield
        ctx["thr"] = throttled()

    def v():
        r = R().text("Work turns into heat. When the chip gets too hot (about 80-85 °C on a Pi) it lowers its "
                     "clock speed to protect itself: thermal throttling. Enter: 40 s with every core at 100%, "
                     "then 12 s of cooling.")
        if "now" in ctx:
            t, temp, freq, loaded = ctx["now"]
            r.gap().kv("phase", "LOAD: all cores busy" if loaded else "cooling", "bad" if loaded else "good")
            r.kv("time", f"{t:.0f} s").kv("temperature", f"{temp:.1f} °C" if temp else "n/a", "orange")
            r.kv("clock", f"{freq:.0f} MHz" if freq else "n/a", "cyan")
            r.chart([(ctx["temp"], "orange")], 5)
            if any(ctx["freq"]):
                r.chart([(ctx["freq"], "cyan")], 4)
            if ctx.get("thr"):
                r.kv("throttle flags", ctx["thr"], "good" if ctx["thr"] == "0x0" else "warn")
            r.note("orange = temperature, blue = clock speed. A heatsink keeps the clock flat.")
        return r

    return [Step("Heat and clock speed (try it!)", "", stress, ("mp.Process", "netinfo.cpu_temp()"), view=v, act=a,
                 label="stress all cores for 40 s")]


# ============================================================ 6. storage
def disk_test(mb=16):
    """Write then read a file, forcing it all the way to the SD card with fsync."""
    path = os.path.join(data.MODELS, "_disk_test.bin")
    os.makedirs(data.MODELS, exist_ok=True)
    block = os.urandom(1 << 20)
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        for _ in range(mb):
            f.write(block)
        f.flush()
        os.fsync(f.fileno())                            # don't stop at the RAM cache: hit the card
    write = mb / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        while f.read(1 << 20):
            pass
    read = mb / (time.perf_counter() - t0)
    t0, n = time.perf_counter(), 0
    with open(path, "r+b") as f:
        while time.perf_counter() - t0 < 2:
            f.seek((n * 7919 % mb) << 20)
            f.write(block[:4096])
            os.fsync(f.fileno())                        # one small durable write at a time
            n += 1
    iops = n / (time.perf_counter() - t0)
    os.remove(path)
    return write, read, iops


def links_demo():
    d = tempfile.mkdtemp()
    a = os.path.join(d, "original.txt")
    with open(a, "w") as f:
        f.write("hello")
    os.link(a, os.path.join(d, "hardlink.txt"))         # a second name for the SAME inode
    os.symlink(a, os.path.join(d, "symlink.txt"))       # a tiny file that points at a name
    out = []
    for n in ("original.txt", "hardlink.txt", "symlink.txt"):
        st = os.lstat(os.path.join(d, n))
        out.append((n, st.st_ino, st.st_nlink, st.st_size))
    for n in os.listdir(d):
        os.remove(os.path.join(d, n))
    os.rmdir(d)
    return out


def ch_disk(app):
    ctx = {}

    def a():
        ctx["disk"] = None
        yield
        ctx["disk"] = disk_test()

    def v1():
        r = R().text("The SD card is the Pi's slowest part. Big sequential writes are OK. Small writes that must "
                     "be durable (what databases do) are much slower. Enter: a 16 MB test (cleaned up after).")
        d = ctx.get("disk")
        if d:
            w, rd, iops = d
            r.gap().kv("sequential write", f"{w:.1f} MB/s", "orange").kv("read (may be cached)", f"{rd:.0f} MB/s")
            r.kv("small durable writes", f"{iops:.0f} per second", "cyan")
            r.note("For comparison a decent NVMe SSD does thousands of MB/s and tens of thousands of these "
                   "writes per second.")
        return r

    def v2():
        r = R().text("Files are really inodes (the data + metadata). A name is just a link to an inode. A hard "
                     "link is a second name for the same inode. A symlink is a separate file holding a path.")
        r.gap().table(["name", "inode", "links", "size"],
                      [(n, (str(i), "cyan"), str(lk), f"{s} B") for n, i, lk, s in links_demo()], [14, 12, 6, 8])
        r.gap().note("Same inode number = same file. Delete original.txt and hardlink.txt still works; "
                     "symlink.txt breaks.")
        return r

    return [
        Step("SD card speed (try it!)", "", disk_test, ("os.fsync",), view=v1, act=a, label="run the disk test"),
        Step("Inodes and links", "", links_demo, ("os.link", "os.symlink", "st_ino"), view=v2),
    ]


# ============================================================ 7. GPUs
def loop_vs_vector(n=300_000):
    a = np.random.default_rng(0).random(n)
    b = np.random.default_rng(1).random(n)
    al, bl = a.tolist(), b.tolist()
    t0 = time.perf_counter()
    s = 0.0
    for i in range(n):                                  # one element at a time
        s += al[i] * bl[i]
    loop = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(20):
        float(a @ b)                                    # SIMD: several elements per instruction
    vec = (time.perf_counter() - t0) / 20
    return loop, vec


def flops(n=256, reps=6):
    a = np.random.default_rng(0).random((n, n), dtype=np.float32)
    b = np.random.default_rng(1).random((n, n), dtype=np.float32)
    a @ b
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    t = (time.perf_counter() - t0) / reps
    return 2 * n ** 3 / t / 1e9                         # multiply + add per inner step


def bandwidth(mb=32):
    a = np.ones(mb * 1024 * 1024 // 8)
    b = np.empty_like(a)
    t0 = time.perf_counter()
    for _ in range(3):
        np.copyto(b, a)
    return 3 * 2 * a.nbytes / (time.perf_counter() - t0) / 1e9   # read + write


def ch_gpu(app):
    ctx = {}

    def a1():
        ctx["lv"] = None
        yield
        ctx["lv"] = loop_vs_vector()

    def v1():
        r = R().text("A CPU core does a few things at once. A GPU does thousands: the same instruction on "
                     "thousands of numbers (SIMT, groups of 32 threads called warps). Even a Pi's CPU has a "
                     "small version of this (NEON SIMD). Enter: a dot product, one at a time vs vectorized.")
        if ctx.get("lv"):
            loop, vec = ctx["lv"]
            r.gap().bar("Python loop", 1.0, f"{loop * 1000:.0f} ms", ["red", "red"], 14)
            r.bar("vectorized", vec / loop, f"{vec * 1000:.2f} ms", ["green", "green"], 14)
            r.kv("speedup", f"{loop / vec:,.0f}×", "good")
        return r

    def a2():
        ctx["fl"], ctx["bw"] = None, None
        yield
        ctx["fl"] = flops()
        yield
        ctx["bw"] = bandwidth()

    def v2():
        r = R().text("Two numbers describe any chip: how fast it computes (FLOPS) and how fast it can feed "
                     "itself data (memory bandwidth). Enter: measure both on this Pi.")
        if ctx.get("bw"):
            fl, bw = ctx["fl"], ctx["bw"]
            r.gap().kv("compute (matmul)", f"{fl:.2f} GFLOPS", "cyan").kv("memory bandwidth", f"{bw:.2f} GB/s", "orange")
            r.kv("FLOPs per byte", f"{fl / bw:.1f}  ← the 'ridge point'")
            r.gap().title("rough scale (orders of magnitude, not exact specs):", "yellow")
            for name, g, col in (("this Pi", fl, "lime"), ("laptop CPU", 300, "cyan"), ("gaming GPU", 30_000, "purple"),
                                 ("datacenter GPU", 500_000, "magenta")):
                r.bar(name, np.log10(max(g, 1)) / 6, f"~{g:,.0f} GFLOPS" if name != "this Pi" else f"{g:.1f} GFLOPS",
                      [col, col], 15)
            r.gap().note("A matmul reuses each number many times (lots of FLOPs per byte), so GPUs can keep busy. "
                         "Adding two vectors can't: it's limited by bandwidth. That's why GPUs have very fast "
                         "HBM memory and big on-chip caches.")
        return r

    def v3():
        return (R().text("What happens inside a GPU during a matrix multiply:")
                .gap().kv("1. tiles", "the matrices are cut into tiles that fit in fast on-chip memory")
                .kv("2. blocks", "each tile is handed to a streaming multiprocessor (SM)")
                .kv("3. warps", "the SM runs groups of 32 threads in lockstep, one multiply each")
                .kv("4. tensor cores", "special units multiply small matrices in one step")
                .kv("5. reuse", "each loaded number is used dozens of times before going back to memory")
                .gap().text("Training your transformer is ~95% matrix multiplies. That's why the same model "
                            "that takes hours on this Pi takes seconds on a GPU, and why the AI path suggests "
                            "Kaggle's free GPUs for bigger models.", "text"))

    return [
        Step("One lane vs many (try it!)", "", loop_vs_vector, ("for i in range(n)", "a @ b"), view=v1, act=a1,
             label="race them"),
        Step("FLOPS and bandwidth (try it!)", "", flops, ("2 * n ** 3",), view=v2, act=a2, label="measure this Pi"),
        Step("Inside a GPU", "", None, view=v3),
    ]


PATH = Path("sys", "How computers work", "▣", ACC,
            "processes, memory, caches, cores, heat, storage and GPUs, measured on your Pi",
            [
                Chapter("proc", "Processes", "what a running program is", ACC, ch_proc, n=3),
                Chapter("mem", "Memory", "virtual memory and page faults", C["green"], ch_mem, n=2),
                Chapter("cache", "CPU caches", "why the same code can be 10× slower", C["yellow"], ch_cache, n=1),
                Chapter("par", "Parallelism", "cores, threads, processes, the GIL", C["cyan"], ch_par, n=1),
                Chapter("heat", "Heat and clock speed", "thermal throttling, live", C["orange"], ch_heat, n=1),
                Chapter("disk", "Storage", "SD speed, inodes and links", C["blue"], ch_disk, n=2),
                Chapter("gpu", "How GPUs think", "SIMD, FLOPS, bandwidth, tiles", C["purple"], ch_gpu, n=3),
            ],
            "Learn how an operating system and the hardware under it actually work, by running experiments on "
            "your own Pi: fork processes, watch page faults, feel the CPU caches, race threads against "
            "processes, make it throttle, and measure it against a GPU.")
