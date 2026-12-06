"""Vector databases from the inside: brute force, IVF, HNSW and quantization, measured on your Pi."""
import heapq
import math
import time

import numpy as np

from ..learn import Chapter, Path, R, Step
from ..ui import C

ACC = C["blue"]
_DATA = {}


def dataset(n=8000, d=32, clusters=120, seed=0):
    """Clustered unit vectors: a stand-in for real embeddings (similar texts form clusters)."""
    key = (n, d, clusters, seed)
    if key not in _DATA:
        rng = np.random.default_rng(seed)
        centers = rng.normal(0, 1, (clusters, d))
        X = centers[rng.integers(0, clusters, n)] + rng.normal(0, 0.9, (n, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q = centers[rng.integers(0, clusters, 60)] + rng.normal(0, 0.9, (60, d))
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        _DATA[key] = (X.astype(np.float32), Q.astype(np.float32))
    return _DATA[key]


def brute_force(X, q, k=10):
    """Exact search: score every vector. Perfect results, cost grows with every vector you add."""
    scores = X @ q
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def recall(found, truth):
    return len(set(map(int, found)) & set(map(int, truth))) / len(truth)


# ============================================================ 1. brute force
def ch_brute(app):
    ctx = {}

    def a():
        ctx["res"] = []
        for n in (1000, 2000, 4000, 8000, 16000, 32000):
            X, Q = dataset(n)
            t0 = time.perf_counter()
            for q in Q:
                brute_force(X, q)
            ctx["res"].append((n, (time.perf_counter() - t0) / len(Q) * 1000))
            yield

    def v():
        r = R().text("A vector database answers 'which stored vectors are closest to this one?'. The simplest "
                     "way: compare against every vector. It's exact, and it's what Milvus calls FLAT. Enter: time "
                     "it as the collection grows.")
        res = ctx.get("res", [])
        if res:
            r.gap()
            hi = max(t for _, t in res)
            for n, t in res:
                r.bar(f"{n:>6,} vectors", t / hi, f"{t:6.2f} ms / query", ["blue", "cyan"], 16)
            per = res[-1][1] / res[-1][0]
            r.gap().kv("1 million vectors", f"≈ {per * 1e6:,.0f} ms / query", "warn")
            r.kv("100 million", f"≈ {per * 1e8 / 1000:,.0f} s / query", "bad")
            r.note("Linear: double the data, double the time. Every index below trades a little accuracy for "
                   "not looking at everything.")
        return r

    return [Step("Brute force (try it!)", "", brute_force, ("scores = X @ q",), view=v, act=a,
                 label="time 1K → 32K vectors")]


# ============================================================ 2. IVF
def kmeans(X, k, iters=12, rng=None):
    rng = rng or np.random.default_rng(0)
    C_ = X[rng.choice(len(X), k, replace=False)].copy()
    for it in range(iters):
        assign = np.argmax(X @ C_.T, axis=1)           # nearest centroid (by cosine)
        for j in range(k):
            members = X[assign == j]
            if len(members):
                c = members.mean(0)
                C_[j] = c / (np.linalg.norm(c) or 1)
        spread = float(np.mean(1 - np.sum(X * C_[assign], axis=1)))
        yield it, C_, assign, spread


class IVF:
    """Inverted file index: cluster the vectors, then only search the few clusters nearest the query."""
    def __init__(self, X, centroids, assign):
        self.X, self.C = X, centroids
        self.lists = [np.where(assign == j)[0] for j in range(len(centroids))]

    def search(self, q, k=10, nprobe=4):
        probe = np.argsort(-(self.C @ q))[:nprobe]     # the closest clusters
        cand = np.concatenate([self.lists[j] for j in probe])
        scores = self.X[cand] @ q
        top = np.argsort(-scores)[:k]
        return cand[top], len(cand)


def ch_ivf(app):
    ctx = {}
    X, Q = dataset(8000)

    def a1():
        ctx["spread"] = []
        for it, C_, assign, spread in kmeans(X, 32):
            ctx["spread"].append(spread)
            ctx["km"] = (it, C_, assign)
            yield

    def v1():
        r = R().text("Step 1 of IVF: group the 8,000 vectors into 32 clusters with k-means. Guess 32 centres, "
                     "assign each vector to its nearest centre, move each centre to the average of its members, "
                     "repeat. Enter to run it.")
        if "km" in ctx:
            it, C_, assign = ctx["km"]
            sizes = np.bincount(assign, minlength=32)
            r.gap().kv("iteration", it + 1).kv("avg distance to centre", f"{ctx['spread'][-1]:.4f}", "cyan")
            r.chart([(ctx["spread"], "blue")], 5)
            r.text("cluster sizes:", "dim")
            r.strip("", sizes - sizes.mean())
        return r

    def a2():
        if "km" not in ctx:
            for _ in a1():
                yield
        it, C_, assign = ctx["km"]
        ivf = IVF(X, C_, assign)
        ctx["sweep"] = []
        for nprobe in (1, 2, 4, 8, 16, 32):
            rec, t0, scanned = 0.0, time.perf_counter(), 0
            for q in Q:
                found, n = ivf.search(q, 10, nprobe)
                rec += recall(found, brute_force(X, q))
                scanned += n
            ctx["sweep"].append((nprobe, rec / len(Q), (time.perf_counter() - t0) / len(Q) * 1000,
                                 scanned / len(Q)))
            yield

    def v2():
        r = R().text("Step 2: at query time, only search the nprobe closest clusters. Recall@10 = how many of "
                     "the true 10 nearest we still find. Enter: sweep nprobe.")
        sw = ctx.get("sweep", [])
        if sw:
            r.gap().table(["nprobe", "recall@10", "vectors scanned", "time"],
                          [(str(p), (f"{rc * 100:5.1f}%", "good" if rc > 0.95 else "warn"), f"{sc:,.0f} of 8,000",
                            f"{t:.2f} ms") for p, rc, t, sc in sw], [7, 10, 17, 9])
            r.gap().note("This is the dial Milvus exposes as nprobe: higher = more accurate and slower. At 32 "
                         "it scans everything, so it's back to brute force.")
        return r

    return [
        Step("k-means clustering (try it!)", "", kmeans, ("np.argmax(X @ C_.T", "members.mean"), view=v1, act=a1,
             label="cluster 8,000 vectors"),
        Step("Search fewer places (try it!)", "", IVF.search, ("probe = ", "cand = "), view=v2, act=a2,
             label="sweep nprobe"),
    ]


# ============================================================ 3. HNSW
class HNSW:
    """Hierarchical Navigable Small World graph: express lanes on top, local streets at the bottom."""
    def __init__(self, dim, cap, M=10, ef_construction=48, seed=0):
        self.M, self.M0, self.efc = M, 2 * M, ef_construction
        self.mL = 1 / math.log(M)
        self.X = np.zeros((cap, dim), np.float32)
        self.links = []                                 # links[node][level] = neighbour ids
        self.entry, self.top = None, -1
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self.dist_calls = 0

    def _dist(self, ids, q):
        self.dist_calls += len(ids)
        return 1.0 - self.X[ids] @ q

    def _search_layer(self, q, entries, ef, level):
        visited = set(entries)
        d0 = self._dist(np.array(entries), q)
        cand = [(float(d), e) for d, e in zip(d0, entries)]         # min-heap: closest first
        best = [(-float(d), e) for d, e in zip(d0, entries)]        # max-heap: worst of the best first
        heapq.heapify(cand)
        heapq.heapify(best)
        while cand:
            d, c = heapq.heappop(cand)
            if d > -best[0][0]:
                break                                   # nothing closer left to explore
            nbrs = [e for e in self.links[c][level] if e not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            for de, e in zip(self._dist(np.array(nbrs), q), nbrs):
                de = float(de)
                if len(best) < ef or de < -best[0][0]:
                    heapq.heappush(cand, (de, e))
                    heapq.heappush(best, (-de, e))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, e) for d, e in best)

    def _select(self, found, m):
        """Keep neighbours that point in different directions, not just the m closest.
        A candidate is skipped if it's closer to an already-kept neighbour than to us."""
        kept = []
        for d, e in found:
            if kept:
                to_kept = 1.0 - self.X[kept] @ self.X[e]
                self.dist_calls += len(kept)
                if np.any(to_kept < d):
                    continue
            kept.append(e)
            if len(kept) == m:
                break
        return kept

    def insert(self, x):
        i = self.n
        self.X[i] = x
        self.n += 1
        level = int(-math.log(max(self.rng.random(), 1e-12)) * self.mL)   # most nodes live only at level 0
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.top = i, level
            return
        ep = [self.entry]
        for lc in range(self.top, level, -1):           # zoom in on the express lanes
            ep = [self._search_layer(x, ep, 1, lc)[0][1]]
        for lc in range(min(level, self.top), -1, -1):
            found = self._search_layer(x, ep, self.efc, lc)
            mmax = self.M0 if lc == 0 else self.M
            nbrs = self._select(found, self.M)
            self.links[i][lc] = nbrs
            for e in nbrs:                              # connect both ways, then prune
                self.links[e][lc].append(i)
                if len(self.links[e][lc]) > mmax:
                    ids = self.links[e][lc]
                    ds = self._dist(np.array(ids), self.X[e])
                    self.links[e][lc] = self._select(sorted(zip(ds.tolist(), ids)), mmax)
            ep = [e for _, e in found]
        if level > self.top:
            self.entry, self.top = i, level

    def search(self, q, k=10, ef=32):
        ep = [self.entry]
        for lc in range(self.top, 0, -1):
            ep = [self._search_layer(q, ep, 1, lc)[0][1]]
        found = self._search_layer(q, ep, max(ef, k), 0)
        return np.array([e for _, e in found[:k]])


def ch_hnsw(app):
    X, Q = dataset(8000)
    N = 2000
    Xs = X[:N]
    ctx = {}

    def a1():
        h = HNSW(X.shape[1], N)
        t0 = time.perf_counter()
        for i in range(N):
            h.insert(Xs[i])
            if i % 25 == 0:
                ctx["build"] = (i + 1, time.perf_counter() - t0, h)
                yield
        ctx["build"] = (N, time.perf_counter() - t0, h)
        ctx["h"] = h

    def v1():
        r = R().text("HNSW is the index most vector databases default to. Each vector becomes a node linked to "
                     "its nearest neighbours. A few nodes also appear on higher 'express' layers with long links. "
                     f"Enter: insert {N:,} vectors one by one.")
        if "build" in ctx:
            n, t, h = ctx["build"]
            r.gap().bar("inserted", n / N, f"{n:,} / {N:,} · {t:.1f} s", ["blue", "cyan"])
            levels = np.bincount([len(lk) - 1 for lk in h.links])
            r.gap().title("nodes per layer (higher = express lanes):", "yellow")
            for lv in range(len(levels) - 1, -1, -1):
                r.bar(f"layer {lv}", levels[lv] / max(1, levels[0]), f"{levels[lv]:,} nodes", ["blue", "purple"], 9)
            edges = sum(len(lk[0]) for lk in h.links)
            r.kv("links on layer 0", f"{edges:,} (≈{edges / max(1, n):.0f} per node)")
        return r

    def a2():
        if "h" not in ctx:
            for _ in a1():
                yield
        h = ctx["h"]
        ctx["sweep"] = []
        for ef in (8, 16, 32, 64, 128):
            rec, t0 = 0.0, time.perf_counter()
            h.dist_calls = 0
            for q in Q:
                rec += recall(h.search(q, 10, ef), brute_force(Xs, q))
            ctx["sweep"].append((ef, rec / len(Q), (time.perf_counter() - t0) / len(Q) * 1000,
                                 h.dist_calls / len(Q)))
            yield

    def v2():
        r = R().text("A search starts at the top layer, greedily hops toward the query, drops a layer, repeats, "
                     "then explores the neighbourhood on layer 0. ef = how many candidates it keeps. Enter: sweep ef.")
        sw = ctx.get("sweep", [])
        if sw:
            r.gap().table(["ef", "recall@10", "distances computed", "time"],
                          [(str(e), (f"{rc * 100:5.1f}%", "good" if rc > 0.95 else "warn"), f"{dc:,.0f} of {N:,}",
                            f"{t:.1f} ms") for e, rc, t, dc in sw], [5, 10, 20, 9])
            r.gap().note("Look at 'distances computed': near-perfect recall while comparing against a small "
                         "fraction of the vectors. At millions of vectors that fraction becomes tiny. (Pure "
                         "Python here, so the times are slow; real HNSW is in C++.)")
        return r

    return [
        Step("Build the graph (try it!)", "", HNSW.insert, ("level = int(-math.log", "self._select(found"), view=v1,
             act=a1, label=f"insert {N:,} vectors"),
        Step("Walk the graph (try it!)", "", HNSW._search_layer, ("heapq.heappop(cand)", "if d > -best[0][0]"),
             view=v2, act=a2, label="sweep ef"),
    ]


# ============================================================ 4. quantization
def quantize(X):
    """Scalar quantization: store each number as one signed byte instead of four bytes."""
    scale = np.abs(X).max() / 127
    return np.round(X / scale).astype(np.int8), scale


def ch_quant(app):
    X, Q = dataset(8000)
    ctx = {}

    def a():
        Xq, scale = quantize(X)
        rec = 0.0
        for q in Q:
            approx = (Xq.astype(np.float32) * scale) @ q
            top = np.argsort(-approx)[:10]
            rec += recall(top, brute_force(X, q))
        ctx["q"] = (X.nbytes, Xq.nbytes, rec / len(Q))

    def v():
        r = R().text("Memory is often the real limit: 100 million 768-dim float vectors need ~300 GB of RAM. "
                     "Quantization stores rougher numbers. Enter: squeeze our vectors from 4 bytes to 1 byte "
                     "per number and measure what it costs in accuracy.")
        if "q" in ctx:
            full, small, rec = ctx["q"]
            r.gap().bar("float32", 1.0, f"{full / 1e6:.2f} MB", ["purple", "purple"], 10)
            r.bar("int8", small / full, f"{small / 1e6:.2f} MB", ["green", "green"], 10)
            r.kv("recall@10 kept", f"{rec * 100:.1f}%", "good")
            r.gap().note("4× less memory for almost no loss. Product quantization (Milvus IVF_PQ) goes further, "
                         "to 16-64× smaller.")
        return r

    return [Step("Shrink vectors (try it!)", "", quantize, ("np.round(X / scale)",), view=v, act=a,
                 label="quantize to int8")]


def ch_practice(app):
    def v():
        return (R().text("How what you just built maps to the tools you use at work:", "text", True).gap()
                .kv("FLAT", "chapter 1: exact, fine below ~100K vectors")
                .kv("IVF_FLAT", "chapter 2: nlist = clusters, nprobe = clusters searched")
                .kv("HNSW", "chapter 3: M = links per node, efConstruction, ef at query time")
                .kv("IVF_PQ / SQ8", "chapter 4: compressed vectors, less memory")
                .kv("metric", "we used cosine (normalized dot product); also L2 and inner product")
                .gap().kv("filtering", "'only documents from 2026': filtering before the vector search can "
                                       "break HNSW's graph, filtering after can return too few results")
                .kv("hybrid search", "vectors + BM25 fused with RRF: AI path, chapter 3")
                .kv("chunking", "what you embed matters more than the index: split documents into "
                                "meaningful pieces (Docling parses PDFs into structured sections first)")
                .gap().note("Elasticsearch's dense_vector field uses HNSW too. Its 'num_candidates' plays the "
                            "role of ef."))

    return [Step("In Milvus and Elasticsearch", "", None, view=v)]


PATH = Path("vec", "Vector databases", "⌖", ACC,
            "brute force, IVF, HNSW and quantization: what Milvus and Elasticsearch do inside",
            [
                Chapter("brute", "Brute force", "exact, and why it doesn't scale", ACC, ch_brute, n=1),
                Chapter("ivf", "IVF: clusters", "k-means and nprobe", C["cyan"], ch_ivf, n=2),
                Chapter("hnsw", "HNSW: graphs", "the default index everywhere", C["purple"], ch_hnsw, n=2),
                Chapter("quant", "Quantization", "less memory, nearly the same answers", C["green"], ch_quant, n=1),
                Chapter("practice", "In practice", "mapping it to real tools", C["yellow"], ch_practice, n=1),
            ],
            "Build the index types inside Milvus and Elasticsearch from scratch and measure the speed / "
            "accuracy trade-off on your Pi: brute force, k-means IVF, an HNSW graph, and int8 quantization.")
