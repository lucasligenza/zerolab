"""Blockchain from scratch: hash links, proof of work, signed transactions, Merkle trees, consensus."""
import hashlib
import json
import random
import time

from ..learn import Chapter, Path, R, Step, award
from ..ui import C
from .sec import rsa_keygen

ACC = C["yellow"]


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


# ============================================================ 1. links
def block_hash(block):
    """A block's identity covers its data AND the previous block's hash."""
    return h(json.dumps({k: block[k] for k in ("index", "prev", "data", "nonce")}, sort_keys=True))


def make_chain(items):
    chain, prev = [], "0" * 64
    for i, item in enumerate(items):
        b = dict(index=i, prev=prev, data=item, nonce=0)
        b["hash"] = block_hash(b)
        chain.append(b)
        prev = b["hash"]
    return chain


def validate(chain):
    """Recompute every hash and check every link. Returns the first broken block, or None."""
    for i, b in enumerate(chain):
        if block_hash(b) != b["hash"]:
            return i
        if i and b["prev"] != chain[i - 1]["hash"]:
            return i
    return None


def ch_links(app):
    ctx = {"chain": make_chain(["genesis", "Ana pays Sam 5", "Sam pays Bo 2", "Bo pays Ana 1",
                                "Ana pays Pi 3"]), "tampered": False}

    def a():
        b = ctx["chain"][2]
        if ctx["tampered"]:
            b["data"] = "Sam pays Bo 2"
        else:
            b["data"] = "Sam pays Bo 2000"
        ctx["tampered"] = not ctx["tampered"]

    def v():
        chain = ctx["chain"]
        bad = validate(chain)
        r = R().text("A blockchain is a list where each block stores the previous block's hash. Change one "
                     "block and its hash no longer matches what the next block recorded. Enter: tamper with "
                     "block 2 (press again to undo).")
        r.gap()
        for b in chain:
            broken = bad is not None and b["index"] >= bad
            r.lines([[(f" #{b['index']} ", ((20, 16, 30), C["red"] if broken else C["yellow"])),
                      (f"  {b['data']:<22}", "warn" if b["index"] == 2 and ctx["tampered"] else "text"),
                      (f" prev {b['prev'][:8]}  hash {block_hash(b)[:8]}", "bad" if broken else "dim")]])
        r.gap()
        if bad is None:
            r.good("✓ chain valid")
        else:
            r.bad(f"✗ chain broken at block {bad}: its stored hash no longer matches its contents")
            r.note("To hide the change you'd have to recompute every later block, which proof of work makes "
                   "very expensive. That's the next chapter.")
        return r

    return [Step("Blocks linked by hashes (try it!)", "", validate, ("block_hash(b) != b[\"hash\"]",
                                                                     "b[\"prev\"] != chain[i - 1]"),
                 view=v, act=a, label="tamper with block 2")]


# ============================================================ 2. proof of work
def mine(block, difficulty):
    """Try nonce after nonce until the hash starts with `difficulty` zeros."""
    target = "0" * difficulty
    t0 = time.perf_counter()
    while True:
        block["nonce"] += 1
        hh = block_hash(block)
        if hh.startswith(target):
            block["hash"] = hh
            yield True, block["nonce"], time.perf_counter() - t0, hh
            return
        if block["nonce"] % 500 == 0:
            yield False, block["nonce"], time.perf_counter() - t0, hh


def ch_pow(app):
    ctx = {}

    def a1():
        b = dict(index=1, prev="0" * 64, data="Ana pays Sam 5", nonce=0)
        for done, nonce, t, hh in mine(b, 4):
            ctx["mine"] = (done, nonce, t, hh)
            yield
        award(app, 0, "miner")

    def v1():
        r = R().text("To add a block you must find a 'nonce' that makes the block's hash start with zeros. The "
                     "only way is to keep guessing. Enter: mine one block at difficulty 4 (0000…).")
        m = ctx.get("mine")
        if m:
            done, nonce, t, hh = m
            r.gap().kv("nonce", f"{nonce:,}").kv("hash rate", f"{nonce / max(t, 1e-9):,.0f} hashes/s on this Pi", "cyan")
            r.kv("hash", hh[:40] + "…", "good" if done else "dim")
            if done:
                r.gap().good(f"✓ block mined in {t:.1f} s after {nonce:,} guesses")
        return r

    def a2():
        ctx["diff"] = []
        for d in range(1, 6):
            b = dict(index=1, prev="0" * 64, data=f"difficulty {d}", nonce=random.randrange(10 ** 6))
            start = b["nonce"]
            for done, nonce, t, hh in mine(b, d):
                ctx["cur"] = (d, nonce - start, t)
                yield
            ctx["diff"].append((d, nonce - start, t))

    def v2():
        r = R().text("Each extra zero makes it 16× harder on average. The network tunes difficulty so blocks "
                     "arrive at a steady pace no matter how many miners join. Enter: mine at difficulty 1 to 5.")
        res = ctx.get("diff", [])
        if res:
            r.gap()
            hi = max(n for _, n, _ in res)
            for d, n, t in res:
                r.bar(f"difficulty {d}", n / hi, f"{n:>9,} guesses  {t:6.2f} s", ["yellow", "orange", "red"], 13)
        if "cur" in ctx and len(res) < 5:
            d, n, t = ctx["cur"]
            r.note(f"mining difficulty {d}… {n:,} guesses so far")
        r.gap().note("Real Bitcoin difficulty needs ~19+ leading zero hex digits. Specialised chips do "
                     "hundreds of trillions of hashes per second.")
        return r

    return [
        Step("Mine a block (try it!)", "", mine, ("block[\"nonce\"] += 1", "hh.startswith(target)"), view=v1,
             act=a1, label="mine at difficulty 4"),
        Step("Difficulty (try it!)", "", mine, ("target = ",), view=v2, act=a2, label="mine difficulty 1-5"),
    ]


# ============================================================ 3. transactions
def sign(key, msg):
    """Sign with the private key: only the owner can, anyone can check."""
    return pow(int(h(msg), 16) % key["n"], key["d"], key["n"])


def verify(pub, msg, sig):
    return pow(sig, pub["e"], pub["n"]) == int(h(msg), 16) % pub["n"]


def apply_tx(balances, tx, keys):
    """A node's rules for accepting a transaction."""
    msg = f"{tx['from']}->{tx['to']}:{tx['amount']}"
    if not verify(keys[tx["from"]], msg, tx["sig"]):
        return "rejected: bad signature (forged or edited)"
    if balances.get(tx["from"], 0) < tx["amount"]:
        return "rejected: not enough funds (double spend?)"
    balances[tx["from"]] -= tx["amount"]
    balances[tx["to"]] = balances.get(tx["to"], 0) + tx["amount"]
    return "accepted"


def ch_tx(app):
    keys = {n: rsa_keygen(64) for n in ("alice", "bob")}
    ctx = {"log": []}

    def tx(frm, to, amt, forge=False):
        msg = f"{frm}->{to}:{amt}"
        sig = sign(keys["bob" if forge else frm], msg)
        return dict(to=to, amount=amt, sig=sig, **{"from": frm})

    def a():
        bal = {"alice": 10, "bob": 0}
        steps = [("alice pays bob 6", tx("alice", "bob", 6)),
                 ("alice tries to pay bob 6 AGAIN (only 4 left)", tx("alice", "bob", 6)),
                 ("bob forges a payment from alice", tx("alice", "bob", 3, forge=True)),
                 ("someone edits a signed tx: 1 → 4", dict(tx("alice", "bob", 1), amount=4)),
                 ("bob pays alice 2", tx("bob", "alice", 2))]
        ctx["log"] = []
        for label, t in steps:
            res = apply_tx(bal, t, keys)
            ctx["log"].append((label, res, dict(bal)))
            yield

    def v():
        r = R().text("Coins are just entries in a shared ledger. Spending requires a signature with your private "
                     "key, so nobody can spend your coins, and every node checks balances, so nobody can spend "
                     "the same coin twice. Alice starts with 10. Enter: replay five transactions.")
        for label, res, bal in ctx["log"]:
            ok = res == "accepted"
            r.gap().text(label, "text", True)
            r.lines([[("   " + res, "good" if ok else "bad"), (f"    balances {bal}", "dim")]])
        return r

    return [Step("Signed transactions (try it!)", "", apply_tx, ("verify(keys", "balances.get(tx[\"from\"]"),
                 view=v, act=a, label="replay transactions")]


# ============================================================ 4. merkle
def merkle_levels(items):
    """Hash pairs of hashes until one remains: the Merkle root."""
    level = [h(x) for x in items]
    levels = [level]
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
        level = [h(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
        levels.append(level)
    return levels


def proof(levels, i):
    out = []
    for level in levels[:-1]:
        if len(level) % 2:
            level = level + [level[-1]]
        sib = i ^ 1
        out.append((level[sib], sib < i))
        i //= 2
    return out


def ch_merkle(app):
    txs = [f"tx{i}: {a} pays {b} {i + 1}" for i, (a, b) in enumerate(
        [("ana", "bo"), ("bo", "cy"), ("cy", "di"), ("di", "ed"), ("ed", "fay"), ("fay", "gus"), ("gus", "hal"),
         ("hal", "ana")])]
    ctx = {"i": 5}

    def a():
        ctx["i"] = (ctx["i"] + 1) % len(txs)

    def v():
        lv = merkle_levels(txs)
        i = ctx["i"]
        pf = proof(lv, i)
        r = R().text("A block stores one hash, the Merkle root, that covers all its transactions. To prove a "
                     "transaction is included you only need log2(n) sibling hashes, not the whole block. That's "
                     "how phone wallets check payments. Enter: pick another transaction.")
        r.gap()
        for d, level in enumerate(reversed(lv)):
            r.lines([[("  " * d, "dim")] + [(x[:6] + " ", "yellow" if d == 0 else "cyan") for x in level]])
        r.gap().kv("prove", txs[i], "good")
        cur = h(txs[i])
        for sib, left in pf:
            cur = h(sib + cur) if left else h(cur + sib)
            r.lines([[("  combine with ", "dim"), (sib[:10], "magenta"), (f" → {cur[:10]}", "text")]])
        r.kv("matches root?", "yes ✓" if cur == lv[-1][0] else "no", "good")
        return r

    return [Step("Merkle proofs (try it!)", "", merkle_levels, ("h(level[i] + level[i + 1])",), view=v, act=a,
                 label="prove another transaction")]


# ============================================================ 5. consensus
def race(power_a=0.6, blocks=40, rng=None):
    """Two groups of miners extend different chains; everyone follows the longest."""
    rng = rng or random.Random()
    a = b = 0
    for _ in range(blocks):
        if rng.random() < power_a:
            a += 1
        else:
            b += 1
        yield a, b


def ch_consensus(app):
    ctx = {}

    def a():
        ctx["race"] = []
        for x in race():
            ctx["race"].append(x)
            yield
            time.sleep(0.05)

    def v1():
        r = R().text("With no boss, who decides the true history? Everyone follows the chain with the most work. "
                     "An attacker with 40% of the mining power racing the honest 60%:")
        rc = ctx.get("race", [])
        if rc:
            r.gap().chart([([x[0] for x in rc], "green"), ([x[1] for x in rc], "red")], 7, lo=0)
            a_, b_ = rc[-1]
            r.kv("honest chain", a_, "good").kv("attacker chain", b_, "bad")
            r.note("Over time the majority always pulls ahead, which is why a '51% attack' needs most of the "
                   "network's power.")
        return r

    def v2():
        return (R().text("Where the opportunity is (and isn't). A balanced view:", "text", True).gap()
                .title("real uses people point to", "good")
                .text("payments and stablecoins (dollar-pegged tokens) for fast cross-border transfers; "
                      "settlement between institutions; programmable contracts; public, tamper-evident records.")
                .gap().title("real problems", "bad")
                .text("price volatility; scams and hacks (smart-contract bugs have lost billions); regulation "
                      "that's still changing; proof-of-work energy use; many projects where a normal database "
                      "would do.")
                .gap().title("skills that transfer either way", "cyan")
                .text("cryptography, distributed systems and consensus, and security auditing (smart-contract "
                      "auditors are in demand). Everything in this path (hashes, signatures, Merkle trees) is "
                      "also used in Git, TLS and package managers.")
                .gap().note("Not financial advice: if you're thinking of buying anything, do your own research."))

    return [
        Step("Longest chain wins (try it!)", "", race, ("rng.random() < power_a",), view=v1, act=a, label="race"),
        Step("The big picture", "", None, view=v2),
    ]


PATH = Path("chain", "Blockchain", "⛓", ACC,
            "hashes, proof of work, signatures and Merkle trees: build one, mine it, break it",
            [
                Chapter("link", "A chain of hashes", "tamper-evident history", ACC, ch_links, n=1),
                Chapter("pow", "Proof of work", "mining on your Pi", C["orange"], ch_pow, n=2),
                Chapter("tx", "Transactions", "signatures and double spends", C["green"], ch_tx, n=1),
                Chapter("merkle", "Merkle trees", "prove inclusion with a few hashes", C["cyan"], ch_merkle, n=1),
                Chapter("consensus", "Consensus and the big picture", "longest chain, real opportunities",
                        C["purple"], ch_consensus, n=2),
            ],
            "Build a blockchain piece by piece, mine blocks on your Pi, catch forged and double-spent "
            "transactions, and get a clear-eyed view of where the technology is actually useful.")
