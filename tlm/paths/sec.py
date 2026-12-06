"""
Cybersecurity: think like an attacker, on your own machine only.

Every experiment here targets this Pi (or data it creates itself). Practising on systems
you don't own or don't have written permission to test is illegal in most countries.
"""
import base64
import collections
import hashlib
import html
import math
import os
import random
import secrets
import socket
import sqlite3
import string
import subprocess
import time

from .. import data, netinfo
from ..learn import Chapter, Path, R, Step, award
from ..ui import C, TextInput

ACC = C["red"]

WORDLIST = """123456 password 123456789 12345678 12345 qwerty abc123 password1 111111 123123 admin letmein
welcome monkey dragon master sunshine princess football baseball shadow superman michael trustno1 iloveyou
starwars whatever freedom hello charlie donald jordan harley ranger batman thomas soccer hockey killer george
computer michelle jessica pepper zxcvbn ashley 696969 mustang access maggie buster jennifer hunter
summer winter spring autumn love secret flower cookie chocolate banana orange purple yellow silver golden
ginger tigger pokemon minecraft fortnite roblox nintendo playstation xbox pizza coffee pepsi cheese
raspberry pi zero linux ubuntu debian kali hacker root toor changeme default guest test test123 user
qwertyuiop asdfghjkl 1q2w3e4r 1qaz2wsx zaq12wsx passw0rd p@ssword p@ssw0rd admin123 administrator
john john123 summer2024 winter2025 football1 baseball1 iloveyou1 monkey123""".split()


# ============================================================ 0. rules
def ch_rules(app):
    def v1():
        return (R().title("Only hack what you own, or have written permission to test.", "warn").gap()
                .text("Security skills are learned by attacking things. The law (in the US, the Computer Fraud "
                      "and Abuse Act; similar laws elsewhere) doesn't care that you were 'just learning'. "
                      "Scanning, guessing passwords on, or exploiting someone else's system without permission "
                      "can be a crime.", "text")
                .gap().text("So in this path every target is your own Pi, or data it makes itself. The port "
                            "scanner refuses any address that isn't this machine. When you want more, use the "
                            "legal playgrounds on the next step.", "text")
                .gap().good("White hat = permission first. Always."))

    def v2():
        r = R().text("Places built for practice, legally, from beginner to pro:").gap()
        for name, what in [
                ("OverTheWire: Bandit", "learn Linux and SSH by hacking your way through 30+ levels. Start here."),
                ("picoCTF", "free capture-the-flag challenges from Carnegie Mellon, made for beginners"),
                ("TryHackMe", "guided rooms with virtual machines in your browser"),
                ("Hack The Box", "realistic machines to break into, harder"),
                ("PortSwigger Web Security Academy", "free, the best course on web hacking (SQLi, XSS…)"),
                ("Your own homelab", "old laptop + VirtualBox + intentionally vulnerable VMs like Metasploitable")]:
            r.kv(name, "").text("   " + what, "sub")
        return r.gap().note("Bandit pairs perfectly with this Pi: you already SSH into things every day.")

    return [Step("The one rule", "", None, view=v1), Step("Where to practise", "", None, view=v2)]


# ============================================================ 1. hashes
def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def bits_different(h1, h2):
    a, b = int(h1, 16), int(h2, 16)
    return bin(a ^ b).count("1")


def mutations(word):
    """How real cracking tools think: people pick a word, then decorate it."""
    yield word
    yield word.capitalize()
    leet = word.translate(str.maketrans("aeios", "@3105"))
    yield leet
    for d in range(100):
        yield f"{word}{d}"
        yield f"{word.capitalize()}{d}"
    yield word + "!"
    yield word.capitalize() + "!"
    yield leet.capitalize()


def crack(targets):
    """Dictionary attack: hash every guess, compare with the stolen hashes."""
    found, tried, t0 = {}, 0, time.perf_counter()
    for word in WORDLIST:
        for guess in mutations(word):
            h = hashlib.sha256(guess.encode()).hexdigest()
            tried += 1
            if h in targets and h not in found:
                found[h] = guess
            if tried % 2000 == 0:
                yield found, tried, tried / (time.perf_counter() - t0)
    yield found, tried, tried / (time.perf_counter() - t0)


def hash_password(pw, salt=None):
    """The right way: a random salt per user, and a deliberately slow hash."""
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 12, r=8, p=1)
    return base64.b64encode(salt).decode(), digest.hex()


def entropy(pw):
    pools = [(string.ascii_lowercase, 26), (string.ascii_uppercase, 26), (string.digits, 10),
             (string.punctuation + " ", 33)]
    size = sum(n for chars, n in pools if any(c in chars for c in pw))
    return len(pw) * math.log2(size) if size else 0.0, size


def ch_hash(app):
    ctx = {}
    inp = TextInput("raspberry", "type anything")
    pw = TextInput("Sunshine7", "type a password to test (never saved)")

    def v1():
        a = inp.value
        b = a[:-1] + chr(ord(a[-1]) + 1) if a else "a"
        ha, hb = sha256(a), sha256(b)
        diff = bits_different(ha, hb)
        r = R().text("A hash turns any input into a fixed-size fingerprint. Change ONE character and about half "
                     "of the 256 output bits flip: the 'avalanche effect'. You can't work backwards.")
        r.gap().kv(repr(a), ha[:48] + "…", "cyan").kv(repr(b), hb[:48] + "…", "magenta")
        r.gap().bar("bits flipped", diff / 256, f"{diff} of 256 ({100 * diff / 256:.0f}%)", ["purple", "magenta"])
        bits = bin(int(ha, 16) ^ int(hb, 16))[2:].zfill(256)
        r.lines([[("".join("█" if c == "1" else "·" for c in bits[i:i + 64]), "magenta")] for i in range(0, 256, 64)])
        return r

    def a2():
        secret_pws = ["sunshine", "Dragon42", "p@ssw0rd", "raspberry!", secrets.token_urlsafe(9)]
        ctx["targets"] = {sha256(p): p for p in secret_pws}
        ctx["found"], ctx["tried"], ctx["rate"] = {}, 0, 0
        for found, tried, rate in crack(set(ctx["targets"])):
            ctx["found"], ctx["tried"], ctx["rate"] = dict(found), tried, rate
            yield
        if ctx["found"]:
            award(app, 0, "cracker")

    def v2():
        r = R().text("Sites store password hashes, not passwords. When a database leaks, attackers hash millions "
                     "of likely passwords and look for matches. Enter: five 'leaked' hashes, one dictionary "
                     f"of {len(WORDLIST)} words plus common decorations.")
        if "targets" not in ctx:
            return r
        r.gap().kv("guesses tried", f"{ctx['tried']:,}").kv("speed", f"{ctx['rate']:,.0f} hashes/s on this Pi", "cyan")
        r.gap()
        for h, real in ctx["targets"].items():
            got = ctx["found"].get(h)
            r.lines([[(h[:24] + "…  ", "dim"), ((f"CRACKED → {got}" if got else "still safe"),
                                                "bad" if got else "good")]])
        r.gap().note("The random one survives. A real GPU rig tries billions per second, not thousands.")
        return r

    def v3():
        users = [("alice", "sunshine"), ("bob", "sunshine")]
        r = R().text("Same password, same unsalted hash: crack one, you've cracked both, and precomputed "
                     "'rainbow tables' work instantly. A salt is random bytes stored next to the hash, mixed in "
                     "first, so every user's hash is unique.")
        r.gap().title("without salt", "bad")
        for u, p in users:
            r.kv(u, sha256(p)[:40] + "…")
        r.gap().title("with a random salt (and scrypt)", "good")
        for u, p in users:
            salt, d = hash_password(p)
            r.kv(u, f"salt {salt[:12]}…  hash {d[:24]}…")
        return r

    def a4():
        n = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            hashlib.sha256(b"guess%d" % n).digest()
            n += 1
        fast = n / (time.perf_counter() - t0)
        ctx["fast"] = fast
        yield
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            hashlib.scrypt(b"guess%d" % n, salt=b"salt", n=2 ** 12, r=8, p=1)
            n += 1
        ctx["slow"] = n / (time.perf_counter() - t0)
        yield

    def v4():
        r = R().text("Defenders can't stop a leak from being cracked offline, but they can make every guess "
                     "expensive. scrypt, bcrypt and Argon2 are slow and memory-hungry on purpose. "
                     "Enter: measure both on this Pi.")
        if "slow" in ctx:
            f, s = ctx["fast"], ctx["slow"]
            r.gap().kv("SHA-256", f"{f:,.0f} guesses/s").kv("scrypt", f"{s:,.1f} guesses/s", "good")
            r.kv("slowdown", f"{f / max(s, 1e-9):,.0f}× fewer guesses per second", "cyan")
            r.gap().title("time to try every 8-letter lowercase password (26^8):")
            n = 26 ** 8
            for name, rate in (("SHA-256", f), ("scrypt", s)):
                r.kv(name, human_time(n / rate))
        return r

    def v5():
        p = pw.value
        bits, pool = entropy(p)
        rate = ctx.get("fast", 2e5) * 1e4          # pretend the attacker has 10,000 Pis' worth of speed
        r = R().text("Strength is about how many guesses a brute force needs: pool_size ^ length. Measured in "
                     "bits: every extra bit doubles the work. Nothing you type here is stored.")
        r.gap().kv("length", len(p)).kv("character pool", pool).kv("entropy", f"{bits:.0f} bits", "cyan")
        r.bar("strength", min(1, bits / 100), "", ["red", "yellow", "green"])
        r.kv("brute force at 2B/s", human_time(2 ** bits / 2 / max(rate, 1)))
        if p.lower() in WORDLIST or any(p.lower().startswith(w) for w in WORDLIST if len(w) > 4):
            r.bad("…but it starts with a dictionary word, so a dictionary attack finds it in seconds.")
        r.gap().note("Long passphrases of random words ('copper-violin-tundra-orbit') beat short complex ones. "
                     "A password manager beats both.")
        return r

    return [
        Step("The avalanche effect", "Type anything.", sha256, ("hashlib.sha256",), view=v1, inp=inp),
        Step("Crack leaked hashes (try it!)", "", crack, ("for guess in mutations", "if h in targets"), view=v2,
             act=a2, label="start the dictionary attack"),
        Step("Why sites add salt", "", hash_password, ("os.urandom(16)",), view=v3),
        Step("Slow hashes on purpose (try it!)", "", hash_password, ("hashlib.scrypt",), view=v4, act=a4,
             label="benchmark SHA-256 vs scrypt"),
        Step("How strong is a password?", "", entropy, ("math.log2",), view=v5, inp=pw),
    ]


def human_time(sec):
    if sec < 1:
        return f"{sec * 1000:.0f} ms"
    for unit, n in (("years", 31536000), ("days", 86400), ("hours", 3600), ("minutes", 60)):
        if sec >= n:
            v = sec / n
            return f"{v:,.0f} {unit}" if v < 1e9 else f"{v:.1e} {unit}"
    return f"{sec:.0f} s"


# ============================================================ 2. classic ciphers
def caesar(text, k):
    out = []
    for ch in text:
        if ch.isalpha():
            base = ord("A") if ch.isupper() else ord("a")
            out.append(chr((ord(ch) - base + k) % 26 + base))
        else:
            out.append(ch)
    return "".join(out)


def english_score(text, freq):
    """Chi-squared distance to normal letter frequencies: lower = more like English."""
    counts = collections.Counter(c for c in text.lower() if c.isalpha())
    n = sum(counts.values()) or 1
    return sum((counts.get(c, 0) - n * f) ** 2 / (n * f) for c, f in freq.items() if f > 0)


def letter_freq(text):
    counts = collections.Counter(c for c in text.lower() if c in string.ascii_lowercase)
    n = sum(counts.values()) or 1
    return {c: counts.get(c, 0) / n for c in string.ascii_lowercase}


def break_caesar(cipher, freq):
    scores = [(english_score(caesar(cipher, -k), freq), k) for k in range(26)]
    return sorted(scores)


def xor_bytes(data_, key):
    return bytes(b ^ key[i % len(key)] for i, b in enumerate(data_))


def ch_classic(app):
    text = data.text_for(app.focus)
    freq = letter_freq(text[:300_000])
    sample = next((ln.strip() for ln in text[:200_000].split("\n") if 60 < len(ln.strip()) < 200),
                  "the quick brown fox jumps over the lazy dog")[:140]
    ctx = {"k": random.randint(3, 23)}
    ctx["cipher"] = caesar(sample, ctx["k"])

    def v1():
        r = R().text("Julius Caesar shifted each letter by a fixed amount. Only 25 possible keys, so try them all "
                     "and pick the one that looks most like English, measured with letter frequencies from your "
                     "own text. Enter: new secret message.")
        r.gap().kv("ciphertext", ctx["cipher"][:90], "bad")
        res = break_caesar(ctx["cipher"], freq)
        r.gap()
        for score, k in res[:4]:
            r.lines([[(f"shift {k:>2}  ", "dim"), (f"score {score:8.0f}  ", "sub"),
                      (caesar(ctx["cipher"], -k)[:70], "good" if k == res[0][1] else "dim")]])
        r.gap().kv("true key", ctx["k"]).kv("cracked key", res[0][1], "good" if res[0][1] == ctx["k"] else "bad")
        return r

    def a1():
        ctx["k"] = random.randint(3, 23)
        ctx["cipher"] = caesar(sample, ctx["k"])

    def v2():
        r = R().text("Letter frequency is a fingerprint of a language. Shifting moves the whole fingerprint, "
                     "which is why one glance at a frequency chart breaks it.")
        cf = letter_freq(ctx["cipher"] * 20)
        r.gap()
        for c in "etaoinshrd":
            r.bar(f"{c} in your text", freq[c] / 0.14, f"{100 * freq[c]:.1f}%", ["green", "green"], 14)
        r.gap().note("Most common in the ciphertext: " + ", ".join(sorted(cf, key=cf.get, reverse=True)[:5]))
        return r

    def v3():
        key = b"PI"
        msg = sample[:40].encode()
        c1 = xor_bytes(msg, key)
        msg2 = b"meet me at the park at nine tonight ok?"[:len(msg)]
        c2 = xor_bytes(msg2, key)
        both = bytes(a ^ b for a, b in zip(c1, c2))
        r = R().text("XOR with a key is the core of modern stream ciphers. With a truly random key as long as "
                     "the message, used once (a one-time pad), it's mathematically unbreakable. Reuse the key "
                     "and it collapses:")
        r.gap().kv("message 1", msg.decode()).kv("XOR key", key.decode() + " (repeated)")
        r.title("ciphertext 1", "dim").hex(c1, rows=2)
        r.gap().text("An attacker XORs two ciphertexts made with the same key. The key cancels out, leaving "
                     "message1 XOR message2, and guessing one message reveals the other:", "text")
        r.hex(both, rows=2)
        guess = bytes(a ^ b for a, b in zip(both, msg2))
        r.kv("recovered msg 1", guess.decode("latin-1"), "bad")
        return r

    return [
        Step("Break Caesar by brute force (try it!)", "", break_caesar, ("for k in range(26)",), view=v1, act=a1,
             label="new secret message"),
        Step("Frequency analysis", "", letter_freq, ("collections.Counter",), view=v2),
        Step("XOR and the one-time pad", "", xor_bytes, ("b ^ key[",), view=v3),
    ]


# ============================================================ 3. modern crypto
def is_prime(n, rounds=12):
    """Miller-Rabin: fast probabilistic primality test."""
    if n < 4:
        return n in (2, 3)
    if n % 2 == 0:
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for _ in range(rounds):
        a = random.randrange(2, n - 2)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def rand_prime(bits):
    while True:
        p = random.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_prime(p):
            return p


def rsa_keygen(bits=32):
    """RSA: two secret primes, a public modulus n = p*q, and exponents e, d with e*d ≡ 1 mod φ(n)."""
    e = 65537
    while True:
        p, q = rand_prime(bits // 2), rand_prime(bits // 2)
        phi = (p - 1) * (q - 1)
        if p != q and math.gcd(e, phi) == 1:
            d = pow(e, -1, phi)
            return dict(n=p * q, e=e, d=d, p=p, q=q)


def pollard_rho(n):
    """Find a factor of n: the attack that breaks small RSA keys."""
    if n % 2 == 0:
        return 2
    while True:
        x = y = random.randrange(2, n)
        c, d = random.randrange(1, n), 1
        f = lambda v: (v * v + c) % n  # noqa: E731
        while d == 1:
            x, y = f(x), f(f(y))
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d


P_BIG = 2 ** 255 - 19      # a well-known large prime (the one behind Curve25519)


def diffie_hellman(p, g):
    a = random.randrange(2, p - 2)          # Pi's secret
    b = random.randrange(2, p - 2)          # laptop's secret
    A = pow(g, a, p)                        # sent over the network in the clear
    B = pow(g, b, p)
    return a, b, A, B, pow(B, a, p), pow(A, b, p)


def ch_modern(app):
    ctx = {}

    def v1():
        r = R().text("How do two computers agree on a secret key over a network everyone can read? "
                     "Diffie-Hellman: each keeps a secret number, sends g^secret mod p, and combines what it "
                     "receives with its own secret. Both get the same key; an eavesdropper only sees A and B.")
        a, b, A, B, s1, s2 = diffie_hellman(23, 5)
        r.gap().title("tiny numbers so you can check by hand (p=23, g=5)", "yellow")
        r.kv("Pi secret a", a).kv("Laptop secret b", b).kv("sent A = 5^a mod 23", A, "cyan").kv("sent B", B, "cyan")
        r.kv("Pi computes B^a", s1, "good").kv("Laptop computes A^b", s2, "good")
        a, b, A, B, s1, s2 = diffie_hellman(P_BIG, 2)
        r.gap().title("real size: a 255-bit prime", "yellow")
        r.kv("shared secret", hex(s1)[:50] + "…", "good").kv("match?", "yes" if s1 == s2 else "NO")
        return r

    def a2():
        ctx["rsa"] = rsa_keygen(48)

    def v2():
        r = R().text("RSA: anyone can encrypt with the public (n, e); only the holder of d can decrypt. Signing "
                     "is the reverse: 'encrypt' with d, anyone checks with e. Enter: new keys.")
        k = ctx.get("rsa") or rsa_keygen(48)
        ctx["rsa"] = k
        m = int.from_bytes(b"hi Pi", "big")
        c = pow(m, k["e"], k["n"])
        back = pow(c, k["d"], k["n"]).to_bytes(5, "big")
        sig = pow(m, k["d"], k["n"])
        r.gap().kv("secret p, q", f"{k['p']}, {k['q']}", "bad").kv("public n", k["n"], "cyan").kv("public e", k["e"])
        r.kv("private d", k["d"], "bad")
        r.gap().kv("message", "'hi Pi' = " + str(m)).kv("encrypted", c, "magenta").kv("decrypted", repr(back.decode()), "good")
        r.kv("signature", sig).kv("verifies?", "yes" if pow(sig, k["e"], k["n"]) == m else "no", "good")
        return r

    def a3():
        ctx["fact"] = []
        for bits in (24, 32, 40, 48, 56, 64):
            k = rsa_keygen(bits)
            t0 = time.perf_counter()
            f = pollard_rho(k["n"])
            ctx["fact"].append((bits, time.perf_counter() - t0, f, k["n"]))
            yield

    def v3():
        r = R().text("RSA is only safe because factoring n back into p and q is hard. For small keys it isn't. "
                     "Enter: make keys of growing size and break each one.")
        rows = ctx.get("fact", [])
        for bits, t, f, n in rows:
            r.lines([[(f"{bits:>3}-bit n = {n:<22}", "sub"), (f"factored in {t * 1000:8.1f} ms", "bad")]])
        if len(rows) >= 3:
            r.chart([([math.log10(max(t, 1e-6)) for _, t, _, _ in rows], "red")], 6)
            r.note("log10(seconds) by key size. Real keys are 2048+ bits: the same attack would take far longer "
                   "than the age of the universe.")
        return r

    return [
        Step("Diffie-Hellman key exchange", "", diffie_hellman, ("A = pow(g, a, p)", "pow(B, a, p)"), view=v1),
        Step("RSA, small enough to read", "", rsa_keygen, ("d = pow(e, -1, phi)",), view=v2, act=a2,
             label="new keys"),
        Step("Break small RSA (try it!)", "", pollard_rho, ("math.gcd(abs(x - y), n)",), view=v3, act=a3,
             label="factor growing keys"),
    ]


# ============================================================ 4. audit
def run(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def audit():
    """Look at this Pi the way an attacker would, then say how to fix what they'd find."""
    checks = []
    socks = [s for s in netinfo.tcp_table() if s["state"] == "LISTEN"]
    public = sorted({s["lport"] for s in socks if s["local"] not in ("127.0.0.1", "::1")})
    checks.append(("warn" if len(public) > 2 else "ok", "Open network ports", ", ".join(map(str, public)) or "none",
                   "Every open port is a door. Close services you don't use."))
    cfg = ""
    for fn in ["/etc/ssh/sshd_config"] + [os.path.join("/etc/ssh/sshd_config.d", f)
                                          for f in (os.listdir("/etc/ssh/sshd_config.d")
                                                    if os.path.isdir("/etc/ssh/sshd_config.d") else [])]:
        try:
            with open(fn) as f:
                cfg += f.read().lower() + "\n"
        except OSError:
            pass
    pw_auth = "passwordauthentication no" not in cfg
    checks.append(("warn" if pw_auth else "ok", "SSH password logins", "allowed" if pw_auth else "disabled",
                   "Set up SSH keys (chapter 'SSH like a pro'), then set PasswordAuthentication no."))
    root = "permitrootlogin yes" in cfg
    checks.append(("bad" if root else "ok", "SSH root login", "allowed" if root else "blocked",
                   "Never allow root over SSH."))
    keys = os.path.expanduser("~/.ssh/authorized_keys")
    has_keys = os.path.exists(keys) and os.path.getsize(keys) > 0
    checks.append(("ok" if has_keys else "info", "SSH keys set up", "yes" if has_keys else "no",
                   "Keys are far stronger than any password."))
    logs = run(["journalctl", "-u", "ssh", "-u", "sshd", "--since", "-7d", "--no-pager", "-q"]) or ""
    if not logs and os.path.exists("/var/log/auth.log"):
        try:
            with open("/var/log/auth.log", errors="ignore") as f:
                logs = f.read()
        except OSError:
            logs = ""
    fails = sum(1 for ln in logs.splitlines() if "Failed password" in ln or "Invalid user" in ln)
    checks.append(("warn" if fails > 20 else "ok", "Failed SSH logins (7 days)", str(fails),
                   "Lots of failures = someone guessing. fail2ban blocks them automatically."))
    nopass = os.path.exists("/etc/sudoers.d/010_pi-nopasswd")
    checks.append(("warn" if nopass else "ok", "sudo without a password", "yes" if nopass else "no",
                   "If someone gets your login they get root too. Remove /etc/sudoers.d/010_pi-nopasswd."))
    upd = run(["dpkg", "-s", "unattended-upgrades"])
    checks.append(("ok" if upd and "Status: install ok" in upd else "warn", "Automatic security updates",
                   "on" if upd and "Status: install ok" in upd else "off",
                   "sudo apt install unattended-upgrades"))
    fw = run(["which", "ufw"])
    checks.append(("ok" if fw else "info", "Firewall tool (ufw)", "installed" if fw else "not installed",
                   "sudo apt install ufw; sudo ufw allow ssh; sudo ufw enable"))
    home = os.path.expanduser("~")
    mode = os.stat(home).st_mode & 0o777
    checks.append(("warn" if mode & 0o007 else "ok", "Home folder privacy", oct(mode),
                   "chmod 700 ~ so other users can't read your files."))
    return checks


def ch_audit(app):
    ctx = {}

    def a():
        ctx["checks"] = None
        yield
        ctx["checks"] = audit()
        yield

    def v():
        r = R().text("Attackers start with reconnaissance. Do it to yourself first. Enter runs ten checks on "
                     "this Pi (read-only: nothing is changed).")
        cs = ctx.get("checks")
        if not cs:
            return r
        icons = {"ok": ("✓", "good"), "warn": ("!", "warn"), "bad": ("✗", "bad"), "info": ("·", "cyan")}
        score = sum(1 for s, *_ in cs if s in ("ok", "info")) / len(cs)
        r.gap().bar("security score", score, f"{score * 100:.0f}/100", ["red", "yellow", "green"], 15).gap()
        for status, name, val, fix in cs:
            ic, col = icons[status]
            r.lines([[(f" {ic} ", col), (f"{name:<28}", "text"), (val, col)]])
            if status in ("warn", "bad"):
                r.text("     → " + fix, "dim")
        return r

    return [Step("Audit this Pi (try it!)", "", audit, ("checks.append",), view=v, act=a, label="run the audit")]


# ============================================================ 5. scanning
def my_addresses():
    return {"127.0.0.1", netinfo.primary_ip()}


def scan(host, ports):
    """TCP connect scan. Refuses anything that isn't this machine."""
    if host not in my_addresses():
        raise PermissionError("only scan machines you own: this scanner only targets this Pi")
    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.3)
        t0 = time.perf_counter()
        code = s.connect_ex((host, port))          # 0 = handshake completed = open
        ms = (time.perf_counter() - t0) * 1000
        banner = b""
        if code == 0:
            try:
                s.settimeout(0.6)
                banner = s.recv(120)               # many services introduce themselves (SSH does)
            except OSError:
                pass
        s.close()
        yield port, code == 0, ms, banner


COMMON = [21, 22, 23, 25, 53, 80, 110, 111, 123, 139, 143, 443, 445, 631, 993, 1883, 3000, 3306, 5000, 5353,
          5432, 5900, 6379, 8000, 8080, 8090, 8443, 8888, 9000, 9009, 9090, 27017]
SERVICES = {21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns", 80: "http", 443: "https", 445: "smb",
            631: "printing", 1883: "mqtt", 3306: "mysql", 5432: "postgres", 5900: "vnc", 6379: "redis",
            8080: "lab server", 8090: "lesson server", 9009: "chat", 27017: "mongodb"}


def ch_scan(app):
    ctx = {"res": []}
    ips = sorted(my_addresses())

    def a():
        ctx["res"] = []
        for host in ips:
            for port, open_, ms, banner in scan(host, COMMON):
                ctx["res"].append((host, port, open_, ms, banner))
                yield

    def v():
        r = R().text("A port scan knocks on every door: a completed TCP handshake means something is "
                     "listening. Then 'banner grabbing' reads what the service says about itself. Targets: "
                     + ", ".join(ips) + " (this Pi only).")
        res = ctx["res"]
        if res:
            opened = [x for x in res if x[2]]
            r.gap().kv("ports knocked", len(res)).kv("open", len(opened), "warn" if opened else "good")
            r.gap()
            for host, port, _, ms, banner in opened:
                b = banner.decode("latin-1", "replace").strip().splitlines()[0][:50] if banner else ""
                r.lines([[(f"{host:<15} {port:>5}/tcp  ", "text"), (f"{SERVICES.get(port, '?'):<13}", "cyan"),
                          (b, "yellow")]])
            r.gap().note("The SSH banner gives away the exact OpenSSH version: attackers match that against "
                         "known vulnerabilities, which is why updates matter.")
        return r

    return [Step("Scan your own Pi (try it!)", "", scan, ("my_addresses()", "connect_ex", "s.recv(120)"),
                 view=v, act=a, label="scan this Pi")]


# ============================================================ 6. web hacking lab
def make_db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE users (name TEXT, password TEXT, role TEXT)")
    db.executemany("INSERT INTO users VALUES (?, ?, ?)",
                   [("admin", secrets.token_hex(8), "admin"), ("alice", secrets.token_hex(8), "user")])
    return db


def vulnerable_login(db, name, password):
    """DON'T do this: user input is pasted straight into the SQL text."""
    q = f"SELECT name, role FROM users WHERE name = '{name}' AND password = '{password}'"
    try:
        return q, db.execute(q).fetchone()
    except sqlite3.Error as e:
        return q, f"SQL error: {e}"


def safe_login(db, name, password):
    """DO this: placeholders. The database treats input as data, never as code."""
    q = "SELECT name, role FROM users WHERE name = ? AND password = ?"
    return q, db.execute(q, (name, password)).fetchone()


def safe_path(base, user_path):
    full = os.path.realpath(os.path.join(base, user_path))
    return full, full.startswith(os.path.realpath(base) + os.sep)


def ch_web(app):
    db = make_db()
    name = TextInput("admin' --", "username (the password box gets 'wrong')")
    xss = TextInput("<script>alert('hacked')</script>", "a comment")
    path = TextInput("../../etc/passwd", "a file name to 'download'")

    def v1():
        q, res = vulnerable_login(db, name.value, "wrong")
        r = R().text("A login form that builds SQL by pasting in what you type. You don't know any password. "
                     "Try usernames like  admin' --   or   ' OR '1'='1' --")
        r.gap().title("the query the database actually runs:", "dim").code(q, "yellow")
        if isinstance(res, tuple):
            r.gap().bad(f"LOGGED IN as {res[0]} (role: {res[1]}) without the password!")
            r.note("The ' closes the string, and -- turns the rest (the password check) into a comment.")
        elif isinstance(res, str):
            r.gap().warn(res)
        else:
            r.gap().good("access denied")
        return r

    def v2():
        q, res = safe_login(db, name.value, "wrong")
        r = R().text("Same input, safe code: placeholders (?) send the input separately from the SQL, so it can "
                     "never change the query's meaning.")
        r.gap().code(q, "yellow").kv("input sent as data", repr(name.value))
        r.gap().good("access denied, as it should be") if not res else r.bad(f"logged in as {res[0]}")
        return r

    def v3():
        r = R().text("Cross-site scripting: if a site shows your comment as raw HTML, a <script> in it runs in "
                     "every visitor's browser, with their login. Escaping turns code back into text.")
        r.gap().title("rendered raw (dangerous):", "bad").code(xss.value, "red")
        r.title("escaped with html.escape (safe):", "good").code(html.escape(xss.value), "green")
        return r

    def v4():
        base = os.path.join(data.ROOT, "data")
        full, ok = safe_path(base, path.value)
        r = R().text("Path traversal: a 'download this file' feature that trusts the name. ../ climbs out of the "
                     "folder you meant to share.")
        r.gap().kv("shared folder", base).kv("would open", full, "warn")
        r.gap().good("allowed: inside the shared folder") if ok else r.bad("BLOCKED: that escapes the shared folder")
        r.note("The fix: resolve the real path, then check it's still inside the allowed folder.")
        return r

    return [
        Step("SQL injection (try it!)", "Type a username.", vulnerable_login, ("q = f\"SELECT",), view=v1, inp=name),
        Step("The fix: parameters", "", safe_login, ("db.execute(q, (name, password))",), view=v2, inp=name),
        Step("Cross-site scripting", "", html.escape, (), view=v3, inp=xss),
        Step("Path traversal", "", safe_path, ("realpath", "startswith"), view=v4, inp=path),
    ]


# ============================================================ 7. SSH
def host_fingerprint(path="/etc/ssh/ssh_host_ed25519_key.pub"):
    """The fingerprint SSH showed you the first time you connected: SHA-256 of the public key."""
    with open(path) as f:
        kind, b64 = f.read().split()[:2]
    digest = hashlib.sha256(base64.b64decode(b64)).digest()
    return kind, "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def ch_ssh(app):
    host = socket.gethostname()
    user = os.environ.get("USER", "pi")

    def v1():
        r = R().text("The first time you SSH'd in, it asked 'are you sure you want to continue connecting?' and "
                     "showed a fingerprint. That's this Pi's identity. If it ever changes unexpectedly, someone "
                     "may be pretending to be your Pi (a man-in-the-middle).")
        try:
            kind, fp = host_fingerprint()
            r.gap().kv("key type", kind).kv("fingerprint", fp, "cyan")
            r.note("On your laptop, %USERPROFILE%\\.ssh\\known_hosts remembers it.")
        except OSError:
            r.gap().warn("no ed25519 host key found (is this the Pi?)")
        return r

    def v2():
        keys = os.path.expanduser("~/.ssh/authorized_keys")
        n = 0
        if os.path.exists(keys):
            with open(keys) as f:
                n = sum(1 for ln in f if ln.strip() and not ln.startswith("#"))
        r = R().text("Keys beat passwords: your laptop keeps a private key, the Pi keeps the matching public key. "
                     "Nothing guessable crosses the network. In PowerShell on your laptop:")
        r.gap().code("ssh-keygen -t ed25519", "cyan")
        r.code(f'type $env:USERPROFILE\\.ssh\\id_ed25519.pub | ssh {user}@{host}.local "mkdir -p ~/.ssh && '
               f'cat >> ~/.ssh/authorized_keys"', "cyan")
        r.code(f"ssh {user}@{host}.local      # no password prompt now", "cyan")
        r.gap().kv("keys on this Pi now", n, "good" if n else "warn")
        r.note("Once it works: sudo nano /etc/ssh/sshd_config → PasswordAuthentication no → sudo systemctl "
               "restart ssh. The audit chapter will turn green.")
        return r

    def v3():
        r = R().text("An SSH tunnel carries any connection inside your encrypted SSH session. Reach the lab "
                     "server even if port 8080 is firewalled, or from a coffee shop over a VPN:")
        r.gap().code(f"ssh -L 8080:localhost:8080 {user}@{host}.local", "cyan")
        r.text("Now http://localhost:8080 on your laptop IS the Pi's port 8080, encrypted end to end.", "text")
        r.gap().note("-L local forward · -R remote forward · -D a SOCKS proxy. Bandit (OverTheWire) teaches all "
                     "of these.")
        return r

    return [
        Step("Host keys and fingerprints", "", host_fingerprint, ("hashlib.sha256",), view=v1),
        Step("Log in with keys", "", None, view=v2),
        Step("Tunnels", "", None, view=v3),
    ]


PATH = Path("sec", "Cybersecurity", "⚿", ACC,
            "think like an attacker, defend like a pro: on your own Pi only",
            [
                Chapter("rules", "Rules of the road", "ethics, law, where to practise", C["yellow"], ch_rules, n=2),
                Chapter("hash", "Hashes and passwords", "avalanche, cracking, salt, slow hashes", ACC, ch_hash, n=5),
                Chapter("classic", "Breaking classic ciphers", "Caesar, frequency analysis, XOR", C["orange"],
                        ch_classic, n=3),
                Chapter("modern", "Modern crypto", "Diffie-Hellman, RSA, breaking small keys", C["purple"],
                        ch_modern, n=3),
                Chapter("audit", "Audit your Pi", "see what an attacker sees", C["green"], ch_audit, n=1),
                Chapter("scan", "Port scanning", "knock on your own doors", C["cyan"], ch_scan, n=1),
                Chapter("web", "Web hacking lab", "SQL injection, XSS, path traversal", C["magenta"], ch_web, n=4),
                Chapter("ssh", "SSH like a pro", "fingerprints, keys, tunnels", C["blue"], ch_ssh, n=3),
            ],
            "Crack your own password hashes, break ciphers, factor RSA keys, audit and scan your own Pi, and "
            "exploit (then fix) a vulnerable login, all safely on hardware you own.")
