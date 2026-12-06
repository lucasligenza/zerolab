#!/usr/bin/env python3
"""
wire.py - fetch a URL and print every step on the wire, in colour.
Standard library only: runs on your laptop (Windows) and on the Pi.

    python wire.py http://pi-zero.local:8080/api/status
    python wire.py "http://pi-zero.local:8080/api/generate?prompt=Once&n=20"
    python wire.py http://example.com/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tlm.wire import fetch  # noqa: E402

if os.name == "nt":
    os.system("")
TTY = sys.stdout.isatty()


def c(text, code):
    return f"\x1b[{code}m{text}\x1b[0m" if TTY else text


CYAN, MAG, YEL, GRN, DIM, RED, BOLD = "38;5;51", "38;5;201", "38;5;220", "38;5;48", "38;5;244", "38;5;203", "1"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    url = sys.argv[1]
    print(c("\n  wire view", BOLD) + c(f"  {url}\n", DIM))
    t = {}
    for kind, d in fetch(url):
        if kind == "error":
            print(c(f"  ✗ {d}", RED))
            return
        if kind == "dns":
            t["dns"] = d["ms"]
            print(c("  ① DNS lookup", CYAN + ";1"), c(f"{d['ms']:.1f} ms", DIM))
            for fam, ip in d["ips"]:
                print("     ", c(fam, DIM), ip)
        elif kind == "connect":
            t["connect"] = d["ms"]
            print(c("\n  ② TCP handshake", CYAN + ";1"), c(f"{d['ms']:.1f} ms  (SYN → SYN-ACK → ACK)", DIM))
            print(f"      you {d['local'][0]}:{d['local'][1]}  ⇄  {d['remote'][0]}:{d['remote'][1]}")
        elif kind == "sent":
            print(c("\n  ③ request: the exact bytes sent", CYAN + ";1"))
            for i, ln in enumerate(d["raw"].decode().split("\r\n")[:-1]):
                print("     ", c(ln, YEL if i == 0 else "0") + c("␍␊", DIM))
        elif kind == "first_byte":
            t["wait"] = d["ms"]
        elif kind == "headers":
            print(c("\n  ④ response", CYAN + ";1"), c(f"first byte after {t.get('wait', 0):.1f} ms", DIM))
            print("     ", c(d["status"], GRN + ";1"))
            for ln in d["headers"]:
                k, _, v = ln.partition(":")
                print("     ", c(k, CYAN) + ":" + v)
            print()
        elif kind == "body":
            text = d["data"].decode("utf-8", "replace")
            for ln in text.splitlines():
                if ln.strip():
                    print(c(f"  +{d['ms']:7.1f} ms ", DIM), ln[:160])
        elif kind == "note":
            print(c(f"  · {d}", DIM))
        elif kind == "close":
            print(c(f"\n  done: {d['bytes']:,} bytes in {d['ms']:.1f} ms", BOLD))
            print(c(f"  dns {t.get('dns', 0):.1f} · connect {t.get('connect', 0):.1f} · "
                    f"wait {t.get('wait', 0):.1f} ms\n", DIM))


if __name__ == "__main__":
    main()
