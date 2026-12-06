"""
tlm.dns - DNS from scratch: build the query packet byte by byte, send it over
UDP, and decode the answer. Every byte is labelled so you can see what it means.

Modes:
  resolve(name)    ask your normal DNS server (recursive: it does the work)
  iterative(name)  do the work yourself: root -> .com -> example.com
  mdns(name)       ask the local network directly (how 'pi-zero.local' works)
"""
import os
import random
import socket
import struct
import time

TYPES = {1: "A", 2: "NS", 5: "CNAME", 6: "SOA", 12: "PTR", 15: "MX", 16: "TXT", 28: "AAAA",
         33: "SRV", 41: "OPT", 255: "ANY"}
TYPE_IDS = {v: k for k, v in TYPES.items()}
RCODES = {0: "NOERROR", 1: "FORMERR", 2: "SERVFAIL", 3: "NXDOMAIN", 4: "NOTIMP", 5: "REFUSED"}
ROOT = ("a.root-servers.net", "198.41.0.4")


def system_resolver():
    try:
        with open("/etc/resolv.conf") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "nameserver" and ":" not in parts[1]:
                    if not parts[1].startswith("127."):
                        return parts[1]
    except OSError:
        pass
    return "1.1.1.1"


def build_query(name, qtype="A", rd=True, qid=None):
    """Returns (packet bytes, spans). A span = (start, end, field, meaning, group)."""
    qid = random.randint(0, 0xFFFF) if qid is None else qid
    flags = 0x0100 if rd else 0x0000
    spans = []
    pkt = struct.pack(">HHHHHH", qid, flags, 1, 0, 0, 0)
    spans += [(0, 2, "ID", f"{qid} (random; the reply must echo it)", "header"),
              (2, 4, "flags", "standard query" + (", recursion desired" if rd else ", no recursion"), "header"),
              (4, 6, "QDCOUNT", "1 question", "header"),
              (6, 8, "ANCOUNT", "0 answers", "header"),
              (8, 10, "NSCOUNT", "0 authority", "header"),
              (10, 12, "ARCOUNT", "0 additional", "header")]
    for label in name.strip(".").split("."):
        b = label.encode()
        spans.append((len(pkt), len(pkt) + 1 + len(b), "label", f"length {len(b)} + '{label}'", "name"))
        pkt += bytes([len(b)]) + b
    spans.append((len(pkt), len(pkt) + 1, "end", "0 = end of name", "name"))
    pkt += b"\x00"
    t = TYPE_IDS.get(qtype.upper(), 1)
    spans.append((len(pkt), len(pkt) + 2, "QTYPE", f"{t} = {TYPES.get(t, t)}", "question"))
    pkt += struct.pack(">H", t)
    spans.append((len(pkt), len(pkt) + 2, "QCLASS", "1 = IN (internet)", "question"))
    pkt += struct.pack(">H", 1)
    return pkt, spans, qid


class _Reader:
    def __init__(self, data):
        self.d, self.spans = data, []

    def name(self, off):
        labels, jumped, start, end = [], False, off, None
        for _ in range(64):
            if off >= len(self.d):
                break
            n = self.d[off]
            if n & 0xC0 == 0xC0:                       # compression pointer
                ptr = ((n & 0x3F) << 8) | self.d[off + 1]
                if not jumped:
                    end = off + 2
                jumped, off = True, ptr
                continue
            if n == 0:
                if not jumped:
                    end = off + 1
                break
            labels.append(self.d[off + 1: off + 1 + n].decode("ascii", "replace"))
            off += 1 + n
        return ".".join(labels) + ".", end if end is not None else off + 1, jumped

    def parse(self):
        d = self.d
        qid, flags, qd, an, ns, ar = struct.unpack(">HHHHHH", d[:12])
        qr, aa, tc, rd, ra = flags >> 15 & 1, flags >> 10 & 1, flags >> 9 & 1, flags >> 8 & 1, flags >> 7 & 1
        rcode = flags & 0xF
        bits = [n for n, v in (("response", qr), ("authoritative", aa), ("truncated", tc),
                               ("recursion desired", rd), ("recursion available", ra)) if v]
        self.spans += [(0, 2, "ID", f"{qid}", "header"),
                       (2, 4, "flags", ", ".join(bits) + f"; {RCODES.get(rcode, rcode)}", "header"),
                       (4, 6, "QDCOUNT", f"{qd} question(s)", "header"),
                       (6, 8, "ANCOUNT", f"{an} answer(s)", "header"),
                       (8, 10, "NSCOUNT", f"{ns} authority", "header"),
                       (10, 12, "ARCOUNT", f"{ar} additional", "header")]
        off = 12
        qs = []
        for _ in range(qd):
            nm, end, _ = self.name(off)
            self.spans.append((off, end, "QNAME", nm, "name"))
            qt, qc = struct.unpack(">HH", d[end:end + 4])
            self.spans.append((end, end + 4, "QTYPE+CLS", f"{TYPES.get(qt, qt)} / IN", "question"))
            qs.append((nm, TYPES.get(qt, qt)))
            off = end + 4
        out = {"id": qid, "rcode": RCODES.get(rcode, str(rcode)), "flags": bits, "aa": bool(aa),
               "questions": qs, "answer": [], "authority": [], "additional": []}
        for sect, count in (("answer", an), ("authority", ns), ("additional", ar)):
            for _ in range(count):
                if off >= len(d):
                    break
                nm, end, jumped = self.name(off)
                self.spans.append((off, end, "NAME", nm + ("  (compressed pointer)" if jumped else ""), "name"))
                t, c, ttl, rdl = struct.unpack(">HHIH", d[end:end + 10])
                self.spans.append((end, end + 10, "RR header",
                                   f"{TYPES.get(t, t)}, ttl {ttl}s, {rdl} bytes", "rr"))
                rs = end + 10
                rd_ = d[rs:rs + rdl]
                tn = TYPES.get(t, str(t))
                if t == 1 and rdl == 4:
                    val = socket.inet_ntoa(rd_)
                elif t == 28 and rdl == 16:
                    val = socket.inet_ntop(socket.AF_INET6, rd_)
                elif t in (2, 5, 12):
                    val = self.name(rs)[0]
                elif t == 15:
                    val = f"{struct.unpack('>H', rd_[:2])[0]} {self.name(rs + 2)[0]}"
                elif t == 16:
                    val, i = [], 0
                    while i < len(rd_):
                        val.append(rd_[i + 1:i + 1 + rd_[i]].decode("utf-8", "replace"))
                        i += 1 + rd_[i]
                    val = " ".join(val)
                elif t == 6:
                    val = self.name(rs)[0] + " (zone authority)"
                else:
                    val = rd_.hex()
                self.spans.append((rs, rs + rdl, "RDATA", f"{tn}: {val}", "data"))
                out[sect].append(dict(name=nm, type=tn, ttl=ttl, data=val))
                off = rs + rdl
        return out


def parse(data):
    r = _Reader(data)
    msg = r.parse()
    return msg, r.spans


def _ask(pkt, server, port=53, timeout=2.5):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        t0 = time.perf_counter()
        s.sendto(pkt, (server, port))
        resp, addr = s.recvfrom(4096)
        return resp, (time.perf_counter() - t0) * 1000, s.getsockname()
    finally:
        s.close()


def resolve(name, qtype="A", server=None):
    server = server or system_resolver()
    pkt, qspans, qid = build_query(name, qtype, rd=True)
    resp, ms, local = _ask(pkt, server)
    msg, rspans = parse(resp)
    return dict(server=server, query=pkt, qspans=qspans, resp=resp, rspans=rspans, msg=msg,
                ms=ms, local=local)


def iterative(name, qtype="A", max_hops=12):
    """Generator: one dict per server asked, starting at a root server."""
    server_name, server_ip = ROOT
    for hop in range(max_hops):
        pkt, _, _ = build_query(name, qtype, rd=False)
        try:
            resp, ms, _ = _ask(pkt, server_ip)
        except OSError as e:
            yield dict(hop=hop, server=server_name, ip=server_ip, error=str(e))
            return
        msg, _ = parse(resp)
        step = dict(hop=hop, server=server_name, ip=server_ip, ms=ms, msg=msg, size=len(resp))
        if msg["answer"] or msg["rcode"] != "NOERROR":
            step["final"] = True
            yield step
            return
        ns = [r["data"] for r in msg["authority"] if r["type"] == "NS"]
        glue = {r["name"]: r["data"] for r in msg["additional"] if r["type"] == "A"}
        nxt = next(((n, glue[n]) for n in ns if n in glue), None)
        if nxt is None and ns:
            try:
                nxt = (ns[0], socket.gethostbyname(ns[0].rstrip(".")))
                step["note"] = "no glue record, looked up the server's address separately"
            except OSError:
                nxt = None
        step["referral"] = ns
        yield step
        if nxt is None:
            return
        server_name, server_ip = nxt


def mdns(name, qtype="A", timeout=2.0):
    """Ask everyone on the local network: multicast to 224.0.0.251 port 5353."""
    pkt, qspans, _ = build_query(name, qtype, rd=False, qid=0)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
    s.settimeout(timeout)
    t0 = time.perf_counter()
    s.sendto(pkt, ("224.0.0.251", 5353))
    out = []
    try:
        while True:
            resp, addr = s.recvfrom(4096)
            msg, rspans = parse(resp)
            out.append(dict(frm=addr, msg=msg, resp=resp, rspans=rspans,
                            ms=(time.perf_counter() - t0) * 1000))
            if msg["answer"]:
                break
    except socket.timeout:
        pass
    finally:
        s.close()
    return dict(query=pkt, qspans=qspans, replies=out)
