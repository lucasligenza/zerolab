"""Networking: addresses, packets, latency, HTTP, DNS, TLS and a chat server, all hands-on."""
import collections
import ipaddress
import re
import socket
import ssl
import subprocess
import threading
import time

from .. import dns, netinfo
from ..journey import ch_network
from ..learn import Chapter, Path, R, Step
from ..ui import C, TextInput

ACC = C["orange"]


# ============================================================ 1. addresses
def to_bits(ip):
    return ".".join(f"{int(o):08b}" for o in ip.split("."))


def subnet(cidr):
    """Everything about a network, from 'address/prefix'."""
    net = ipaddress.ip_interface(cidr)
    n = net.network
    return dict(ip=str(net.ip), mask=str(n.netmask), network=str(n.network_address),
                broadcast=str(n.broadcast_address), prefix=n.prefixlen,
                hosts=max(0, n.num_addresses - 2), first=str(n.network_address + 1),
                last=str(n.broadcast_address - 1))


def read_arp():
    """The ARP cache: IP addresses this machine has recently talked to on the local network, with MACs."""
    rows = []
    try:
        with open("/proc/net/arp") as f:
            next(f)
            for line in f:
                p = line.split()
                if p[3] != "00:00:00:00:00:00":
                    rows.append((p[0], p[3], p[5]))
    except OSError:
        pass
    return rows


def ch_addr(app):
    ip = netinfo.primary_ip()
    cidr = next((i["cidr"] for i in netinfo.interfaces() if i["cidr"].startswith(ip)), f"{ip}/24")
    inp = TextInput(cidr, "an address with a prefix, e.g. 192.168.1.42/24")

    def v1():
        r = R().text("Every device on a network has an IP address: four numbers 0-255, which are really 32 bits. "
                     "Routers only ever look at the bits.")
        r.gap().kv("this machine", ip, "cyan").kv("in binary", to_bits(ip), "yellow").gap()
        for itf in netinfo.interfaces():
            r.kv(itf["name"], f"{itf['cidr']}   {itf['mac']}")
        gw = netinfo.gateway()
        r.gap().kv("router (gateway)", gw[1] or "?", "green")
        r.note("lo = loopback (127.0.0.1): a network inside the machine that never leaves it.")
        return r

    def v2():
        try:
            s = subnet(inp.value.strip())
        except ValueError as e:
            return R().bad(f"not a valid address/prefix: {e}")
        r = R().text("The /prefix says how many leading bits name the network. The rest number the devices. "
                     "AND the address with the mask to get the network:")
        r.gap().kv("address", f"{to_bits(s['ip'])}   {s['ip']}", "cyan")
        r.kv(f"mask /{s['prefix']}", f"{to_bits(s['mask'])}   {s['mask']}", "magenta")
        r.kv("AND = network", f"{to_bits(s['network'])}   {s['network']}", "green")
        r.gap().kv("broadcast", s["broadcast"]).kv("usable hosts", f"{s['hosts']:,}  ({s['first']} → {s['last']})")
        r.gap().note("Try /16, /28 or /30. Smaller networks (bigger prefix) are how homelabs and clouds split "
                     "machines into separate zones.")
        return r

    ctx = {}

    def a3():
        ctx["arp"] = read_arp()

    def v3():
        r = R().text("Inside your network, packets are delivered by MAC address, not IP. ARP is the question "
                     "'who has 192.168.1.1? tell me your MAC'. The kernel caches the answers:")
        rows = ctx.get("arp") or read_arp()
        if not rows:
            return r.warn("ARP table is empty or unreadable (Linux only).")
        r.gap().table(["IP address", "MAC address", "interface"], [(a, (m, "cyan"), i) for a, m, i in rows],
                      [17, 19, 10])
        r.gap().note("The first half of a MAC identifies the manufacturer. Press Enter to refresh after you "
                     "open the lab page from your laptop: its IP will appear here.")
        return r

    return [
        Step("Your address", "Where is this Pi on the network?", netinfo.primary_ip, ("s.connect",), view=v1),
        Step("Subnet math (try it!)", "Type any address/prefix.", subnet, ("ipaddress.ip_interface", "netmask",
                                                                         "broadcast"), view=v2, inp=inp),
        Step("Neighbours and ARP", "IP addresses meet hardware.", read_arp, ("/proc/net/arp",), view=v3,
             act=a3, label="refresh"),
    ]


# ============================================================ 2. packets
def udp_echo_test(n=200):
    """Send n UDP datagrams to an echo server on this machine and time each round trip."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    stop = threading.Event()

    def echo():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                data, addr = srv.recvfrom(2048)
                srv.sendto(data, addr)                     # no connection, no guarantee: just send it back
            except socket.timeout:
                pass
    threading.Thread(target=echo, daemon=True).start()
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cli.settimeout(0.5)
    times, lost = [], 0
    for i in range(n):
        t0 = time.perf_counter()
        cli.sendto(f"ping {i}".encode(), ("127.0.0.1", port))
        try:
            cli.recvfrom(2048)
            times.append((time.perf_counter() - t0) * 1e6)
        except socket.timeout:
            lost += 1
        yield times, lost
    stop.set()
    cli.close()
    srv.close()


def tcp_echo_test(n=200):
    """Same test over TCP: first a handshake, then a reliable, ordered byte stream."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def echo():
        conn, _ = srv.accept()
        while True:
            data = conn.recv(2048)
            if not data:
                break
            conn.sendall(data)
        conn.close()
    threading.Thread(target=echo, daemon=True).start()
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t0 = time.perf_counter()
    cli.connect(("127.0.0.1", port))                       # SYN, SYN-ACK, ACK
    handshake = (time.perf_counter() - t0) * 1e6
    times = []
    for i in range(n):
        msg = f"ping {i:05d}".encode()
        t0 = time.perf_counter()
        cli.sendall(msg)
        got = b""
        while len(got) < len(msg):
            got += cli.recv(2048)
        times.append((time.perf_counter() - t0) * 1e6)
        yield handshake, times
    cli.close()
    srv.close()


def framing_demo():
    """TCP is a stream of bytes: three sends can arrive as one recv. So protocols add framing."""
    a, b = socket.socketpair()
    for word in (b"hello", b"from", b"the Pi"):
        a.sendall(word)                                    # three separate messages...
    time.sleep(0.05)
    raw = b.recv(1024)                                     # ...arrive glued together
    for word in (b"hello", b"from", b"the Pi"):
        a.sendall(len(word).to_bytes(2, "big") + word)     # fix: put the length in front
    time.sleep(0.05)
    buf, msgs = b.recv(1024), []
    while buf:
        n = int.from_bytes(buf[:2], "big")
        msgs.append(buf[2:2 + n])
        buf = buf[2 + n:]
    a.close()
    b.close()
    return raw, msgs


def throughput_test(seconds=3.0, chunk=65536):
    """Push bytes through a local TCP connection as fast as possible."""
    a, b = socket.socketpair()
    total, stop = [0], threading.Event()

    def drain():
        while not stop.is_set():
            try:
                d = b.recv(1 << 20)
            except OSError:
                break
            if not d:
                break
            total[0] += len(d)
    threading.Thread(target=drain, daemon=True).start()
    payload = b"x" * chunk
    t0 = time.perf_counter()
    samples, last_t, last_n = [], t0, 0
    while time.perf_counter() - t0 < seconds:
        a.sendall(payload)
        now = time.perf_counter()
        if now - last_t > 0.15:
            samples.append((total[0] - last_n) / (now - last_t) / 1e6)
            last_t, last_n = now, total[0]
            yield samples
    stop.set()
    a.close()
    b.close()
    yield samples


def ch_packets(app):
    ctx = {}

    def run_udp():
        for t, lost in udp_echo_test():
            ctx["udp"] = (list(t), lost)
            yield

    def run_tcp():
        for hs, t in tcp_echo_test():
            ctx["tcp"] = (hs, list(t))
            yield

    def run_tp():
        for s in throughput_test():
            ctx["tp"] = list(s)
            yield

    def v1():
        r = R().text("UDP sends independent packets ('datagrams'). No setup, no delivery guarantee, no order. "
                     "DNS, games, video calls and voice use it because waiting for a lost packet is worse than "
                     "skipping it. Enter: 200 round trips through this machine.")
        if "udp" in ctx:
            t, lost = ctx["udp"]
            if t:
                r.gap().kv("round trips", len(t)).kv("lost", lost, "good" if not lost else "bad")
                r.kv("average", f"{sum(t) / len(t):.0f} µs").kv("fastest / slowest", f"{min(t):.0f} / {max(t):.0f} µs")
                r.chart([(t, "cyan")], 8)
        return r

    def v2():
        r = R().text("TCP first shakes hands, then guarantees every byte arrives, in order, retransmitting if "
                     "needed. The web, SSH and email use it. Enter: the same 200 round trips over TCP.")
        if "tcp" in ctx:
            hs, t = ctx["tcp"]
            r.gap().kv("handshake", f"{hs:.0f} µs").kv("round trips", len(t))
            if t:
                r.kv("average", f"{sum(t) / len(t):.0f} µs", "cyan")
                if "udp" in ctx and ctx["udp"][0]:
                    u = ctx["udp"][0]
                    r.kv("UDP average was", f"{sum(u) / len(u):.0f} µs")
                r.chart([(t, "magenta")], 8)
        return r

    def v3():
        raw, msgs = framing_demo()
        r = R().text("A classic bug: TCP has no message boundaries. We sent 'hello', 'from', 'the Pi' as three "
                     "separate sends. The receiver got:")
        r.gap().code(repr(raw), "red").gap()
        r.text("The fix every protocol uses is framing: put each message's length first (HTTP uses "
               "Content-Length, SSH and TLS use length fields).")
        r.gap().code("  ".join(repr(m) for m in msgs), "green")
        return r

    def v4():
        r = R().text("How many bytes per second can this machine move through its own network stack? "
                     "Enter runs a 3-second blast over a local TCP connection.")
        s = ctx.get("tp")
        if s:
            r.gap().kv("now", f"{s[-1]:.0f} MB/s", "cyan").kv("peak", f"{max(s):.0f} MB/s")
            r.chart([(s, "cyan")], 8, lo=0)
            r.note("Over Wi-Fi the Pi Zero 2 W manages a few MB/s: the radio, not the CPU, is the limit.")
        return r

    return [
        Step("UDP: fire and forget (try it!)", "", udp_echo_test, ("srv.sendto", "cli.sendto"), view=v1,
             act=run_udp, label="run 200 UDP pings"),
        Step("TCP: a reliable stream (try it!)", "", tcp_echo_test, ("cli.connect", "cli.sendall"), view=v2,
             act=run_tcp, label="run 200 TCP pings"),
        Step("Streams have no messages", "", framing_demo, ("len(word).to_bytes", "buf[2:2 + n]"), view=v3),
        Step("Throughput (try it!)", "", throughput_test, ("a.sendall(payload)",), view=v4, act=run_tp,
             label="3-second blast"),
    ]


# ============================================================ 3. latency
def ping(host, count=4):
    """Use the system ping (ICMP needs special permission, which ping has). Returns times in ms."""
    try:
        out = subprocess.run(["ping", "-c", str(count), "-W", "2", host], capture_output=True, text=True,
                             timeout=count * 3 + 3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [float(m) for m in re.findall(r"time[=<]([\d.]+)", out)]


def ch_latency(app):
    ctx = {"res": collections.OrderedDict()}

    def run():
        gw = netinfo.gateway()[1]
        targets = [("this machine", "127.0.0.1"), ("your router", gw), ("Cloudflare DNS", "1.1.1.1"),
                   ("google.com", "google.com")]
        ctx["res"].clear()
        for name, host in targets:
            if not host:
                continue
            ctx["res"][name] = "…"
            yield
            t = ping(host)
            ctx["res"][name] = t if t is not None else "ping unavailable"
            yield

    def v():
        r = R().text("Latency is the time for a round trip. It grows with distance and every hop in between. "
                     "Enter pings four places, from inside the Pi to the other side of the internet.")
        res = ctx["res"]
        if not res:
            return r
        hi = max([max(t) for t in res.values() if isinstance(t, list) and t] or [1])
        r.gap()
        for name, t in res.items():
            if isinstance(t, list) and t:
                avg = sum(t) / len(t)
                r.bar(name, avg / hi, f"{avg:.1f} ms", ["green", "yellow", "orange"], 16)
            else:
                r.kv(name, t, "dim")
        r.gap().note("Light in fibre covers about 200 km per millisecond. Wi-Fi alone usually adds a few ms. "
                     "A big jump between router and internet is your ISP's network.")
        return r

    return [Step("How far away is everything? (try it!)", "", ping, ("subprocess.run", "re.findall"), view=v,
                 act=run, label="ping 4 places")]


# ============================================================ 5. DNS
def ch_dns(app):
    ctx = {}
    inp = TextInput("example.com", "a domain")

    def a1():
        ctx["r"] = dns.resolve(inp.value.strip() or "example.com")

    def v1():
        r = R().text("Ask your resolver over UDP port 53. Every byte below is built by tlm/dns.py.")
        res = ctx.get("r")
        if not res:
            return r.note("Press Enter to look it up.")
        m = res["msg"]
        ans = ", ".join(f"{a['type']} {a['data']}" for a in m["answer"]) or m["rcode"]
        r.gap().kv("server", res["server"]).kv("time", f"{res['ms']:.1f} ms").kv("answer", ans, "good")
        r.gap().title("query", "yellow").hex(res["query"], res["qspans"], _DNS, 3)
        r.title("response", "yellow").hex(res["resp"], res["rspans"], _DNS, 6)
        return r

    def a2():
        ctx["hops"] = []
        for hop in dns.iterative(inp.value.strip() or "example.com"):
            ctx["hops"].append(hop)
            yield

    def v2():
        r = R().text("Now be the resolver: start at a root server and follow the referrals yourself.")
        for hop in ctx.get("hops", []):
            line = f"{hop['server']} ({hop['ip']})"
            if "error" in hop:
                r.bad(f"hop {hop['hop'] + 1}: {line}: {hop['error']}")
            elif hop.get("final"):
                ans = ", ".join(f"{a['type']} {a['data']}" for a in hop["msg"]["answer"][:3]) or hop["msg"]["rcode"]
                r.good(f"hop {hop['hop'] + 1}: {line} → {ans}")
            else:
                refs = ", ".join(n.rstrip(".") for n in hop.get("referral", [])[:2])
                r.text(f"hop {hop['hop'] + 1}: {line} {hop.get('ms', 0):.0f} ms → ask {refs}", "text")
        return r

    def a3():
        host = socket.gethostname()
        ctx["mdns"] = dns.mdns(host + ".local")

    def v3():
        r = R().text("No DNS server at all: shout 'who is pi-zero.local?' to the multicast address 224.0.0.251 "
                     "and the owner answers. That's how your laptop found the Pi.")
        res = ctx.get("mdns")
        if res:
            if res["replies"]:
                rep = res["replies"][0]
                ans = ", ".join(f"{a['type']} {a['data']}" for a in rep["msg"]["answer"])
                r.gap().good(f"answer from {rep['frm'][0]} in {rep['ms']:.0f} ms: {ans}")
                r.hex(rep["resp"], rep["rspans"], _DNS, 5)
            else:
                r.warn("no reply (mDNS may be blocked on this network)")
        return r

    return [
        Step("Resolve a name (try it!)", "Type a domain, press Enter.", dns.build_query, ("struct.pack",), view=v1,
             act=a1, label="look it up", inp=inp),
        Step("Iterative: root → TLD → site (try it!)", "", dns.iterative, ("_ask(pkt, server_ip)", "glue"),
             view=v2, act=a2, label="walk from the root", inp=inp),
        Step("mDNS: names with no server (try it!)", "", dns.mdns, ("224.0.0.251",), view=v3, act=a3,
             label="ask the local network"),
    ]


_DNS = {"header": C["cyan"], "name": C["green"], "question": C["yellow"], "rr": C["purple"], "data": C["magenta"]}


# ============================================================ 6. TLS
def tls_probe(host, port=443):
    """Open a TLS connection like a browser does and report what was agreed."""
    ctx = ssl.create_default_context()                     # trusts the same CAs as the OS
    t0 = time.perf_counter()
    raw = socket.create_connection((host, port), timeout=6)
    tcp_ms = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    s = ctx.wrap_socket(raw, server_hostname=host)        # the TLS handshake happens here
    tls_ms = (time.perf_counter() - t1) * 1000
    cert = s.getpeercert()
    info = dict(version=s.version(), cipher=s.cipher()[0], bits=s.cipher()[2], tcp_ms=tcp_ms, tls_ms=tls_ms,
                subject=dict(x[0] for x in cert["subject"]), issuer=dict(x[0] for x in cert["issuer"]),
                expires=cert["notAfter"], sans=[v for k, v in cert.get("subjectAltName", ()) if k == "DNS"])
    s.close()
    return info


def ch_tls(app):
    ctx = {}
    inp = TextInput("example.com", "a website")

    def a():
        try:
            ctx["tls"] = tls_probe(inp.value.strip())
            ctx.pop("err", None)
        except Exception as e:
            ctx["err"] = f"{type(e).__name__}: {e}"

    def v():
        r = R().text("HTTPS = HTTP inside TLS. The handshake agrees on keys (Diffie-Hellman, see the security "
                     "path), and the server proves its identity with a certificate signed by an authority your "
                     "OS trusts. After that, the wire view shows only random-looking bytes.")
        if ctx.get("err"):
            return r.gap().bad(ctx["err"])
        t = ctx.get("tls")
        if not t:
            return r
        r.gap().kv("protocol", t["version"], "good").kv("cipher", f"{t['cipher']} ({t['bits']}-bit)")
        r.kv("TCP handshake", f"{t['tcp_ms']:.0f} ms").kv("TLS handshake", f"{t['tls_ms']:.0f} ms", "cyan")
        r.kv("certificate for", t["subject"].get("commonName", "?"))
        r.kv("signed by", f"{t['issuer'].get('organizationName', '')} · {t['issuer'].get('commonName', '')}")
        r.kv("valid until", t["expires"]).kv("also covers", ", ".join(t["sans"][:4]) + ("…" if len(t["sans"]) > 4 else ""))
        r.gap().note("TLS 1.3 needs one round trip for the handshake, so its time is roughly one more ping.")
        return r

    return [Step("The padlock: TLS (try it!)", "", tls_probe, ("create_default_context", "wrap_socket",
                                                               "getpeercert"), view=v, act=a,
                 label="connect securely", inp=inp)]


# ============================================================ 7. chat server
class ChatServer:
    """A multi-user chat: one thread per client, every message is sent to everyone else."""
    def __init__(self, port=9009):
        self.port, self.clients, self.log = port, {}, collections.deque(maxlen=200)
        self.lock = threading.Lock()
        self.sock = None

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.listen(8)
        self.sock.settimeout(0.5)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while self.sock:
            try:
                conn, addr = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self.lock:
                self.clients[conn] = f"{addr[0]}:{addr[1]}"
            self.broadcast(f"* {addr[0]} joined", None)
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        buf = b""
        conn.sendall(b"welcome to the ZeroLab chat! type a message and press enter\n")
        while True:
            try:
                data = conn.recv(1024)
            except OSError:
                break
            if not data:
                break
            buf += data
            while b"\n" in buf:                            # framing: one message per line
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", "replace").strip()
                if text:
                    self.broadcast(f"{self.clients.get(conn, '?')}: {text}", conn)
        with self.lock:
            who = self.clients.pop(conn, "?")
        self.broadcast(f"* {who} left", None)
        conn.close()

    def broadcast(self, msg, sender):
        self.log.append((time.strftime("%H:%M:%S"), msg))
        with self.lock:
            targets = [c for c in self.clients if c is not sender]
        for c in targets:
            try:
                c.sendall((msg + "\n").encode())
            except OSError:
                pass

    def stop(self):
        s, self.sock = self.sock, None
        if s:
            s.close()
        with self.lock:
            for c in list(self.clients):
                c.close()
            self.clients.clear()


def ch_chat(app):
    srv = ChatServer()
    ctx = {"on": False}
    inp = TextInput("", "type a message as 'pi' and press Enter")
    host, ip = socket.gethostname(), netinfo.primary_ip()

    def a1():
        if not ctx["on"]:
            srv.start()
            ctx["on"] = True

    def v1():
        r = R().text("Everything so far, combined: a TCP server, one thread per connection, line-based framing, "
                     "and a broadcast loop. Enter starts it on port 9009.")
        if not ctx["on"]:
            return r
        r.gap().good("✓ chat server running")
        r.text("From your laptop (PowerShell, in the zerolab folder):", "text")
        r.code(f"  python chat.py {host}.local", "cyan")
        r.note(f"or from any machine with netcat:  nc {ip} 9009")
        r.gap().kv("connected", len(srv.clients))
        for who in list(srv.clients.values()):
            r.text("  • " + who, "green")
        r.gap().title("messages", "yellow")
        for t, m in list(srv.log)[-12:]:
            r.text(f"{t}  {m}", "text")
        return r

    def a2():
        if ctx["on"] and inp.value.strip():
            srv.broadcast(f"pi: {inp.value.strip()}", None)
            inp.set("")

    def v2():
        r = v1() if ctx["on"] else R().warn("start the server in the previous step first")
        return r

    steps = [
        Step("Run a chat server (try it!)", "", ChatServer, ("def broadcast", "self.sock.accept",
                                                            "while b\"\\n\" in buf"), view=v1, act=a1,
             label="start on port 9009"),
        Step("Talk from the Pi", "", ChatServer.broadcast, ("c.sendall",), view=v2, act=a2, label="send",
             inp=inp),
    ]
    steps[0].cleanup = srv.stop
    return steps


# ============================================================ path
def _live(ch, label):
    ch.live_label = label
    return ch


PATH = Path("net", "Networking", "⇅", ACC,
            "from IP addresses to your own chat server, measured on your Pi",
            [
                Chapter("addr", "Addresses and subnets", "IPs, masks, ARP", ACC, ch_addr, n=3),
                Chapter("pkt", "Packets: UDP vs TCP", "datagrams, streams, framing, speed", C["cyan"], ch_packets,
                        n=4),
                Chapter("lat", "Latency", "how far away is everything", C["yellow"], ch_latency, n=1),
                _live(Chapter("http", "HTTP by hand", "socket, bind, listen, accept, respond", C["magenta"],
                              ch_network, n=6), "Live · happening on your network right now"),
                Chapter("dns", "DNS deep dive", "recursive, iterative, multicast", C["green"], ch_dns, n=3),
                Chapter("tls", "TLS: the padlock", "certificates and encryption", C["blue"], ch_tls, n=1),
                Chapter("chat", "Build a chat server", "everything combined", C["pink"], ch_chat, n=2),
            ],
            "Learn how data actually moves: addresses, packets, the TCP handshake, HTTP and DNS written by "
            "hand, TLS, and a multi-user chat server your laptop can join.")
