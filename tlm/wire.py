"""
tlm.wire - an HTTP client that shows every step on the wire.
Standard library only, so it also runs on Windows without NumPy.

  1. DNS       turn the hostname into an IP address
  2. TCP       three-way handshake (connect() returns after SYN, SYN-ACK, ACK)
  3. request   the exact bytes we send
  4. response  status line, headers, then the body as it arrives
"""
import socket
import time
from urllib.parse import urlsplit


def fetch(url, timeout=15, max_body=200_000):
    """Generator of (kind, data) events."""
    if "://" not in url:
        url = "http://" + url
    u = urlsplit(url)
    if u.scheme != "http":
        yield ("error", "only plain http:// is shown on the wire (https is encrypted)")
        return
    host, port = u.hostname, u.port or 80
    path = (u.path or "/") + (("?" + u.query) if u.query else "")
    t0 = time.perf_counter()
    yield ("dns_start", host)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        yield ("error", f"DNS lookup failed: {e}")
        return
    ips = []
    for fam, _, _, _, sa in infos:
        if sa[0] not in [i for _, i in ips]:
            ips.append(("IPv4" if fam == socket.AF_INET else "IPv6", sa[0]))
    t_dns = time.perf_counter()
    yield ("dns", dict(ips=ips, ms=(t_dns - t0) * 1000))
    fam, _, _, _, sa = sorted(infos, key=lambda i: i[0] != socket.AF_INET)[0]
    s = socket.socket(fam, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sa)
    except OSError as e:
        yield ("error", f"TCP connect to {sa[0]}:{sa[1]} failed: {e}")
        return
    t_conn = time.perf_counter()
    yield ("connect", dict(local=s.getsockname()[:2], remote=sa[:2], ms=(t_conn - t_dns) * 1000))
    req = (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: zerolab-wire/1.0\r\n"
           f"Accept: */*\r\nConnection: close\r\n\r\n").encode()
    s.sendall(req)
    t_sent = time.perf_counter()
    yield ("sent", dict(raw=req, ms=(t_sent - t0) * 1000))
    buf, got_head, total, first = b"", False, 0, None
    try:
        while True:
            chunk = s.recv(4096)
            now = time.perf_counter()
            if not chunk:
                break
            total += len(chunk)
            if first is None:
                first = now
                yield ("first_byte", dict(ms=(now - t_sent) * 1000))
            if not got_head:
                buf += chunk
                if b"\r\n\r\n" in buf:
                    head, body = buf.split(b"\r\n\r\n", 1)
                    lines = head.decode("latin-1").split("\r\n")
                    yield ("headers", dict(status=lines[0], headers=lines[1:], raw=head))
                    got_head = True
                    if body:
                        yield ("body", dict(data=body, ms=(now - t_sent) * 1000))
            else:
                yield ("body", dict(data=chunk, ms=(now - t_sent) * 1000))
            if total > max_body:
                yield ("note", "stopped reading after 200 KB")
                break
    except socket.timeout:
        yield ("note", "timed out waiting for more data")
    finally:
        s.close()
    yield ("close", dict(bytes=total, ms=(time.perf_counter() - t0) * 1000))
