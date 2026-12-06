"""
tlm.server - an HTTP/1.1 server written directly on TCP sockets (no frameworks).

It reads raw bytes from the connection, finds the request line and headers,
and writes the response by hand. Every connection is logged with its raw
bytes so you can see exactly what browsers send.

  GET /                 the browser brain view (web/index.html)
  GET /api/status       server + your connection details, as JSON
  GET /api/echo         sends your own request back to you, byte for byte
  GET /api/generate     streams tokens + attention as Server-Sent Events
  GET /api/search?q=    hybrid search results as JSON
"""
import collections
import json
import os
import socket
import threading
import time
from urllib.parse import unquote_plus

from . import netinfo

WEB = os.path.join(os.path.dirname(__file__), "web")
REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
           500: "Internal Server Error", 503: "Service Unavailable"}


def parse_query(qs):
    out = {}
    for part in qs.split("&"):
        if part:
            k, _, v = part.partition("=")
            out[unquote_plus(k)] = unquote_plus(v)
    return out


class LabServer:
    def __init__(self, port=8080, backend=None):
        self.port, self.backend = port, backend
        self.sock, self.running = None, False
        self.log = collections.deque(maxlen=400)
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.stats = dict(requests=0, bytes_in=0, bytes_out=0, open=0)
        self.started = None
        self.error = None

    # ------------------------------------------------------------ lifecycle
    def start(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("0.0.0.0", self.port))
            s.listen(16)
            s.settimeout(0.5)
        except OSError as e:
            self.error = str(e)
            return False
        self.sock, self.running, self.started, self.error = s, True, time.time(), None
        self._event("listen", None, f"listening on 0.0.0.0:{self.port}")
        threading.Thread(target=self._accept, daemon=True).start()
        return True

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self._event("stop", None, "server stopped")

    def _event(self, kind, addr, text, **extra):
        with self.lock:
            self.log.append(dict(t=time.time(), kind=kind, addr=addr, text=text, **extra))

    def _accept(self):
        while self.running:
            try:
                conn, addr = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self.lock:
                self.stats["open"] += 1
            self._event("open", addr, "TCP connection accepted (handshake done)")
            threading.Thread(target=self._handle, args=(conn, addr), daemon=True).start()

    # ------------------------------------------------------------ one connection
    def _handle(self, conn, addr):
        t0 = time.perf_counter()
        conn.settimeout(10)
        raw, sent, status, path = b"", 0, 0, "?"
        try:
            while b"\r\n\r\n" not in raw and len(raw) < 16384:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw += chunk
            if not raw:
                return
            head = raw.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            lines = head.split("\r\n")
            parts = lines[0].split(" ")
            if len(parts) != 3:
                status, sent = self._send(conn, 400, "text/plain", b"bad request line\n")
                return
            method, target, version = parts
            headers = {}
            for ln in lines[1:]:
                k, _, v = ln.partition(":")
                headers[k.strip().lower()] = v.strip()
            path, _, qs = target.partition("?")
            q = parse_query(qs)
            with self.lock:
                self.stats["requests"] += 1
                self.stats["bytes_in"] += len(raw)
            self._event("request", addr, f"{method} {target}", raw=head, method=method, path=path)
            if method != "GET":
                status, sent = self._send(conn, 405, "text/plain", b"only GET here\n")
            else:
                status, sent = self._route(conn, addr, path, q, head)
        except (OSError, ValueError) as e:
            self._event("error", addr, str(e))
        finally:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
            ms = (time.perf_counter() - t0) * 1000
            with self.lock:
                self.stats["open"] -= 1
                self.stats["bytes_out"] += sent
            self._event("close", addr, f"{status} {REASONS.get(status, '')} · {sent:,} bytes · {ms:.0f} ms",
                        status=status, sent=sent, ms=ms, path=path)

    def _send(self, conn, status, ctype, body, extra=""):
        head = (f"HTTP/1.1 {status} {REASONS.get(status, '')}\r\n"
                f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                f"Server: zerolab\r\nConnection: close\r\n{extra}\r\n").encode()
        conn.sendall(head + body)
        return status, len(head) + len(body)

    def _json(self, conn, obj, status=200):
        return self._send(conn, status, "application/json", json.dumps(obj).encode())

    def _route(self, conn, addr, path, q, head):
        if path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                return self._send(conn, 200, "text/html; charset=utf-8", f.read())
        if path == "/api/echo":
            return self._send(conn, 200, "text/plain; charset=utf-8",
                              ("This is exactly what your browser sent:\n\n" + head + "\r\n\r\n").encode())
        if path == "/api/status":
            info = self.backend.status() if self.backend else {}
            local = conn.getsockname()
            return self._json(conn, dict(
                server=dict(host=socket.gethostname(), ip=local[0], port=local[1],
                            temp=netinfo.cpu_temp(), uptime=netinfo.uptime()),
                you=dict(ip=addr[0], port=addr[1],
                         note="your computer picked this temporary 'ephemeral' port for this one connection"),
                stats=dict(self.stats), **info))
        if path == "/api/search":
            if not self.backend:
                return self._json(conn, {"error": "no backend"}, 503)
            with self.model_lock:
                res = self.backend.search(q.get("q", ""), q.get("mode", "hybrid"))
            return self._json(conn, res)
        if path == "/api/generate":
            return self._stream(conn, addr, q)
        return self._send(conn, 404, "text/plain", b"not found\n")

    def _stream(self, conn, addr, q):
        """Server-Sent Events: keep the connection open and push one event per token."""
        if not self.backend or not self.backend.can_generate():
            return self._json(conn, {"error": "no transformer trained yet"}, 503)
        head = ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                "Server: zerolab\r\nConnection: close\r\n\r\n").encode()
        conn.sendall(head)
        sent = len(head)
        n = max(1, min(300, int(q.get("n", 80) or 80)))
        temp = float(q.get("temp", 0.8) or 0.8)
        with self.model_lock:
            for ev in self.backend.generate(q.get("prompt", ""), n, temp):
                msg = f"data: {json.dumps(ev)}\n\n".encode()
                conn.sendall(msg)
                sent += len(msg)
        end = b"event: done\ndata: {}\n\n"
        conn.sendall(end)
        return 200, sent + len(end)
