#!/usr/bin/env python3
"""
chat.py - join the ZeroLab chat server (Networking path, chapter 7).
Standard library only: works on Windows, Mac and Linux.

    python chat.py pi-zero.local
"""
import socket
import sys
import threading


def main():
    host = sys.argv[1] if len(sys.argv) > 1 else "pi-zero.local"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 9009
    s = socket.create_connection((host, port), timeout=10)
    s.settimeout(None)
    print(f"connected to {host}:{port} from your port {s.getsockname()[1]}. Ctrl+C to leave.\n")

    def listen():
        buf = b""
        while True:
            data = s.recv(1024)
            if not data:
                print("\n[server closed the connection]")
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                print("\r" + line.decode("utf-8", "replace") + "\n> ", end="", flush=True)

    threading.Thread(target=listen, daemon=True).start()
    try:
        while True:
            msg = input("> ")
            s.sendall((msg + "\n").encode())
    except (KeyboardInterrupt, EOFError):
        pass
    s.close()


if __name__ == "__main__":
    main()
