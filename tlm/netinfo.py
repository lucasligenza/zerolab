"""
tlm.netinfo - read the Pi's network state straight from the Linux kernel.

/proc/net/tcp   every TCP socket: addresses, ports, state
/proc/net/route the routing table (which way packets leave)
/sys/class/net  network interfaces and their hardware (MAC) addresses
/proc/net/wireless  Wi-Fi signal
"""
import os
import platform
import socket
import struct
import subprocess
import time

STATES = {"01": "ESTABLISHED", "02": "SYN_SENT", "03": "SYN_RECV", "04": "FIN_WAIT1",
          "05": "FIN_WAIT2", "06": "TIME_WAIT", "07": "CLOSE", "08": "CLOSE_WAIT",
          "09": "LAST_ACK", "0A": "LISTEN", "0B": "CLOSING"}
LINUX = platform.system() == "Linux"


def _hex_addr(s):
    ip, port = s.split(":")
    if len(ip) == 8:
        addr = socket.inet_ntoa(struct.pack("<I", int(ip, 16)))
    else:
        b = bytes.fromhex(ip)
        b = b"".join(b[i:i + 4][::-1] for i in range(0, 16, 4))
        addr = socket.inet_ntop(socket.AF_INET6, b)
        if addr.startswith("::ffff:"):
            addr = addr[7:]
    return addr, int(port, 16)


def tcp_table():
    rows = []
    for fn in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(fn) as f:
                next(f)
                for line in f:
                    p = line.split()
                    la, lp = _hex_addr(p[1])
                    ra, rp = _hex_addr(p[2])
                    rows.append(dict(local=la, lport=lp, remote=ra, rport=rp,
                                     state=STATES.get(p[3], p[3]), v6=fn.endswith("6")))
        except OSError:
            pass
    order = {"LISTEN": 0, "ESTABLISHED": 1}
    rows.sort(key=lambda r: (order.get(r["state"], 2), r["lport"]))
    return rows


def interfaces():
    out = []
    try:
        txt = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True,
                             timeout=2).stdout
        for line in txt.splitlines():
            p = line.split()
            name, cidr = p[1], p[3]
            mac = ""
            try:
                with open(f"/sys/class/net/{name}/address") as f:
                    mac = f.read().strip()
            except OSError:
                pass
            out.append(dict(name=name, cidr=cidr, mac=mac))
    except (OSError, subprocess.SubprocessError):
        out.append(dict(name="primary", cidr=primary_ip(), mac=""))
    return out


def primary_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # no packet is sent; this just picks a route
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def gateway():
    try:
        with open("/proc/net/route") as f:
            next(f)
            for line in f:
                p = line.split()
                if p[1] == "00000000":
                    return p[0], socket.inet_ntoa(struct.pack("<I", int(p[2], 16)))
    except OSError:
        pass
    return None, None


def dns_servers():
    out = []
    try:
        with open("/etc/resolv.conf") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2 and p[0] == "nameserver":
                    out.append(p[1])
    except OSError:
        pass
    return out


def wifi():
    try:
        with open("/proc/net/wireless") as f:
            lines = f.read().splitlines()[2:]
        for line in lines:
            p = line.split()
            return dict(iface=p[0].rstrip(":"), quality=float(p[2].rstrip(".")),
                        level=float(p[3].rstrip(".")))
    except (OSError, IndexError, ValueError):
        pass
    return None


def cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except (OSError, ValueError):
        return None


def uptime():
    try:
        with open("/proc/uptime") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError):
        return None


class SysInfo:
    """Cached system facts for the status bar."""
    def __init__(self):
        self.t, self.data = 0, {}

    def get(self):
        if time.time() - self.t > 2:
            self.t = time.time()
            self.data = dict(host=socket.gethostname(), ip=primary_ip(), temp=cpu_temp())
        return self.data
