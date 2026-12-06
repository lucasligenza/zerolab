# How networking works: a hands-on path with ZeroLab

Each lesson uses something you can run and see. Do them in order. Run commands marked **Pi** over SSH, and commands marked **Laptop** in PowerShell.

---

## 1. Addresses: who is who on your network

**Lab:** Network tile → **Sockets** tab (left panel).

- **IP address** (`192.168.1.42/24`): the Pi's address on your home network. The `/24` means the first 3 numbers are the network, so up to 256 devices share `192.168.1.x`.
- **Router / gateway**: where the Pi sends anything that isn't on your local network (the internet).
- **MAC**: the hardware ID of the Wi-Fi chip. IP addresses are for finding machines across networks, and MAC addresses are for the last hop over the air.

Try (**Pi**): `ip addr`, `ip route`, `cat /etc/resolv.conf`
Try (**Laptop**): `ipconfig`. Find your laptop's IP. It should share the first three numbers with the Pi's.

## 2. Names → addresses: DNS

**Lab:** Network → **DNS** tab. Use ↑↓ to switch mode, then Enter.

1. **normal**: the lab builds a DNS query **byte by byte**, sends it over UDP port 53, and colors every byte of the reply.
   Look for the 2-byte **ID** echoed back, the **flags**, the name written as `7 example 3 com 0`, and the **compression pointer** (`c0 0c`) that says "same name as byte 12".
2. **iterative from the root**: does the whole lookup yourself.
   A root server says "ask the `.com` servers", a `.com` server says "ask example.com's servers", and those give the answer. Every website lookup on earth works like this. Your router normally does it for you, and caches the result.
3. **mDNS**: type `pi-zero` (or your laptop's name).
   This one sends to the multicast address `224.0.0.251:5353`, which every device on the Wi-Fi hears, and the owner of the name answers. That's how `pi-zero.local` works with no DNS server at all.

Compare (**Pi**, after `setup_pi.sh`): `dig example.com` shows the same fields that the lab decodes.

## 3. Ports and sockets: which program gets the data

**Lab:** Network → **Server** tab, press `s`. Then switch to the **Sockets** tab.

- A **port** picks the program on a machine: the lab server **LISTENs** on port 8080.
- Open `http://pi-zero.local:8080` on your laptop, then flip back to **Sockets**. You'll see
  `ESTABLISHED 192.168.1.42:8080 ⇄ 192.168.1.37:53122`: your laptop used a random **ephemeral port** (53122) for that one connection.
- When the connection closes, the row turns into **TIME_WAIT**. The kernel keeps it for about a minute so late packets don't get confused with a new connection.

The lab reads this straight from the kernel file `/proc/net/tcp`. Compare (**Pi**): `ss -tn`

## 4. The TCP handshake

**Lab:** Network → **Wire** tab. Fetch `http://localhost:8080/api/status`, then fetch it again from your laptop:

**Laptop:** `python wire.py http://pi-zero.local:8080/api/status`

Step ② is the **three-way handshake**: SYN → SYN-ACK → ACK. `connect()` returns after one round trip, so the "connect" time is roughly your **ping** time to the Pi. From localhost it's ~0.1 ms, and over Wi-Fi it's a few ms.

Watch the actual packets (**Pi**, in a second tmux window with Ctrl+B C):
```bash
sudo tcpdump -i wlan0 -n port 8080
```
Then reload the page on your laptop. Flags: `[S]` = SYN, `[S.]` = SYN-ACK, `[.]` = ACK, `[P.]` = data, `[F.]` = closing.

## 5. HTTP: it's just text

**Lab:** Network → **Server** tab, then use ↑↓ to pick a request from your browser.
The bottom panel shows the **raw request** exactly as it arrived, each line ending in `␍␊`, with notes on what each header means.
Your browser sends a lot more than `wire.py` does (`Accept-Language`, `User-Agent`, …).

On the laptop, open `http://pi-zero.local:8080/api/echo`: the server sends your own request back to you.

The lab's server (`tlm/server.py`) is about 200 lines on raw sockets: read bytes until a blank line, split the first line into method / path / version, write `HTTP/1.1 200 OK`, headers, a blank line, then the body.

## 6. Streaming: Server-Sent Events

Open `http://pi-zero.local:8080` on your laptop and press **Generate**. Each token arrives as a separate message on **one open connection**:
```
data: {"tok": " the", "p": 0.98, "top": [...], "attn": [...]}
```
The network panel graphs the time between tokens. That's the Pi thinking plus the Wi-Fi.
**Laptop:** `python wire.py "http://pi-zero.local:8080/api/generate?prompt=Once&n=20"` timestamps every event as it arrives.

## 7. Latency vs bandwidth

**Wire** tab, timing waterfall: DNS → connect → wait → download.
- **Latency** = how long until the first byte (round trips + thinking time).
- **Bandwidth** = how fast the bytes flow after that.
Fetch `/api/status` (small) and `/` (the 15 KB page) and compare the waterfalls. Small requests are all latency.

---

### Challenges

1. Find the **ephemeral port** your laptop used, in three places: the server log, the Sockets tab, and `/api/status`.
2. In the DNS tab, look up `google.com MX` (mail servers). Find the compression pointers in the hex.
3. Run the iterative lookup for `bbc.co.uk`. How many hops? Why one more than for `example.com`?
4. Run `tcpdump` while the brain view streams. Count the `[P.]` packets per token.
5. Add a new endpoint to `tlm/server.py`, for example `/api/temp` that returns just the CPU temperature, and fetch it with `wire.py`.
