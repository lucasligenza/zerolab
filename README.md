# ZeroLab

[![CI](https://github.com/lucasligenza/zerolab/actions/workflows/ci.yml/badge.svg)](https://github.com/lucasligenza/zerolab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Learn AI, machine learning, networking, security, systems and DevOps from zero, in your terminal, on a $15 Raspberry Pi.**
Build a language model from scratch, write a web server by hand, crack your own password hashes, mine a
blockchain, train an AI to play a game, and watch every step happen live, next to the real code that does it.

```
███████╗███████╗██████╗  ██████╗   ██╗      █████╗ ██████╗
╚══███╔╝██╔════╝██╔══██╗██╔═══██╗  ██║     ██╔══██╗██╔══██╗
  ███╔╝ █████╗  ██████╔╝██║   ██║  ██║     ███████║██████╔╝
 ███╔╝  ██╔══╝  ██╔══██╗██║   ██║  ██║     ██╔══██║██╔══██╗
███████╗███████╗██║  ██║╚██████╔╝  ███████╗██║  ██║██████╔╝
╚══════╝╚══════╝╚═╝  ╚═╝ ╚═════╝   ╚══════╝╚═╝  ╚═╝╚═════╝
```

- **Ten learning paths, 159 steps.** Each step is a short lesson, live results computed on your machine,
  and the actual source code with the active lines lit up.
- **Experiments, not slides.** Press Enter and it runs: a BPE merge, a TCP handshake, a dictionary attack,
  a thermal stress test, proof-of-work mining, a random forest voting, Q-learning.
- **Pure Python + NumPy.** No GPU, no cloud, no API keys. Made for a Raspberry Pi Zero 2 W (512 MB),
  and runs anywhere with Python 3.9+.
- **Levels, XP, streaks and badges**, a certificate for each path you finish, and a share card for your progress.
- **Add your own lessons.** Drop a Python file into `paths/` ([guide](docs/WRITING_LESSONS.md)).

## The paths

| | Path | What you build and run |
|-|-|-|
| ◉ | **AI from scratch** | A BPE tokenizer, word2vec, hybrid search (BM25 + vectors + rank fusion), a transformer with hand-written backprop (gradient-checked), a live attention "brain view", and a tiny RAG pipeline served to your browser |
| ✺ | **Machine learning** | Every classic model family from scratch, trained live with its decision boundary drawn in your terminal: linear regression and learning rates, logistic regression, k-nearest neighbours, decision trees and forests, a neural network on two spirals, a naive Bayes spam filter you can type into, k-means and the elbow, and overfitting vs regularization |
| ⇅ | **Networking** | Subnet math in binary, ARP, UDP vs TCP timing, TCP framing, throughput, latency, HTTP and DNS by hand (iterative resolution from the root servers, mDNS), TLS certificates, and a multi-user chat server |
| ⚿ | **Cybersecurity** | The avalanche effect, cracking your *own* leaked hashes, salt, scrypt vs SHA-256, breaking Caesar and XOR, Diffie-Hellman, RSA and factoring small keys, auditing and port-scanning your own Pi, SQL injection, XSS and path traversal in a safe local lab, SSH keys and tunnels |
| ▣ | **How computers work** | fork(), virtual memory and page faults, a CPU-cache sweep (watch L1 and L2 appear), threads vs processes and the GIL, thermal throttling under load, SD-card speed, inodes, and how GPUs think (SIMD, FLOPS, bandwidth) |
| ⟳ | **DevOps** | Containers from the inside (namespaces, memory limits, content-addressed image layers), infrastructure as code (plan / apply / idempotency), a load balancer you write yourself running real instances with live traffic: rolling, canary and blue-green deploys with zero errors, p50/p95/p99, SLOs and error budgets, alerts, chaos (kill instances, self-heal) and postmortems |
| ⚙ | **Ship it** | Reimplement Git's content hashing, run a real lint → test → build CI pipeline, GitHub Actions, run the lab as a systemd service, health checks, homelab next steps |
| ⛓ | **Blockchain** | Hash-linked blocks and tamper detection, proof-of-work mining on your Pi, signed transactions and double-spend rejection, Merkle proofs, longest-chain consensus, and a balanced look at where it's useful |
| ◈ | **Game AI** | Build "Catch", play it, then train a Q-learning agent live and watch its Q-values decide every move |
| ⌖ | **Vector databases** | Brute force, k-means IVF (recall vs nprobe), an HNSW graph (recall vs ef), int8 quantization, and how it all maps to Milvus and Elasticsearch |

Plus the **workshop**: the tools behind the AI path (tokenizer, embeddings, search, transformer trainer, brain
view, network lab, and the original character-level model, TinyLM, where this project started), for when you just want to train and explore.

## Quick start

**On a Raspberry Pi** (any model, 32- or 64-bit Raspberry Pi OS):
```bash
git clone https://github.com/lucasligenza/zerolab.git && cd zerolab
bash setup_pi.sh                               # NumPy, tmux, tcpdump, dig, git
tmux new -s lab
python3 lab.py
```

**On any computer** (Windows Terminal, macOS, Linux):
```bash
pip install numpy
python3 lab.py
```

Arrows move, **Enter** opens or runs, **←/→** step through a chapter, **Esc** goes back, **p** shows your profile.
For the best colors use a terminal with true color (Windows Terminal, iTerm2, most Linux terminals). Over tmux,
`TLM_COLORS=256 python3 lab.py` also looks good. Make the window at least 100×30.

Other commands:
```bash
python3 lab.py serve        # just the web server: the brain view in a browser on port 8080
python3 lab.py gradcheck    # verify every hand-written transformer gradient
python3 wire.py http://raspberrypi.local:8080/api/status   # an HTTP request, byte by byte (works on Windows)
python3 chat.py raspberrypi.local                          # join the Networking path's chat server
python3 -m unittest discover -s tests                  # the test suite (CI runs it too)
```

## Hardware notes

Everything is sized for a **Raspberry Pi Zero 2 W**: 4 slow cores, 512 MB of RAM, an SD card, and possibly a
32-bit OS. Most experiments take seconds. Training the transformer is the slow part (1–2 s per step on a
Zero). Run `python lab.py` on a laptop for that and copy `models/` over. A heatsink helps with the thermal
chapter (or makes it less dramatic).

## Safety

The Cybersecurity path only ever targets **your own machine**. Its port scanner refuses any other address,
the "leaked" hashes are generated locally, and the web-hacking lab is an in-memory database. Practising on
systems you don't own or have written permission to test is illegal. The path's first chapter lists legal
places to practise (OverTheWire, picoCTF, TryHackMe, Hack The Box, PortSwigger Academy).

## Project layout

```
lab.py              the app: home hub, workshop tools, profile
tlm/learn.py        the learning engine: paths, chapters, steps, XP, badges
tlm/journey.py      the AI from scratch path
tlm/paths/          the other built-in paths (ml, net, sec, sys, devops, ship, chain, game, vec)
paths/              YOUR lesson files (example_dice.py shows how)
tlm/                the engines: bpe, w2v, search, gpt, server, dns, wire, ui
tinylm.py           the original character-level model
docs/WRITING_LESSONS.md   how to write a path
tests/              unit tests (CI runs them on Python 3.10, 3.11 and 3.13)
models/             everything you train, plus your progress (progress.json)
data/custom/        your own .txt files become new "focuses" (training text)
data/notes/         your .md/.txt notes for the search lessons
```

## Contributing

ZeroLab is built to grow. A whole new learning path is **one Python file**, and it shows up on the home screen
automatically. Good first contributions:

- **A new path or chapter.** Ideas: compilers, databases from scratch, operating-system schedulers, radio/SDR,
  cloud, Linux internals, cryptography deep dives. Start with [docs/WRITING_LESSONS.md](docs/WRITING_LESSONS.md)
  and copy [paths/example_dice.py](paths/example_dice.py).
- **Fix or improve a lesson.** Clearer wording, a better experiment, a typo.
- **Test on your hardware.** Pi 3, Pi 4, Pi 5, Orange Pi, an old laptop: open an issue with what worked.
- **Report a bug** with the [bug template](https://github.com/lucasligenza/zerolab/issues/new/choose).

Read [CONTRIBUTING.md](CONTRIBUTING.md) first. Everyone taking part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Credits

Inspired by Andrej Karpathy's makemore and nanoGPT. Datasets: `names.txt` from makemore, Tiny Shakespeare from
char-rnn, and TinyStories by Ronen Eldan and Yuanzhi Li. Created by [Lucas Ligenza](https://github.com/lucasligenza), with contributions from
[everyone listed here](https://github.com/lucasligenza/zerolab/graphs/contributors). MIT licensed.

---

# Classic TinyLM (`tinylm.py`)

The original character-level model that ZeroLab grew out of. It's also on the home screen as the **Char model** tool.

```bash
python3 tinylm.py                      # menu: pick a focus, then train or play
python3 tinylm.py train  --focus names
python3 tinylm.py continue --focus names
python3 tinylm.py play   --focus names
```

**Focuses** are the text the model learns from: `names`, `shakespeare`, `stories`, or any `.txt` in
`data/custom/`. List-style files (one short item per line, such as band names or commit messages) give the
best results. For prose, aim for 200 KB or more.

| Flag | Effect |
|-|-|
| `--temp 0.5` / `--temp 1.2` | safer / wilder output |
| `--hid 384` | bigger, smarter, about 2× slower |
| `--ctx 24` | more characters of context |
| `--steps 40000` | train longer |

Continuing training only replaces the saved model if the new run beats it. Training from scratch keeps the old
model as `models/<name>.prev.npz`. If `val` loss had flattened out, train a bigger model instead of continuing.
