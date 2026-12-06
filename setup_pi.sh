#!/usr/bin/env bash
# One-time setup for ZeroLab on a Raspberry Pi (Zero 2 W or newer).
set -e
cd "$(dirname "$0")"
echo "Architecture: $(uname -m)   (aarch64 = 64-bit, armv7l = 32-bit; both work)"
free -h | head -2

echo "Installing NumPy, tmux, git, and network tools (tcpdump, dig) ..."
sudo apt-get update -y
sudo apt-get install -y python3-numpy tmux tcpdump dnsutils git

mkdir -p data/custom data/notes models
python3 -c "import numpy; print('NumPy', numpy.__version__, 'OK')"
python3 lab.py gradcheck | tail -3
python3 -m unittest discover -s tests 2>&1 | tail -1
echo
echo "Ready. Start with:  tmux new -s lab   then   python3 lab.py"
