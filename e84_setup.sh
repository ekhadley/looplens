#!/bin/bash
# bash e84_setup.sh <vast instance id> [name, default e84], from the repo root on Tav: box_setup.sh's steps for an E84 box, with the ssh alias ll-<name> kept in /tmp/<name>_ssh.conf (not ~/.ssh/config).
# Installs uv and the venv and downloads the checkpoint in a tmux session named setup (log ~/setup.log). e84_box.py and its inputs are copied when they are ready.
set -e
ID=$1
A=${2:-e84}
~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); print(f'Host ll-$A\n    HostName {i[\"public_ipaddr\"].strip()}\n    Port {i[\"ports\"][\"22/tcp\"][0][\"HostPort\"]}\n    User root\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15')" > /tmp/${A}_ssh.conf
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf"
C="scp -q -F /tmp/${A}_ssh.conf"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S ll-$A "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs/e84 ~/looplens/data/e84/raw; touch ~/.no_auto_tmux"
$C ~/.ssh/vast_box_ed25519 ll-$A:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S ll-$A 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
$C pyproject.toml uv.lock box_utils.py ll-$A:looplens/
$S ll-$A 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
