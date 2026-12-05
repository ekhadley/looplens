#!/bin/bash
# bash e77_setup.sh <vast instance id>, from the repo root on Tav: box_setup.sh's steps for the E77 box, with the ssh alias ll-e77 kept in /tmp/e77_ssh.conf (not ~/.ssh/config).
# Puts e77_box.py, e77_run.sh and runs/e77/whiten.safetensors on the box, installs uv and the venv and downloads the checkpoint in a tmux session named setup (log ~/setup.log).
set -e
ID=$1
vastai show instance $ID --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); print(f'Host ll-e77\n    HostName {i[\"public_ipaddr\"].strip()}\n    Port {i[\"ports\"][\"22/tcp\"][0][\"HostPort\"]}\n    User root\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15')" > /tmp/e77_ssh.conf
S="/usr/bin/ssh -F /tmp/e77_ssh.conf"
C="scp -q -F /tmp/e77_ssh.conf"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S ll-e77 "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs/e77; touch ~/.no_auto_tmux"
$C ~/.ssh/vast_box_ed25519 ll-e77:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S ll-e77 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
$C pyproject.toml uv.lock box_utils.py e77_box.py e77_run.sh ll-e77:looplens/
$C runs/e77/whiten.safetensors ll-e77:looplens/runs/e77/
$S ll-e77 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
