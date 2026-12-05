#!/bin/bash
# bash e59_setup.sh <vast instance id>, from the repo root on Tav: box_setup.sh's steps for the E59 box, with the ssh alias ll-e59 kept in /tmp/e59_ssh.conf (not ~/.ssh/config),
# plus E59's script and data. Installs uv and the venv and downloads the checkpoint in a tmux session named setup (log ~/setup.log).
set -e
ID=$1
S="/usr/bin/ssh -F /tmp/e59_ssh.conf"
C="scp -q -F /tmp/e59_ssh.conf"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S ll-e59 "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs ~/looplens/data; touch ~/.no_auto_tmux"
$C ~/.ssh/vast_box_ed25519 ll-e59:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S ll-e59 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
$C pyproject.toml uv.lock box_utils.py e59_box.py ll-e59:looplens/
$C data/e22_hop.jsonl data/arith2.jsonl data/broad.jsonl data/cand.jsonl data/cand2.jsonl ll-e59:looplens/data/
$S ll-e59 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
