#!/bin/bash
# bash e75_setup.sh <vast instance id> <host> <port>, from the repo root on Tav: box_setup.sh's steps for the E75 box (ssh alias ll-e75 in /tmp/e75_ssh.conf), plus E75's script and data. Installs uv and the venv and downloads the checkpoint in a tmux session named setup (log ~/setup.log).
set -e
ID=$1
printf 'Host ll-e75\n    HostName %s\n    Port %s\n    User root\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15\n' $2 $3 > /tmp/e75_ssh.conf
S="/usr/bin/ssh -F /tmp/e75_ssh.conf"
C="scp -q -F /tmp/e75_ssh.conf"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S ll-e75 "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs ~/looplens/data ~/looplens/logs; touch ~/.no_auto_tmux"
$C ~/.ssh/vast_box_ed25519 ll-e75:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S ll-e75 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
$C pyproject.toml uv.lock box_utils.py e75_box.py ll-e75:looplens/
$C data/e62_chain.jsonl data/arith2.jsonl data/clean.jsonl data/cand.jsonl data/cand2.jsonl data/shift.jsonl data/broad.jsonl data/e66_wrongbridge.jsonl ll-e75:looplens/data/
$S ll-e75 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
