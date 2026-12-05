#!/bin/bash
# bash e74_setup.sh <vast instance id> <host> <port>, from the repo root on Tav: box_setup.sh's steps for the E74 box, with the ssh alias ll-e74 kept in /tmp/e74_ssh.conf (not ~/.ssh/config),
# plus E74's script and inputs. Installs uv and the venv and downloads the checkpoint in a tmux session named setup (log ~/setup.log).
set -e
ID=$1
printf 'Host ll-e74\n    HostName %s\n    Port %s\n    User root\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n    ConnectTimeout 15\n' $2 $3 > /tmp/e74_ssh.conf
S="/usr/bin/ssh -F /tmp/e74_ssh.conf"
C="scp -q -F /tmp/e74_ssh.conf"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S ll-e74 "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs/e74 ~/looplens/logs; touch ~/.no_auto_tmux"
$C ~/.ssh/vast_box_ed25519 ll-e74:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S ll-e74 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
$C pyproject.toml uv.lock box_utils.py e74_box.py ll-e74:looplens/
$C runs/e74/whiten.safetensors runs/e74/check.safetensors ll-e74:looplens/runs/e74/
$S ll-e74 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
