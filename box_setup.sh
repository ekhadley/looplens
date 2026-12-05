#!/bin/bash
# bash box_setup.sh <ssh alias> <vast instance id>, from the repo root on Tav: sets a new Vast box up for fit_jlens.py and harvest_acts.py.
# Puts on the box: the personal Vast key and the instance id (box_run.sh destroys the instance with them), the github key uv needs for mechtools,
# HF_TOKEN in ~/looplens/.env, the scripts, and runs/ndif_check.pt. Then installs uv and the venv and downloads the checkpoint in a tmux session named setup (log in ~/setup.log).
set -e
H=$1
ID=$2
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
HF=$(grep '^HF_TOKEN=' ~/.env | cut -d= -f2- | tr -d "\"'")
printf %s "$KEY" | $S $H "cat > /root/.vast_key; chmod 600 /root/.vast_key; echo $ID > /root/.vast_id; mkdir -p ~/.ssh ~/looplens/runs; touch ~/.no_auto_tmux"
scp -q -o LogLevel=ERROR ~/.ssh/vast_box_ed25519 $H:.ssh/id_ed25519
printf 'HF_TOKEN="%s"\n' "$HF" | $S $H 'cat > ~/looplens/.env; chmod 600 ~/.ssh/id_ed25519 ~/looplens/.env; ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null'
scp -q -o LogLevel=ERROR pyproject.toml uv.lock box_utils.py fit_jlens.py harvest_acts.py box_run.sh $H:looplens/
scp -q -o LogLevel=ERROR runs/ndif_check.pt $H:looplens/runs/
$S $H 'tmux new -d -s setup "cd ~/looplens && (curl -LsSf https://astral.sh/uv/install.sh | sh; UV_HTTP_TIMEOUT=900 ~/.local/bin/uv sync --python 3.13 && set -a && . ./.env && set +a && .venv/bin/hf download thinkingmachines/Inkling-2-Mini && echo BOX_SETUP_DONE) 2>&1 | tee ~/setup.log"; tmux ls'
