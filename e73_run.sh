#!/bin/bash
# On the box, from ~/looplens: tmux new -d -s run "bash e73_run.sh <e73_fit.py arguments>". Fits, uploads the log, then destroys the instance through the Vast API. A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
.venv/bin/python e73_fit.py fit "$@" 2>&1 | tee runs/fit.log
.venv/bin/hf upload eekay/looplens-jlens runs/fit.log "$(ls -d runs/e73/* | head -1 | sed 's|^runs/||')/fit.log"
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
