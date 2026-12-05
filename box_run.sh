#!/bin/bash
# On the box, from ~/looplens: tmux new -d -s run "bash box_run.sh". Fits the J-lens, harvests the forward-only cache, uploads the logs,
# then destroys the instance through the Vast API. A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
.venv/bin/python fit_jlens.py fit 2>&1 | tee -a runs/fit.log
.venv/bin/python harvest_acts.py 2>&1 | tee -a runs/harvest.log
.venv/bin/hf upload eekay/looplens-jlens runs/fit.log jlens-final-fw160/fit.log
.venv/bin/hf upload eekay/looplens-acts runs/harvest.log cache/harvest.log --repo-type dataset
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
