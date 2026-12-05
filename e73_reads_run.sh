#!/bin/bash
# On the box, from ~/looplens: tmux new -d -s run "bash e73_reads_run.sh". Runs e73_reads.py's stages, uploads each result to eekay/looplens-acts under runs/e73/, then destroys the instance 40 minutes later
# (time to check the results from Tav; kill the tmux session to keep the box). A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
for s in sites gram grid; do
    .venv/bin/python e73_reads.py $s 2>&1 | tee -a runs/e73/reads.log
    .venv/bin/hf upload eekay/looplens-acts runs/e73 runs/e73 --repo-type dataset
done
echo READS_DONE | tee -a runs/e73/reads.log
sleep 2400
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
