#!/bin/bash
# On an E26 box, from ~/looplens: tmux new -d -s run "bash box_s2.sh plain" (or swap, read, a2). Trains restart readers at visits 37-41 with box_restart.py (plain: mingly's construction;
# swap: half the batches on a donor's state, target the donor's bridge), reads local two-hop with them and runs the swap test. The plain box also runs the no-edit control and the
# downstream swap for the v2 general lens. Uploads runs/restart to the private Hub repo eekay/looplens-sup under restart-e26/, then destroys the instance.
# A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/restart/logs
if [ "$1" = read ]; then  # E28: rs-plain (runs/restart/rs-plain.safetensors, copied from restart-e26) on the test and regression sets, uploaded under restart-e28/
    .venv/bin/python box_restart.py read rs-plain clean broad cand arith2 arith2b 2>&1 | tee runs/restart/logs/read_rs-plain.log
    .venv/bin/hf upload eekay/looplens-sup runs/restart restart-e28 --private --include "*_rs-plain_tokens.json" --include "logs/read_*"
    curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
    exit 0
fi
if [ "$1" = a2 ]; then  # E29: rs-a2, restart readers for the first step of two-step arithmetic, read on every test set and swap-tested on arith2s and arith2t, uploaded under restart-e29/
    .venv/bin/python box_restart.py train rs-a2 data=a2 epochs=2 2>&1 | tee runs/restart/logs/train_rs-a2.log
    .venv/bin/python box_restart.py read rs-a2 arith2s arith2t arith2 arith2b clean broad cand 2>&1 | tee runs/restart/logs/read_rs-a2.log
    .venv/bin/hf upload eekay/looplens-sup runs/restart restart-e29 --private
    .venv/bin/python box_restart.py eval rs-a2 arith2s arith2t 2>&1 | tee runs/restart/logs/eval_rs-a2.log
    .venv/bin/python box_restart.py eval model arith2s arith2t 2>&1 | tee runs/restart/logs/eval_model_a2.log
    .venv/bin/hf upload eekay/looplens-sup runs/restart restart-e29 --private
    curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
    exit 0
fi
if [ "$1" = plain ]; then
    .venv/bin/python box_restart.py train rs-plain swap=0 2>&1 | tee runs/restart/logs/train_rs-plain.log
    .venv/bin/python box_restart.py eval rs-plain 2>&1 | tee runs/restart/logs/eval_rs-plain.log
    .venv/bin/python box_restart.py eval model 2>&1 | tee runs/restart/logs/eval_model.log
    .venv/bin/python box_restart.py downstream 2>&1 | tee runs/restart/logs/downstream.log
else
    .venv/bin/python box_restart.py train rs-swap swap=1 2>&1 | tee runs/restart/logs/train_rs-swap.log
    .venv/bin/python box_restart.py eval rs-swap 2>&1 | tee runs/restart/logs/eval_rs-swap.log
fi
.venv/bin/hf upload eekay/looplens-sup runs/restart restart-e26 --private
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
