#!/bin/bash
# On the box, from ~/looplens: tmux new -d -s run "bash e77_run.sh <hours> <rows>". Trains the AR, writes the token dictionary, uploads both to the private Hub repos,
# then destroys the instance through the Vast API. A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python e77_box.py train $1 $2 2>&1 | tee -a runs/e77/train.log
.venv/bin/python e77_box.py dict 2>&1 | tee -a runs/e77/dict.log
.venv/bin/hf upload eekay/looplens-sup runs/e77 ar-lora-e77 --include ar.safetensors --include log.jsonl --include train.log --include dict.log
.venv/bin/hf upload eekay/looplens-acts runs/e77/dict_lora.safetensors e77/dict_lora.safetensors --repo-type dataset
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
