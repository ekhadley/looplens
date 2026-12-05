#!/bin/bash
# On an E24 box, from ~/looplens: tmux new -d -s run "bash box_e24.sh gen" (or arith). Harvests the states of box_e24.py, trains the sup lens on them with box_sup.py train
# (the recipe of sup-logit-tr21522-r256oa for gen, of sup-logit-a2tr86796-r256o for arith), uploads states and lens to the private Hub repos, then destroys the instance.
# A step that fails stops the script and leaves the box up.
set -e -o pipefail
set -a; . ./.env; set +a
mkdir -p runs/e24/logs
if [ "$1" = gen ]; then
    .venv/bin/python box_e24.py clean:all arith2:all arith2b:all train aritht aritht2 v2a v2b v2c v2h anchor 2>&1 | tee runs/e24/logs/states_gen.log
    (cd runs/e24/train && ../../../.venv/bin/python ../../../box_sup.py train e24-gen base=logit epochs=12 sets=train,aritht,aritht2,v2a,v2b,v2c,v2h sel=v2a,v2b,v2c,v2h pos=content anchor=1.0) 2>&1 | tee runs/e24/logs/train_gen.log
else
    .venv/bin/python box_e24.py arith2tr arith2tr2 2>&1 | tee runs/e24/logs/states_arith.log
    (cd runs/e24/train && ../../../.venv/bin/python ../../../box_sup.py train e24-a2 base=logit epochs=6 sets=arith2tr,arith2tr2 sel=arith2tr,arith2tr2 pos=content anchor=0 a2n=0) 2>&1 | tee runs/e24/logs/train_arith.log
fi
.venv/bin/hf upload eekay/looplens-acts runs/e24 e24 --repo-type dataset --private --include "*_sites.safetensors" --include "logs/*"
.venv/bin/hf upload eekay/looplens-sup runs/e24/train/runs/sup e24 --private --include "e24-*"
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
