#!/bin/bash
# On the E62 box, from ~/looplens: tmux new -d -s run "bash e62_box.sh 2>&1 | tee logs/run.log". Stage 2 of E62: states of the training rows and the test sets, the general
# lens retrained with the chain rows (gen-e62) and read beside the lens as it is (gen2-L-a1), then the restart reader retrained with them (rsg-e62-r16) and read beside
# rsg-r16, and the swap test on the chains. A step that fails stops the script. The box is destroyed from Tav once the token files are copied.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python box_sup.py states e62tr 16 2>&1 | tee logs/states_e62tr.log
(.venv/bin/python e62_box_sup.py train gen-e62 base=logit sets=train,aritht,aritht2,v2a,v2b,v2c,v2h,e62tr sel=v2a,v2b,v2c,v2h,e62tr pos=content anchor=1.0 > logs/train_gen.log 2>&1; echo GEN_TRAINED >> logs/train_gen.log) &
for s in e62_chain e62_abc shift; do .venv/bin/python box_sup.py states $s 16 2>&1 | tee logs/states_$s.log; done
wait
grep -q GEN_TRAINED logs/train_gen.log && test -f runs/sup/gen-e62.safetensors
.venv/bin/python e62_box_sup.py read gen2-L-a1,gen-e62,logit e62_chain e62_abc broad shift 2>&1 | tee logs/read_gen.log
echo GEN_DONE
.venv/bin/python e62_box_restart.py train rsg-e62 ranks=16 tokens=480 2>&1 | tee logs/train_rsg.log
.venv/bin/python e62_box_restart.py read rsg-r16,rsg-e62-r16,model e62_chain e62_abc broad shift 2>&1 | tee logs/read_rsg.log
.venv/bin/python e62_box_restart.py swap rsg-r16,rsg-e62-r16 e62_chain 2>&1 | tee logs/swap_rsg.log
echo E62_BOX_DONE
