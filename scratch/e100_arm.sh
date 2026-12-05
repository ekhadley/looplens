# bash scratch/e100_arm.sh <instance id>: set the E100 box up (e84_setup.sh, alias ll-e100), copy E100's files and the baseline readers, and start the generation on both GPUs in tmux
# once the checkpoint is there (logs/gen_0.log, logs/gen_1.log on the box).
set -e
ID=$1; A=e100
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e100_box_restart.py ll-$A:looplens/
gzip -kf data/e100_gen.jsonl
$C data/e100_gen.jsonl.gz ll-$A:looplens/data/
$C runs/e87/rsg-e87v-r16.safetensors runs/e87/rsg-e87p2-r16.safetensors runs/e96/box/box_b/e96-w-r16.safetensors runs/e96/box/box_a/e96-c0m2-r16.safetensors ll-$A:looplens/runs/restart/
$S "cd ~/looplens/data && gunzip -f e100_gen.jsonl.gz; cd ~/looplens && tmux new -d -s gen 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; .venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl; cp dl/e55-rsg/rsg-r16.safetensors runs/restart/; (CUDA_VISIBLE_DEVICES=1 SHARD=1/2 .venv/bin/python e100_box_restart.py gen > logs/gen_1.log 2>&1 &); CUDA_VISIBLE_DEVICES=0 SHARD=0/2 .venv/bin/python e100_box_restart.py gen 2>&1 | tee logs/gen_0.log'"
echo ARM_STARTED
