# E100 box, GPU 1: after the generation, baseline readers on E93's rows; once data/e100_ready is pushed, the F-NEXT arm and its reads. Waits for files, never destroys the box.
set -e -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
P=".venv/bin/python e100_box_restart.py"
until [ -f runs/restart/e100_conts_1.json ]; do sleep 10; done
VISITS=26,27,28,29 $P read rsg-e87p2-r16 e93tr 2>&1 | tee logs/read_base_rsp.log
VISITS=26,27,28,29,37,38,39,40 $P read e96-c0m2-r16 e93tr e98 2>&1 | tee logs/read_base_c0m2.log
VISITS=37,38,39,40,41 $P read e96-w-r16 e93tr e98 2>&1 | tee logs/read_base_w.log
until [ -f data/e100_ready ]; do sleep 10; done
export TARGETS=data/e100_targets.json VISITS=26,29,37,38,39,40
TRAIN=data/e100_tr_next.jsonl $P train f-next chunk=$(cat data/e100_chunk) epochs=$(cat data/e100_epochs) tokens=480 2>&1 | tee logs/train_f-next.log
$P read f-next-r16 e93tr e96_eval e98 2>&1 | tee logs/read_f-next.log
touch runs/restart/f-next_read1
$P read f-next-r16 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_f-next2.log
echo GPU1_DONE
