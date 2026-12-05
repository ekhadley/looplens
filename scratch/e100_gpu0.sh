# E100 box, GPU 0: after the generation, baseline readers on E93's rows; once data/e100_ready is pushed, the F-END arm and its reads. Waits for files, never destroys the box.
set -e -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
P=".venv/bin/python e100_box_restart.py"
until [ -f runs/restart/e100_conts_0.json ]; do sleep 10; done
VISITS=37,38,39,40 $P read rsg-r16,model e93tr 2>&1 | tee logs/read_base_rsg.log
VISITS=37,38,39,40,41 $P read rsg-e87v-r16 e93tr 2>&1 | tee logs/read_base_rsn.log
until [ -f data/e100_ready ]; do sleep 10; done
export TARGETS=data/e100_targets.json VISITS=26,29,37,38,39,40
TRAIN=data/e100_tr_end.jsonl $P train f-end chunk=$(cat data/e100_chunk) epochs=$(cat data/e100_epochs) tokens=480 2>&1 | tee logs/train_f-end.log
$P read f-end-r16 e93tr e96_eval e98 2>&1 | tee logs/read_f-end.log
touch runs/restart/f-end_read1
$P read f-end-r16 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_f-end2.log
echo GPU0_DONE
