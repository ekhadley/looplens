# E100 box, GPU 0: stop the F-end arm after its 3rd epoch (each epoch's kept weights are saved), read it, and on GPU 0 train the FW arm once data/e100_fw_tr.jsonl is pushed.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
P=".venv/bin/python e100_box_restart.py"
until grep -q "^epoch 3:" logs/train_f-end.log; do sleep 10; done
sleep 5
tmux kill-session -t t0 || true
for pid in $(pgrep -f "train f-end "); do kill $pid; done
sleep 10
export VISITS=26,29,37,38,39,40
$P read f-end-r16 e93tr e96_eval e98 2>&1 | tee logs/read_f-end.log
touch runs/restart/f-end_read1
$P read f-end-r16 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_f-end2.log
touch runs/restart/f-end_read2
until [ -f data/e100_fw_ready ]; do sleep 10; done
export VISITS=37,38,39,40
TRAIN=data/e100_fw_tr.jsonl TARGETS=data/e100_fw_targets.json $P train fw init=rsg-r16 lr=3e-4 chunk=3000 epochs=2 tokens=240 2>&1 | tee logs/train_fw.log
$P read fw-r16 e93tr e96_eval e98 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_fw.log
touch runs/restart/fw_read
