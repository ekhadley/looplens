# E100 box, GPU 1: stop the F-next arm after its 3rd epoch (each epoch's kept weights are saved), read it, and on GPU 0 train the FW arm once data/e100_fw_tr.jsonl is pushed.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
P=".venv/bin/python e100_box_restart.py"
until grep -q "^epoch 3:" logs/train_f-next.log; do sleep 10; done
sleep 5
tmux kill-session -t t1 || true
for pid in $(pgrep -f "train f-next "); do kill $pid; done
sleep 10
export VISITS=26,29,37,38,39,40
$P read f-next-r16 e93tr e96_eval e98 2>&1 | tee logs/read_f-next.log
touch runs/restart/f-next_read1
$P read f-next-r16 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_f-next2.log
touch runs/restart/f-next_read2
