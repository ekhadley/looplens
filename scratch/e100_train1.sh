# E100 box, GPU 1: the F-next arm (tokens=240; 480 ran out of memory with 6 copies) and its reads.
set -e -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
P=".venv/bin/python e100_box_restart.py"
until [ -f runs/restart/e98_e96-w-r16_c0_tokens.json ]; do sleep 5; done; tmux kill-session -t g1 || true
export TARGETS=data/e100_targets.json VISITS=26,29,37,38,39,40
TRAIN=data/e100_tr_next.jsonl $P train f-next chunk=$(cat data/e100_chunk) epochs=$(cat data/e100_epochs) tokens=240 2>&1 | tee logs/train_f-next.log
$P read f-next-r16 e93tr e96_eval e98 2>&1 | tee logs/read_f-next.log
touch runs/restart/f-next_read1
$P read f-next-r16 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_f-next2.log
echo GPU1_DONE
