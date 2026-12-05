# E100 box, GPU 0: the FW arm (warm start from v10's reader rsg-r16, its visits 37-41) on data/e100_fw_tr.jsonl, and its reads.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
P=".venv/bin/python e100_box_restart.py"
export VISITS=37,38,39,40,41
TRAIN=data/e100_fw_tr.jsonl TARGETS=data/e100_fw_targets.json $P train fw init=rsg-r16 lr=3e-4 chunk=3000 epochs=2 tokens=240 2>&1 | tee logs/train_fw.log
$P read fw-r16 e93tr e96_eval e98 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_fw.log
touch runs/restart/fw_read
