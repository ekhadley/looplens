# E100 box, GPU 1: the FW-p2 arm (warm start from v11m's pass-2 reader rsg-e87p2-r16 at 26-29, same rows as FW) once F-next's reads are done, and its reads.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
P=".venv/bin/python e100_box_restart.py"
until [ -f runs/restart/f-next_read2 ]; do sleep 10; done
export VISITS=26,27,28,29
TRAIN=data/e100_fw_tr.jsonl TARGETS=data/e100_fw_targets.json $P train fwp init=rsg-e87p2-r16 lr=3e-4 chunk=3000 epochs=2 tokens=240 2>&1 | tee logs/train_fwp.log
$P read fwp-r16 e93tr e96_eval e98 e96s_e84 e96s_abc e96s_chain e96s_shift e96s_e92 e96s_cand2 2>&1 | tee logs/read_fwp.log
touch runs/restart/fwp_read
