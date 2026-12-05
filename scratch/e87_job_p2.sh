set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VISITS=26,27,28,29
.venv/bin/python e87_box_restart.py train rsg-e87p2 ranks=16 tokens=480 2>&1 | tee logs/train_rsg-e87p2.log
.venv/bin/python e87_box_restart.py read rsg-e87p2-r16 e84 um umgen cand cand2 shift broad e62_abc e62_chain 2>&1 | tee logs/read_rsg-e87p2.log
echo JOB_DONE
