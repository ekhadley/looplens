set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs runs/e95
.venv/bin/python e95_box.py samples 2>&1 | tee logs/samples.log
.venv/bin/python e95_box.py couplets 2>&1 | tee logs/couplets.log
.venv/bin/python e95_box.py states 2>&1 | tee logs/states.log
.venv/bin/python e95_box.py train 2>&1 | tee logs/train.log
echo JOB_DONE
