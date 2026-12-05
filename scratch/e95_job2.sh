set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f runs/e95/tops/o* runs/e95/logs/* runs/e95/lenses/*
.venv/bin/python e95_box.py train ".*" epochs=15 lr=3e-3 2>&1 | tee logs/train2.log
echo JOB_DONE
