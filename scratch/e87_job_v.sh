set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl
cp dl/e55-rsg/rsg-r16.safetensors runs/restart/
.venv/bin/python e87_box_restart.py train rsg-e87v ranks=16 tokens=480 init=rsg-r16 sub=8000 lr=3e-4 2>&1 | tee logs/train_rsg-e87v.log
.venv/bin/python e87_box_restart.py read rsg-e87v-r16 e84 um umgen cand cand2 shift broad e62_abc e62_chain 2>&1 | tee logs/read_rsg-e87v.log
echo JOB_DONE
