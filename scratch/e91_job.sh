# E91's box job, run in ~/looplens on the box: train every arm, the swap test, readouts on the eval sets, upload to eekay/looplens-acts under e91/box, destroy the instance.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python e91_box.py train e91 2>&1 | tee logs/train_e91.log
R=e91-jump,e91-jump22,e91-jumps,e91-jump22s,e91-coda,e91-codas,jump0,jump220,model
.venv/bin/python e91_box.py swap $R e62_abc shift cand 2>&1 | tee logs/swap_e91.log
.venv/bin/hf upload eekay/looplens-acts runs/e91 e91/box --repo-type dataset 2>&1 | tail -1
.venv/bin/python e91_box.py read $R e84 um umgen cand cand2 shift broad e62_abc e62_chain e92 2>&1 | tee logs/read_e91.log
cp logs/*.log runs/e91/
.venv/bin/hf upload eekay/looplens-acts runs/e91 e91/box --repo-type dataset 2>&1 | tail -1
echo JOB_DONE
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
