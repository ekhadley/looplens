set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VISITS=26,27,28,29
.venv/bin/python e87_box_restart.py train rsg-e87pn ranks=16 tokens=480 drop=ctx 2>&1 | tee logs/train_rsg-e87pn.log
.venv/bin/python e87_box_restart.py read rsg-e87pn-r16 e84 um umgen cand cand2 shift broad e62_abc e62_chain 2>&1 | tee logs/read_rsg-e87pn.log
cp logs/*.log runs/restart/
.venv/bin/hf upload eekay/looplens-acts runs/restart e87/box_pn --repo-type dataset 2>&1 | tail -1
echo JOB_DONE
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
