# E98's third box job: the E93 arm, and the control for bal=1 (rs98wbn: rs98wb's recipe without the dplan rows). States of E93's rows (for the stored-state arm on Tav), and a restart reader warm-started from v10's with E98's and E93's rows, every kind sampled equally.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="e98 e98_rhyme"
up() { cp logs/*.log runs/e98/ 2>/dev/null || true; cp runs/restart/*.json runs/restart/rs98*.safetensors runs/restart/*_tokens.json runs/e98/ 2>/dev/null || true; .venv/bin/hf upload eekay/looplens-acts runs/e98 e98/box --repo-type dataset 2>&1 | tail -1; }
.venv/bin/python e98_box.py states e93tr 2>&1 | tee logs/states_e93.log; up
TRAIN=e98rs93 VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98w93b init=rsg-r16 lr=1e-3 bal=1 drop=ctx epochs=1 2>&1 | tee logs/train_rs98w93b.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98w93b-r16 $SETS 2>&1 | tee logs/read_rs98w93b.log; up
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98wbn init=rsg-r16 lr=1e-3 bal=1 drop=ctx,dplan epochs=1 2>&1 | tee logs/train_rs98wbn.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98wbn-r16 $SETS 2>&1 | tee logs/read_rs98wbn.log; up
echo JOB3_DONE
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
