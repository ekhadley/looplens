# E96 box A: from-scratch couplet readers at pass 2 and pass 3 (26-29, 37-40) at cuts 0 and 1; the commit >= 2 arm at cut 0; v10's reader and the unedited model at cuts 0, 1, 2.
# Uploads runs/restart and the logs to eekay/looplens-acts e96/box_a and destroys the instance on exit, whether the job finished or failed.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
finish() { cp logs/*.log runs/restart/ || true; .venv/bin/hf upload eekay/looplens-acts runs/restart e96/box_a --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
.venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl
cp dl/e55-rsg/rsg-r16.safetensors runs/restart/
export VISITS=26,27,28,29,37,38,39,40
CUT=0 .venv/bin/python e96_box_restart.py train e96-c0 tokens=240 epochs=8 2>&1 | tee logs/train_e96-c0.log
CUT=0 .venv/bin/python e96_box_restart.py read e96-c0-r16 e96_eval 2>&1 | tee logs/read_e96-c0.log
CUT=1 .venv/bin/python e96_box_restart.py train e96-c1 tokens=240 epochs=8 2>&1 | tee logs/train_e96-c1.log
CUT=1 .venv/bin/python e96_box_restart.py read e96-c1-r16 e96_eval 2>&1 | tee logs/read_e96-c1.log
CUT=0 .venv/bin/python e96_box_restart.py train e96-c0m2 tokens=240 epochs=8 mincommit=2 2>&1 | tee logs/train_e96-c0m2.log
CUT=0 .venv/bin/python e96_box_restart.py read e96-c0m2-r16 e96_eval 2>&1 | tee logs/read_e96-c0m2.log
export VISITS=37,38,39,40,41
for c in 0 1 2; do CUT=$c .venv/bin/python e96_box_restart.py read rsg-r16,model e96_eval 2>&1 | tee logs/read_v10_c$c.log; done
echo JOB_DONE
