# E96 box B: the cut-2 couplet reader (26-29, 37-40), the pass-1 couplet reader (14-17, batch 8) and the warm-start arm (v10's reader rsg-r16 at 37-41, trained on E62's rows, ctx dropped, plus the couplet rows).
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
finish() { cp logs/*.log runs/restart/ || true; .venv/bin/hf upload eekay/looplens-acts runs/restart e96/box_b --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
.venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl
cp dl/e55-rsg/rsg-r16.safetensors runs/restart/
CUT=2 VISITS=26,27,28,29,37,38,39,40 .venv/bin/python e96_box_restart.py train e96-c2 tokens=240 epochs=8 2>&1 | tee logs/train_e96-c2.log
CUT=2 VISITS=26,27,28,29,37,38,39,40 .venv/bin/python e96_box_restart.py read e96-c2-r16 e96_eval 2>&1 | tee logs/read_e96-c2.log
VISITS=14,15,16,17 .venv/bin/python e96_box_restart.py train e96-p1 batch=8 tokens=160 epochs=8 2>&1 | tee logs/train_e96-p1.log
VISITS=14,15,16,17 .venv/bin/python e96_box_restart.py read e96-p1-r16 e96_eval 2>&1 | tee logs/read_e96-p1.log
export VISITS=37,38,39,40,41
TRAIN=data/e96_warm_tr.jsonl .venv/bin/python e96_box_restart.py train e96-w init=rsg-r16 drop=ctx sub=6000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-w.log
.venv/bin/python e96_box_restart.py read e96-w-r16 e96_eval 2>&1 | tee logs/read_e96-w.log
echo JOB_DONE
