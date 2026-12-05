# E96 follow-up, box C, arm A: warm-started rsn (from rsg-e87v, 37-41) and rsp (from rsg-e87p2, 26-29) with the couplet rows added to E87's rows; then reads of e96-w, e96-wn, e96-wp on v11m's sets.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
finish() { cp logs/*.log runs/restart/ || true; rm -f runs/restart/rsg-*.safetensors; .venv/bin/hf upload eekay/looplens-acts runs/restart e96/box_c --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
P="python e96_box_restart.py"
TRAIN=data/e96_warm_tr.jsonl VISITS=37,38,39,40,41 .venv/bin/$P train e96-wn init=rsg-e87v-r16 focus=ctx,poem sub=8000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-wn.log
TRAIN=data/e96_warm_tr.jsonl VISITS=26,27,28,29 .venv/bin/$P train e96-wp init=rsg-e87p2-r16 focus=ctx,poem sub=8000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-wp.log
SETS=$(ls data/e96s_*.jsonl data/e98.jsonl 2>/dev/null | xargs -n1 basename | sed 's/\.jsonl$//' | tr '\n' ' ')
echo "sets $SETS"
VISITS=37,38,39,40,41 .venv/bin/$P read e96-w-r16,e96-wn-r16 $SETS 2>&1 | tee logs/read_w_wn.log
VISITS=26,27,28,29 .venv/bin/$P read e96-wp-r16 $SETS 2>&1 | tee logs/read_wp.log
if [ -f data/e98.jsonl ]; then VISITS=26,27,28,29,37,38,39,40 .venv/bin/$P read e96-c0-r16 e98 2>&1 | tee logs/read_c0_e98.log; fi
echo JOB_DONE
