# E96 follow-up, box D: v11m's own readers (rsg-r16, rsg-e87v at 37-41, rsg-e87p2 at 26-29) read on v11m's sets, to measure the substitution error; then arm B (the three readers
# warm-started with the couplet rows and E93's planned-word rows) once data/e96b_ready is pushed (waits at most 90 minutes), and its reads.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
finish() { cp logs/*.log runs/restart/ || true; rm -f runs/restart/rsg-*.safetensors; .venv/bin/hf upload eekay/looplens-acts runs/restart e96/box_d --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
P="python e96_box_restart.py"
.venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl
cp dl/e55-rsg/rsg-r16.safetensors runs/restart/
SETS=$(ls data/e96s_*.jsonl | xargs -n1 basename | sed 's/\.jsonl$//' | grep -v e93sel | tr '\n' ' ')
VISITS=37,38,39,40,41 .venv/bin/$P read rsg-r16,rsg-e87v-r16 $SETS 2>&1 | tee logs/read_base37.log
VISITS=26,27,28,29 .venv/bin/$P read rsg-e87p2-r16 $SETS 2>&1 | tee logs/read_base26.log
for i in $(seq 1 180); do [ -f data/e96b_ready ] && break; sleep 30; done
[ -f data/e96b_ready ]
export TRAIN=data/e96b_tr.jsonl TARGETS=data/e96b_targets.json
VISITS=37,38,39,40,41 .venv/bin/$P train e96-bw init=rsg-r16 drop=ctx focus=poem,plan sub=6000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-bw.log
VISITS=37,38,39,40,41 .venv/bin/$P train e96-bn init=rsg-e87v-r16 focus=ctx,poem,plan sub=8000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-bn.log
VISITS=26,27,28,29 .venv/bin/$P train e96-bp init=rsg-e87p2-r16 focus=ctx,poem,plan sub=8000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_e96-bp.log
SETS=$(ls data/e96s_*.jsonl data/e98.jsonl 2>/dev/null | xargs -n1 basename | sed 's/\.jsonl$//' | tr '\n' ' ')
echo "sets $SETS"
VISITS=37,38,39,40,41 .venv/bin/$P read e96-bw-r16,e96-bn-r16 $SETS 2>&1 | tee logs/read_bw_bn.log
VISITS=26,27,28,29 .venv/bin/$P read e96-bp-r16 $SETS 2>&1 | tee logs/read_bp.log
if [ -f data/e96s_e93sel.jsonl ]; then VISITS=37,38,39,40,41 .venv/bin/$P read rsg-r16,rsg-e87v-r16,e96-w-r16 e96s_e93sel 2>&1 | tee logs/read_base37_e93.log; VISITS=26,27,28,29 .venv/bin/$P read rsg-e87p2-r16 e96s_e93sel 2>&1 | tee logs/read_base26_e93.log; fi
echo JOB_DONE
