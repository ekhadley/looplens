# E98's box job after the gate, run in ~/looplens on the box: states, baseline readouts, the restart arms, readouts, uploads to eekay/looplens-acts under e98/box.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="e98 e98_rhyme"
up() { cp logs/*.log runs/e98/ 2>/dev/null || true; cp runs/restart/*.json runs/restart/rs98*.safetensors runs/e98/ 2>/dev/null || true; .venv/bin/hf upload eekay/looplens-acts runs/e98 e98/box --repo-type dataset 2>&1 | tail -1; }
ST="e98 e98_rhyme"; [ -f data/e93tr.jsonl ] && ST="$ST e93tr"
.venv/bin/python e98_box.py states $ST 2>&1 | tee logs/states.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rsg-r16,rsg-e87v-r16,model $SETS 2>&1 | tee logs/read_base.log
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py read rsg-e87p2-r16 $SETS 2>&1 | tee logs/read_base_p2.log
cp runs/restart/*_tokens.json runs/e98/; up
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98w init=rsg-r16 lr=3e-4 sub=6000 drop=ctx epochs=2 2>&1 | tee logs/train_rs98w.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98w-r16 $SETS 2>&1 | tee logs/read_rs98w.log
cp runs/restart/*_tokens.json runs/e98/; up
if [ -f data/e98rs93_tr.jsonl ]; then
  TRAIN=e98rs93 VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98w93 init=rsg-r16 lr=3e-4 sub=6000 drop=ctx epochs=2 2>&1 | tee logs/train_rs98w93.log
  VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98w93-r16 $SETS 2>&1 | tee logs/read_rs98w93.log
  cp runs/restart/*_tokens.json runs/e98/; up
fi
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py train rs98p2w init=rsg-e87p2-r16 lr=3e-4 sub=6000 drop=ctx epochs=2 tokens=480 2>&1 | tee logs/train_rs98p2w.log
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py read rs98p2w-r16 $SETS 2>&1 | tee logs/read_rs98p2w.log
cp runs/restart/*_tokens.json runs/e98/; up
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98s lr=1e-3 sub=12000 drop=ctx epochs=3 2>&1 | tee logs/train_rs98s.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98s-r16 $SETS 2>&1 | tee logs/read_rs98s.log
cp runs/restart/*_tokens.json runs/e98/; up
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py train rs98p2 lr=1e-3 sub=12000 drop=ctx epochs=3 tokens=480 2>&1 | tee logs/train_rs98p2.log
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py read rs98p2-r16 $SETS 2>&1 | tee logs/read_rs98p2.log
cp runs/restart/*_tokens.json runs/e98/; up
echo JOB_DONE
