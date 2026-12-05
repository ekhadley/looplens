# E98's second box job: restart arms with every kind sampled equally (bal=1), so the dplan rows weigh as much as any older kind; reads and uploads as job.sh.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="e98 e98_rhyme"
up() { cp logs/*.log runs/e98/ 2>/dev/null || true; cp runs/restart/*.json runs/restart/rs98*.safetensors runs/restart/*_tokens.json runs/e98/ 2>/dev/null || true; .venv/bin/hf upload eekay/looplens-acts runs/e98 e98/box --repo-type dataset 2>&1 | tail -1; }
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98wb init=rsg-r16 lr=1e-3 bal=1 drop=ctx epochs=1 2>&1 | tee logs/train_rs98wb.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98wb-r16 $SETS 2>&1 | tee logs/read_rs98wb.log; up
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py train rs98sb lr=1e-3 bal=1 drop=ctx epochs=2 2>&1 | tee logs/train_rs98sb.log
VISITS=37,38,39,40,41 .venv/bin/python e98_box_restart.py read rs98sb-r16 $SETS 2>&1 | tee logs/read_rs98sb.log; up
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py train rs98p2b lr=1e-3 bal=1 drop=ctx epochs=2 tokens=480 2>&1 | tee logs/train_rs98p2b.log
VISITS=26,27,28,29 .venv/bin/python e98_box_restart.py read rs98p2b-r16 $SETS 2>&1 | tee logs/read_rs98p2b.log; up
echo JOB2_DONE
