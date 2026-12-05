# E102 box job: bash e102_job.sh <reader name> <init> <visits> <drop> <focus>; one restart reader warm-started from <init> on data/e102e_tr.jsonl (e96_box_restart.py, lr 3e-4, 2 epochs,
# every row of the focus kinds and 16,000 others per epoch), then its readouts on every e96s set and data/e98.jsonl; uploads to eekay/looplens-acts e102/<name> and destroys the box.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; INIT=$2; V=$3; DROP=$4; FOCUS=$5
finish() { cp logs/*.log runs/restart/ || true; rm -f runs/restart/rsg-*.safetensors; .venv/bin/hf upload eekay/looplens-acts runs/restart e102/$N --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
P="python e96_box_restart.py"
if [ "$INIT" = rsg-r16 ]; then .venv/bin/hf download eekay/looplens-sup e55-rsg/rsg-r16.safetensors --local-dir dl; cp dl/e55-rsg/rsg-r16.safetensors runs/restart/; fi
export TRAIN=data/e102e_tr.jsonl TARGETS=data/e102e_targets.json
VISITS=$V .venv/bin/$P train $N init=$INIT drop=$DROP focus=$FOCUS sub=16000 lr=3e-4 epochs=2 tokens=480 2>&1 | tee logs/train_$N.log
SETS=$(ls data/e96s_*.jsonl data/e98.jsonl | xargs -n1 basename | sed 's/\.jsonl$//' | tr '\n' ' ')
VISITS=$V .venv/bin/$P read $N-r16 $SETS 2>&1 | tee logs/read_$N.log
echo JOB_DONE
