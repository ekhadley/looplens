# E107 box job: bash e107_job.sh <box> <name>:<visits>:<ranks>:<dropped kinds> ...; per spec one training run of e101_box_restart.py on data/e107_tr.jsonl from scratch (one reader per rank,
# each at every visit of the list), uploading after each run, then destroys the box. A run that fails is reported (RUN_FAILED) and the next one starts.
set -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRAIN=e107
BOX=$1; shift
up() { cp logs/train_*.log runs/restart/ 2>/dev/null; cp logs/job.log runs/restart/job_$BOX.log 2>/dev/null; .venv/bin/hf upload eekay/looplens-acts runs/restart e107/box --repo-type dataset 2>&1 | tail -1; }
finish() { up; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
for spec in "$@"; do
  IFS=: read N V R DROP <<< "$spec"
  VISITS=$V .venv/bin/python e101_box_restart.py train $N ranks=$R drop=$DROP lr=1e-3 epochs=2 tokens=240 nsel=120 2>&1 | tee logs/train_$N.log || echo "RUN_FAILED $N"
  up
done
echo JOB_DONE
