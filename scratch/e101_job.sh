# E101 box job: bash e101_job.sh <name>=<drop kinds> ...; trains one rank-16 restart reader at 37-41 from scratch per pair (drop empty for the full run), uploading after each, then destroys the box.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
up() { cp logs/*.log runs/restart/ 2>/dev/null || true; .venv/bin/hf upload eekay/looplens-acts runs/restart e101/box --repo-type dataset 2>&1 | tail -1; }
finish() { up; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
for pair in "$@"; do
  N=${pair%%=*}; DROP=${pair#*=}
  VISITS=37,38,39,40,41 .venv/bin/python e101_box_restart.py train $N lr=1e-3 epochs=2 tokens=480 drop=$DROP 2>&1 | tee logs/train_$N.log
  up
done
echo JOB_DONE
