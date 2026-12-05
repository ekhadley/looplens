# E108 box job: bash e108_job.sh <box>; runs each line of steps.txt as a shell command from ~/looplens (training runs and read passes of e101_box_restart.py), uploading runs/restart to
# eekay/looplens-acts e108/box after each, then destroys the box. A step that fails is reported (RUN_FAILED) and the next one starts.
set -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BOX=$1
up() { cp logs/step_*.log runs/restart/ 2>/dev/null; cp logs/job.log runs/restart/job_$BOX.log 2>/dev/null; .venv/bin/hf upload eekay/looplens-acts runs/restart e108/box --repo-type dataset --exclude "e107-*" --exclude "entry.safetensors" 2>&1 | tail -1; }
finish() { up; echo JOB_EXIT; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"; }
trap finish EXIT
i=0
while IFS= read -r step; do
  i=$((i + 1))
  echo "STEP $i: $step"
  bash -c "$step" 2>&1 | tee logs/step_${BOX}_$i.log || echo "RUN_FAILED $i: $step"
  up
done < steps.txt
echo JOB_DONE
