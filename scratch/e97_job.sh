# E97's box job, run in ~/looplens on the box: continuations, states, the readers, readouts, upload to eekay/looplens-acts under e97/box, destroy the instance.
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python
[ -f runs/e97/conts.json ] || $P e97_box.py gen 2>&1 | tee logs/gen.log
[ -f runs/e97/train_states.safetensors ] || $P e97_box.py states 2>&1 | tee logs/states.log
for v in "app ans 64" "app nat 64" "mm nat 64" "app uni 64" "app ans 16" "app nat 16" "mm nat 16" "app ans disc" "app nat disc" "mm nat disc" "app uni 16" "app uni disc"; do
  set -- $v
  [ -f runs/e97/lens_$1-$2-$3.safetensors ] || $P e97_box.py train $1 $2 $3 2>&1 | tee logs/train_$1-$2-$3.log
done
$P e97_box.py read 2>&1 | tee logs/read.log
cp logs/*.log runs/e97/
.venv/bin/hf upload eekay/looplens-acts runs/e97 e97/box --repo-type dataset 2>&1 | tail -1
echo JOB_DONE
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$(cat /root/.vast_id)/" -H "Authorization: Bearer $(cat /root/.vast_key)"
