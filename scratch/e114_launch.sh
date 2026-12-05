# bash scratch/e114_launch.sh <vast offer id> [instance id, to go on with a box already rented]: rent one box for E114, run e114_box.py arms on six sets, upload runs/e114 to eekay/looplens-acts under e114/, destroy the box.
# A failed job leaves the box up for a fix (ssh -F /tmp/e114_ssh.conf ll-e114); a watchdog on the box destroys it after 2 hours either way.
set -e -o pipefail
cd /home/ek/wgmn/looplens
ID=${2:-$(~/.local/bin/vastai create instance $1 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e114 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")}
echo "instance $ID"
echo $ID > logs/e114/instance_id
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
until bash e84_setup.sh $ID e114 | tail -1; do sleep 20; done  # sshd on a new box can take a minute to listen
S="/usr/bin/ssh -F /tmp/e114_ssh.conf ll-e114"
C="scp -q -F /tmp/e114_ssh.conf"
$S 'mkdir -p ~/looplens/data ~/looplens/logs ~/looplens/runs/e114 ~/looplens/runs/e91'
$S 'tmux new -d -s watchdog "sleep 7200; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$C e114_box.py e91_box.py ll-e114:looplens/
$C data/broad.jsonl data/e62_chain.jsonl data/shift.jsonl data/cand.jsonl data/e92.jsonl data/e84.jsonl data/e114_mean.safetensors ll-e114:looplens/data/
$C runs/e91/box/e91-codas.safetensors ll-e114:looplens/runs/e91/
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; set -a; . ./.env; set +a; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; .venv/bin/python e114_box.py arms broad e62_chain shift cand e92 e84 2>&1 | tee logs/e114.log; if grep -q \"e84: .* questions read\" logs/e114.log; then cp logs/e114.log runs/e114/; .venv/bin/hf upload eekay/looplens-acts runs/e114 e114 --repo-type dataset 2>&1 | tail -1; echo JOB_DONE; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\"; else echo JOB_FAILED; fi'"
echo ARMED
