# rent one box for E111, run e111_box.py, upload runs/e111 to eekay/looplens-acts e111/, destroy the box (and a 2-hour watchdog).
set -e
cd /home/ek/wgmn/looplens
ID=$(~/.local/bin/vastai create instance $1 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e111 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "instance $ID"
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
bash e84_setup.sh $ID e111 | tail -1 || (sleep 30; bash e84_setup.sh $ID e111 | tail -1)
S="/usr/bin/ssh -F /tmp/e111_ssh.conf ll-e111"
C="scp -q -F /tmp/e111_ssh.conf"
$S 'mkdir -p ~/looplens/data ~/looplens/logs ~/looplens/runs/e111'
$C e111_box.py ll-e111:looplens/
$C data/e107_tr.jsonl.gz data/e107_targets.json.gz ll-e111:looplens/data/
$S 'cd ~/looplens/data && gunzip -f e107_tr.jsonl.gz e107_targets.json.gz'
$S 'tmux new -d -s watchdog "sleep 7200; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; set -a; . ./.env; set +a; .venv/bin/python e111_box.py 2>&1 | tee logs/e111.log; cp logs/e111.log runs/e111/; .venv/bin/hf upload eekay/looplens-acts runs/e111 e111 --repo-type dataset 2>&1 | tail -1; echo JOB_EXIT; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\"'"
echo ARMED
