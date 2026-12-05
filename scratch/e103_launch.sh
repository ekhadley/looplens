# E103 (for rapid-zebra): rent one box, read E100's fwp-r16 at visits 26-29 on the guard sets it was never read on (e96s_broad, e96s_cand, e96s_um, e96s_umgen). 2-hour destroy watchdog on the box.
set -e
cd /home/ek/wgmn/looplens
A=e103
ID=$(~/.local/bin/vastai create instance 60972278 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e103 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "box e103: instance $ID"
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
for i in 1 2 3 4 5 6; do bash e84_setup.sh $ID $A 2>&1 | tail -1; [ ${PIPESTATUS[0]} = 0 ] && break; [ $i = 6 ] && exit 1; sleep 30; done
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e100_box_restart.py ll-$A:looplens/
$C data/e96s_broad.jsonl data/e96s_cand.jsonl data/e96s_um.jsonl data/e96s_umgen.jsonl ll-$A:looplens/data/
$C runs/e100/box/fwp-r16.safetensors runs/e100/box/fwp-r16.json ll-$A:looplens/runs/restart/
$S 'tmux new -d -s watchdog "sleep 7200; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; VISITS=26,27,28,29 .venv/bin/python e100_box_restart.py read fwp-r16 e96s_broad e96s_cand e96s_um e96s_umgen 2>&1 | tee logs/read.log; touch logs/READ_DONE'"
echo ARMED
