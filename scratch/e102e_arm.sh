# bash scratch/e102_arm.sh <alias suffix> <instance id> <job args...>: e84_setup.sh, E102's files and the reader it starts from, a 4-hour destroy watchdog, and scratch/e102e_job.sh in tmux.
set -e
A=$1; ID=$2; shift 2
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e96_box_restart.py scratch/e102e_job.sh ll-$A:looplens/
$C data/e102e_tr.jsonl.gz data/e102e_targets.json.gz data/e96s_*.jsonl data/e98.jsonl ll-$A:looplens/data/
$C runs/e87/rsg-e87v-r16.safetensors runs/e87/rsg-e87p2-r16.safetensors ll-$A:looplens/runs/restart/
$S 'cd ~/looplens/data && gunzip -f e102e_tr.jsonl.gz e102e_targets.json.gz && ls | wc -l'
$S 'tmux new -d -s watchdog "sleep 14400; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash e102e_job.sh $* 2>&1 | tee logs/job.log'"
echo ARMED
