# bash scratch/e108_arm.sh <box name> <instance id>: e84_setup.sh, E108's files and scratch/e108_steps/<box>.txt, a 4.5-hour destroy watchdog, and scratch/e108_job.sh in tmux once the checkpoint is there.
set -e
B=$1; A=e108$1; ID=$2
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e101_box_restart.py scratch/e108_job.sh ll-$A:looplens/
$C scratch/e108_steps/$B.txt ll-$A:looplens/steps.txt
$C runs/e108/entry.safetensors ll-$A:looplens/runs/restart/
$C data/e107_tr.jsonl.gz data/e107_targets.json.gz data/e108c300_tr.jsonl.gz data/e108c300_targets.json.gz data/e108all_tr.jsonl.gz data/e108all_targets.json.gz ll-$A:looplens/data/
$S 'cd ~/looplens/data && gunzip -f *.gz && ls | wc -l'
$S 'tmux new -d -s watchdog "sleep 16200; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash e108_job.sh $B 2>&1 | tee logs/job.log'"
echo ARMED
