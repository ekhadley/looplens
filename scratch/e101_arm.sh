# bash scratch/e101_arm.sh <alias suffix> <instance id> <runs...>: e84_setup.sh, E101's files, a 5-hour destroy watchdog, and scratch/e101_job.sh <runs> in tmux once the checkpoint is there.
set -e
A=$1; ID=$2; shift 2
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
gzip -kf data/e101_tr.jsonl data/e101_targets.json
$C box_utils.py e101_box_restart.py scratch/e101_job.sh ll-$A:looplens/
$C data/e101_tr.jsonl.gz data/e101_targets.json.gz ll-$A:looplens/data/
$S 'cd ~/looplens/data && gunzip -f e101_tr.jsonl.gz e101_targets.json.gz && ls -la'
$S 'tmux new -d -s watchdog "sleep 18000; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash e101_job.sh $* 2>&1 | tee logs/job.log'"
echo ARMED
