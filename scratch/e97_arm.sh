# bash scratch/e97_arm.sh <instance id>: set the E97 box up (e84_setup.sh, alias ll-e97), copy E97's files, start a 5-hour destroy watchdog, and run scratch/e97_job.sh in tmux once the checkpoint is there.
set -e
ID=$1
bash e84_setup.sh $ID e97 | tail -1
S="/usr/bin/ssh -F /tmp/e97_ssh.conf ll-e97"
C="scp -q -F /tmp/e97_ssh.conf"
$S 'mkdir -p ~/looplens/runs/e97 ~/looplens/data ~/looplens/logs'
$C box_utils.py e97_box.py scratch/e97_job.sh ll-e97:looplens/
$C data/e97_prompts.jsonl data/e97_eval.jsonl ll-e97:looplens/data/
$C runs/e58/new.safetensors ll-e97:looplens/runs/e97/e58_new.safetensors
$S 'tmux new -d -s watchdog "sleep 18000; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash e97_job.sh 2>&1 | tee logs/job.log'"
echo ARMED
