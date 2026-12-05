# bash scratch/e115/arm.sh <steps name> <box name>: on box ll-e110<box name> (rented and set up by scratch/e110/rent.sh): E112's final training file and scratch/e115/steps/<steps name>.txt,
# a 4-hour destroy watchdog, and scratch/e115/job.sh in tmux once the checkpoint is there.
set -e
B=$1; A=e110$2
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e101_box_restart.py e115_box_logits.py e116_box_gate.py scratch/e115/job.sh ll-$A:looplens/
$C scratch/e115/steps/$B.txt ll-$A:looplens/steps.txt
$C data/e112f_tr.jsonl.gz data/e112f_targets.json.gz data/clean.jsonl ll-$A:looplens/data/
$S 'cd ~/looplens/data && gunzip -f *.gz && ls | wc -l'
$S 'tmux new -d -s watchdog "sleep 14400; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash job.sh $B 2>&1 | tee logs/job.log'"
echo "ARMED $B on $A"
