# bash scratch/e112/arm.sh <steps name> <box name>: on box ll-e110<box name> (rented and set up by scratch/e110/rent.sh): E112's training file, the frozen families' questions (unfrozen by the user on 2026-11-30 16:52 CST), E110's final readers and scratch/e112/steps/<steps name>.txt,
# a fresh 5-hour destroy watchdog, and scratch/e112/job.sh in tmux once the checkpoint is there.
set -e
B=$1; A=e110$2
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs; tmux kill-session -t job 2>/dev/null; tmux kill-session -t watchdog 2>/dev/null; true'
$C box_utils.py e101_box_restart.py scratch/e112/job.sh ll-$A:looplens/
$C scratch/e112/steps/$B.txt ll-$A:looplens/steps.txt
$C runs/e108/entry.safetensors runs/e110_dl/e110/box/e110f-a-r16.safetensors runs/e110_dl/e110/box/e110f-b-r16.safetensors ll-$A:looplens/runs/restart/
$C data/e112v_tr.jsonl.gz data/e112v_targets.json.gz data/e112f_tr.jsonl.gz data/e112f_targets.json.gz data/e112new.jsonl.gz ll-$A:looplens/data/
$C data/frozen/e84f.jsonl ll-$A:looplens/data/
$S 'cd ~/looplens/data && gunzip -f *.gz && ls | wc -l'
$S 'tmux new -d -s watchdog "sleep 18000; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""'
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash job.sh $B 2>&1 | tee logs/job.log'"
echo "ARMED $B on $A"
