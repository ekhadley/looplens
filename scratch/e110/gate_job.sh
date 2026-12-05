# bash scratch/e110/gate_job.sh <box name> '<commands>': copies e110_box.py and data/e110/*.json to box ll-e110<name>, arms a 3-hour watchdog if it has none, and runs the commands
# from ~/looplens in tmux session job (log logs/job.log) once the checkpoint is there.
set -e
A=e110$1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
$S 'mkdir -p ~/looplens/runs/e110 ~/looplens/data/e110 ~/looplens/logs; tmux has-session -t watchdog 2>/dev/null || tmux new -d -s watchdog "sleep 10800; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""; tmux kill-session -t job 2>/dev/null; true'
scp -q -F /tmp/${A}_ssh.conf e110_box.py box_utils.py ll-$A:looplens/
scp -q -F /tmp/${A}_ssh.conf data/e110/*.json ll-$A:looplens/data/e110/
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; ($2) 2>&1 | tee logs/job.log'; tmux ls | tr \"\n\" \" \""
