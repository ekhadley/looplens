# bash scratch/e96_arm.sh <alias suffix> <instance id> <job file>: set a box up (e84_setup.sh), copy E96's files, and run the job in tmux once the checkpoint is there.
set -e
A=$1; ID=$2; JOB=$3
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e96_box_restart.py $JOB ll-$A:looplens/
gzip -kf data/e96_warm_tr.jsonl data/e96_targets.json
$C data/e96_tr.jsonl data/e96_warm_tr.jsonl.gz data/e96_targets.json.gz data/e96_eval.jsonl ll-$A:looplens/data/
$S "cd ~/looplens/data && gunzip -f e96_warm_tr.jsonl.gz e96_targets.json.gz; cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash $(basename $JOB) 2>&1 | tee logs/job.log'"
echo ARM_STARTED
