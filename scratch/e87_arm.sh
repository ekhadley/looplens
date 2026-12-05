# bash scratch/e87_arm.sh <alias suffix> <instance id> <job lines file>: set a box up (e84_setup.sh), copy E87's files, and run the job in tmux once the checkpoint is there.
set -e
A=$1; ID=$2; JOB=$3
bash e84_setup.sh $ID $A | tail -1
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$S 'mkdir -p ~/looplens/runs/restart ~/looplens/data ~/looplens/logs'
$C box_utils.py e87_box_restart.py $JOB ll-$A:looplens/
$C data/e87rs_tr.jsonl.gz data/e87rs_targets.json.gz data/e84.jsonl data/um.jsonl data/umgen.jsonl data/cand.jsonl data/cand2.jsonl data/shift.jsonl data/broad.jsonl data/e62_chain.jsonl data/e62_abc.jsonl ll-$A:looplens/data/
$S "cd ~/looplens/data && gunzip -f e87rs_tr.jsonl.gz e87rs_targets.json.gz; cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; bash $(basename $JOB) 2>&1 | tee logs/job.log'"
