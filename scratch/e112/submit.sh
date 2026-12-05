# bash scratch/e112/submit.sh <entry folder name>: submit the entry once and follow it. Log runs/e112/submit_<entry>.txt.
cd /home/ek/wgmn/looplens/looped-lens-challenge
E=$1
LOG=../runs/e112/submit_$E.txt
date > $LOG
HF_TOKEN=$(cat ~/.cache/huggingface/token) ../.venv/bin/python submit.py --submission $E --wait >> $LOG 2>&1
echo "exit $?" >> $LOG
date >> $LOG
