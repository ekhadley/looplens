# bash scratch/e87_autosubmit.sh <entry folder name>: wait until the leaderboard shows a free submission in the 6-hour window, then submit the entry once and follow it.
# Log runs/e87/submit_<entry>.txt. Stop the unit (systemctl --user stop ll-e87-autosubmit) to cancel before the slot opens.
cd /home/ek/wgmn/looplens/looped-lens-challenge
E=$1
LOG=../runs/e87/submit_$E.txt
date > $LOG
until ../.venv/bin/python submit.py --status 2>&1 | grep -q 'submissions: 1 of 1 left'; do sleep 120; done
echo "slot open $(date)" >> $LOG
HF_TOKEN=$(cat ~/.cache/huggingface/token) ../.venv/bin/python submit.py --submission $E --wait >> $LOG 2>&1
echo "exit $?" >> $LOG
date >> $LOG
