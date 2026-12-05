# The final entry: submits submission_e116d when the 6-hour window opens, and again in the next window if the run does not score, until the phase closes.
cd /home/ek/wgmn/looplens/looped-lens-challenge
Q=../runs/final/queue.txt
CLOSE=$(date -d "2026-12-05 05:30 CST" +%s)
slot() { until ../.venv/bin/python submit.py --status 2>&1 | grep -q 'submissions: 1 of 1 left'; do sleep 120; done; }
submit() { LOG=../runs/final/submit_$1_$2.txt; date > $LOG; HF_TOKEN=$(cat ~/.cache/huggingface/token) ../.venv/bin/python submit.py --submission submission_$2 --wait >> $LOG 2>&1; echo "exit $?" >> $LOG; date >> $LOG; echo "$(date)  $1 $2  $(grep -a 'Passed' $LOG)  $(grep -a -c ' scored' $LOG) scored" >> $Q; }
k=3
while [ $(date +%s) -lt $CLOSE ]; do slot; submit final$k e116d; grep -a -q ' scored' ../runs/final/submit_final${k}_e116d.txt && { echo "$(date)  entry locked in: e116d" >> $Q; exit 0; }; k=$((k+1)); done
