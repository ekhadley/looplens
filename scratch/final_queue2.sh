# bash scratch/final_queue2.sh: the closing submissions of phase 1, after the two draws of scratch/final_queue.sh.
# 1. The new entry: waits until runs/final/new_entry exists (one line, the entry's name without "submission_") and submits it in the next free window. Given up at NEW_BY.
# 2. One more draw, the entry named in runs/final/draw2 (read when its window opens; an empty file means none), skipped past CUTOFF.
# 3. submission_e112j as the entry, resubmitted in each later window until one run is scored.
# Logs runs/final/submit_<n>_<entry>.txt and runs/final/queue.txt. Cancel with: systemctl --user stop ll-final-queue2
cd /home/ek/wgmn/looplens/looped-lens-challenge
Q=../runs/final/queue.txt
NEW_BY=$(date -d "2026-12-03 23:30 CST" +%s)
CUTOFF=$(date -d "2026-12-04 05:00 CST" +%s)
CLOSE=$(date -d "2026-12-05 05:30 CST" +%s)
slot() { until ../.venv/bin/python submit.py --status 2>&1 | grep -q 'submissions: 1 of 1 left'; do sleep 120; done; }
submit() {  # submit <log name> <entry>
    LOG=../runs/final/submit_$1_$2.txt
    date > $LOG
    HF_TOKEN=$(cat ~/.cache/huggingface/token) ../.venv/bin/python submit.py --submission submission_$2 --wait >> $LOG 2>&1
    echo "exit $?" >> $LOG
    date >> $LOG
    echo "$(date)  $1 $2  $(grep -a 'Passed' $LOG)  $(grep -a -c ' scored' $LOG) scored" >> $Q
}
until [ -s ../runs/final/new_entry ] || [ $(date +%s) -gt $NEW_BY ]; do sleep 30; done
if [ -s ../runs/final/new_entry ]; then slot; submit 3 $(cat ../runs/final/new_entry); else echo "$(date)  no new entry by 23:30" >> $Q; fi
slot
E=$(cat ../runs/final/draw2)
if [ -n "$E" ] && [ $(date +%s) -lt $CUTOFF ]; then submit 4 $E; else echo "$(date)  no second draw" >> $Q; fi
k=1
while [ $(date +%s) -lt $CLOSE ]; do
    slot
    submit final$k e112j
    grep -a -q ' scored' ../runs/final/submit_final${k}_e112j.txt && { echo "$(date)  entry locked in: e112j" >> $Q; exit 0; }
    k=$((k+1))
done
echo "$(date)  NO SCORED e112j RUN BEFORE THE CLOSE" >> $Q
exit 1
