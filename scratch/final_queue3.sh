# bash scratch/final_queue3.sh: one more try at the public board with the routed entry, then the lock-in again.
# 1. submission_e116r in the next free window.
# 2. One more draw, the entry named in runs/final/draw3 (read when its window opens; a missing or empty file means none), skipped past CUTOFF.
# 3. submission_e112j as the entry, resubmitted in each later window until one run is scored.
# Logs runs/final/submit_<n>_<entry>.txt and runs/final/queue.txt. Cancel with: systemctl --user stop ll-final-queue3
cd /home/ek/wgmn/looplens/looped-lens-challenge
Q=../runs/final/queue.txt
CUTOFF=$(date -d "2026-12-04 16:30 CST" +%s)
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
slot
submit 5 e116r
slot
E=$(cat ../runs/final/draw3 2>/dev/null)
if [ -n "$E" ] && [ $(date +%s) -lt $CUTOFF ]; then submit 6 $E; slot; else echo "$(date)  no second draw" >> $Q; fi
k=2
while [ $(date +%s) -lt $CLOSE ]; do
    slot
    submit final$k e112j
    grep -a -q ' scored' ../runs/final/submit_final${k}_e112j.txt && { echo "$(date)  entry locked in: e112j" >> $Q; exit 0; }
    k=$((k+1))
done
echo "$(date)  NO SCORED e112j RUN BEFORE THE CLOSE" >> $Q
exit 1
