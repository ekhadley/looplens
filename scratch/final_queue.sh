# bash scratch/final_queue.sh: the closing submissions of phase 1. Four draws for the public board, each in the next free 6-hour window, then submission_e112j as the entry.
# A draw whose window has not opened by CUTOFF is skipped, so the entry goes in with retry windows to spare. The entry is resubmitted in each later window until one run is scored.
# Logs runs/final/submit_<n>_<entry>.txt and runs/final/queue.txt. Cancel with: systemctl --user stop ll-final-queue
cd /home/ek/wgmn/looplens/looped-lens-challenge
mkdir -p ../runs/final
Q=../runs/final/queue.txt
CUTOFF=$(date -d "2026-12-04 02:00 CST" +%s)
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
n=1
for E in e110k e105fill e112k e102afwp; do
    slot
    if [ $(date +%s) -gt $CUTOFF ]; then echo "$(date)  skipped $E (past cutoff)" >> $Q; continue; fi
    submit $n $E
    n=$((n+1))
done
k=1
while [ $(date +%s) -lt $CLOSE ]; do
    slot
    submit final$k e112j
    grep -a -q ' scored' ../runs/final/submit_final${k}_e112j.txt && { echo "$(date)  entry locked in: e112j" >> $Q; exit 0; }
    k=$((k+1))
done
echo "$(date)  NO SCORED e112j RUN BEFORE THE CLOSE" >> $Q
exit 1
